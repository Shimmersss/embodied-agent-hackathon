import asyncio
import base64
import json
import math
import re
import time
import urllib.error
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from io import BytesIO

import msgpack
import msgpack_numpy
from PIL import Image

from evaluator import evaluator_spec
from evaluator_template import Evaluator


IMAGE_KEYS = ('front', 'left_wrist', 'right_wrist')
EMBODIMENT = 'quanta_x1_pro/gripper-g'
SUBTASK_TIMEOUT = 300.0
WALLX_TIMEOUT = 22.0
DEEPSEEK_TIMEOUT = 28.0
MAX_MESSAGE = 32 * 1024 * 1024
VISIBILITY_STATES = ('visible', 'partial', 'missing', 'uncertain')
PITCH_OPTIONS = {'hold': 0, 'up': -5, 'down': 5}
BASE_OPTIONS = {'hold': ('cm', 0), 'forward': ('cm', 5), 'backward': ('cm', 5),
                'turn_left': ('deg', 5), 'turn_right': ('deg', 5)}
SUBTASK_WORDING = (
    'Write every instruction entirely in English, regardless of the user or object-list language. '
    'Use one short, standalone imperative starting with an English action verb. '
    'Name its specific object and applicable destination or end state. Keep any tool, handling constraint, '
    'or condition required to perform this step correctly. Use the order of the subtasks to convey sequence. '
    'Omit the overall goal, step numbering, earlier or later actions, and references used only to decide '
    'the plan. Write the check as one observable result of this step. '
)
WALLX_VERBS = frozenset(
    'adjust align approach arrange attach bring carry check clear close collect cover detach dispense '
    'empty fasten fill fit flip fold gather grab grasp grip hold insert lift load loosen lower move '
    'open orient pass pick pinch place position pour press pull push put raise reach regrasp release '
    'remove reposition retrieve rotate scoop screw seat secure separate set shake slide sort spread '
    'squeeze stack stir support sweep tap take tighten tilt touch transfer turn twist uncover '
    'unfasten unfold unload unplug unscrew use wait wipe withdraw'.split()
)


class RunError(Exception):
    pass


class StructuredReplyError(RunError):
    pass


@dataclass
class RunState:
    goal: str
    phase: str = 'planning'
    translation: str = ''
    subtasks: list = field(default_factory=list)
    required_objects: list[str] = field(default_factory=list)
    visibility: dict | None = None
    view_moves: list = field(default_factory=list)
    cue: dict | None = None
    cue_entries: list[str] = field(default_factory=list)
    step: int = -1
    instruction: str = ''
    batch: int = 0
    batch_sent: int = 0
    batch_completed: int = 0
    activity: str = ''
    requested: int = 0
    returned: int = 0
    completed: int = 0
    deadline: float | None = None
    last_review: dict | None = None
    homed: bool | None = None
    error: str = ''
    events: deque = field(default_factory=lambda: deque(maxlen=160))

    def emit(self, kind, message, **details):
        self.events.append({'time': time.time(), 'kind': kind, 'message': message, **details})

    def public(self):
        data = vars(self).copy()
        data['events'] = list(self.events)
        data['review_trigger'] = 'gripper_transition'
        deadline = data.pop('deadline')
        data['remaining'] = None if deadline is None else max(0, math.ceil(deadline - asyncio.get_running_loop().time()))
        return data


def unpack(data):
    if not isinstance(data, bytes):
        raise RunError('需要二进制 MessagePack 帧')
    try:
        value = msgpack.unpackb(data, raw=False, strict_map_key=False, object_hook=msgpack_numpy.decode)
    except (TypeError, ValueError) as exc:
        raise RunError('收到无效的 MessagePack 帧') from exc
    if not isinstance(value, dict):
        raise RunError('消息必须是对象')
    return value


def pack(data):
    return msgpack.packb(data, default=msgpack_numpy.encode, use_bin_type=True)


def read_observation(frame):
    request = unpack(frame)
    if request.get('embodiment') != EMBODIMENT:
        raise RunError('客户端本体和 G 型夹爪配置不匹配')
    if any(key in request for key in ('use_rtc', 'prev_action_chunk', 'inference_delay')):
        raise RunError('此项目要求 robot_client 使用同步模式')
    sensor = request.get('observation')
    images = sensor.get('images') if isinstance(sensor, dict) else None
    state = sensor.get('state') if isinstance(sensor, dict) else None
    if not isinstance(images, dict) or any(not isinstance(images.get(key), (bytes, str)) or not images[key] for key in IMAGE_KEYS):
        raise RunError('缺少头部或双腕观测画面')
    if not isinstance(state, dict) or any(not isinstance(state.get(arm), dict) for arm in ('left_ee', 'right_ee')):
        raise RunError('缺少双臂状态')
    return request


def action_details(frame):
    response = unpack(frame)
    if response.get('error'):
        raise RunError('WALL-X 返回推理错误，当前批次已停止')
    actions = response.get('actions')
    if not isinstance(actions, dict) or set(actions) != {'left_ee', 'right_ee'}:
        raise RunError('WALL-X 响应应仅包含双臂动作')
    try:
        for arm in actions.values():
            for key in ('position', 'rotation_rpy', 'gripper'):
                values = arm[key]
                if len(values) != 32:
                    raise RunError('WALL-X 动作段不是 32 步')
                numbers = (value for row in values for value in row) if key != 'gripper' else iter(values)
                if key != 'gripper' and any(len(row) != 3 for row in values):
                    raise RunError('WALL-X 末端动作维度错误')
                if not all(math.isfinite(float(value)) for value in numbers):
                    raise RunError('WALL-X 动作含无效数值')
    except (TypeError, ValueError, KeyError) as exc:
        raise RunError('WALL-X 返回的动作格式错误') from exc
    timing = response.get('server_timing')
    infer_ms = timing.get('infer_ms') if isinstance(timing, dict) else None
    if not isinstance(infer_ms, (int, float)) or not math.isfinite(infer_ms):
        infer_ms = None
    return infer_ms


class DeepSeek:
    def __init__(self, key, base_url, model):
        self.key = key
        self.url = base_url.rstrip('/') + '/chat/completions'
        self.model = model

    def _call(self, prompt, parts, concise=False):
        payload = {'model': self.model, 'max_tokens': 3000, 'response_format': {'type': 'json_object'},
                   'messages': [{'role': 'system', 'content': prompt}, {'role': 'user', 'content': parts}]}
        if concise and self.model == 'deepseek-flash':
            payload['thinking'] = {'type': 'disabled'}
        request = urllib.request.Request(self.url, data=json.dumps(payload).encode(), method='POST',
                                         headers={'Authorization': 'Bearer ' + self.key,
                                                  'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(request, timeout=24) as reply:
                result = json.loads(reply.read())
            choice = result['choices'][0]
            content = choice['message'].get('content')
            if choice.get('finish_reason') == 'length':
                raise StructuredReplyError('DeepSeek 的 JSON 回复被截断')
            if not isinstance(content, str) or not content.strip():
                raise StructuredReplyError('DeepSeek 返回了空回复')
            parsed = json.loads(content)
        except urllib.error.HTTPError as exc:
            raise RunError(f'DeepSeek 请求失败（HTTP {exc.code}）') from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise RunError('DeepSeek 连接失败或超时') from exc
        except (ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
            raise StructuredReplyError('DeepSeek 返回的 JSON 无法解析') from exc
        if not isinstance(parsed, dict):
            raise StructuredReplyError('DeepSeek 返回格式错误')
        return parsed

    async def request(self, prompt, parts, concise=False):
        try:
            async with asyncio.timeout(DEEPSEEK_TIMEOUT):
                try:
                    return await asyncio.to_thread(self._call, prompt, parts, concise)
                except StructuredReplyError:
                    return await asyncio.to_thread(self._call, prompt + ' Return one complete JSON object.', parts, True)
        except TimeoutError as exc:
            raise RunError('DeepSeek 响应超时，停止当前任务') from exc

    async def english_instructions(self, instructions):
        commands = [instruction.strip() for instruction in instructions]
        invalid = [index for index, command in enumerate(commands) if not valid_wallx_instruction(command)]
        if invalid:
            prompt = ('Translate or rewrite each supplied robot command entirely in English. Start with '
                      'an action verb such as Pick, Put, Move, Open, Close, or Release. Use plain ASCII and '
                      'one short standalone imperative per input. Preserve the actual object, destination, '
                      'order, relative position, tool and handling constraints. Translate or transliterate '
                      'non-English labels. Return one result per input in the same order. '
                      'Return JSON only: {"instructions":["English robot command"]}.')
            parts = json.dumps({'instructions': [commands[index] for index in invalid]}, ensure_ascii=False)
            result = await self.request(prompt, parts, concise=True)
            translated = result.get('instructions')
            if (not isinstance(translated, list) or len(translated) != len(invalid) or
                    any(not valid_wallx_instruction(command) for command in translated)):
                raise RunError('无法生成有效英文动作指令，已停止发送给 WALL-X')
            for index, command in zip(invalid, translated):
                commands[index] = command.strip()
        return commands

    async def plan(self, goal, draft):
        prompt = ('Plan a tabletop manipulation task for a fixed-base dual-arm robot. Use the supplied English '
                  'translation and object requirements as context for the original user goal. '
                  'Split only into necessary serial, independently verifiable steps. '
                  'Keep specific objects, colors and destinations. Do not invent objects or require base, head, '
                  'or lift motion. For a single pick-and-place, one step is allowed. '
                  f'{SUBTASK_WORDING}'
                  'Return JSON only: '
                  '{"translation":"English goal", "subtasks":[{"instruction":"imperative English command", '
                  '"check":"observable completion criterion"}], '
                  '"required_objects":["specific object or receptacle name"]} with 1–8 subtasks. '
                  'Return the complete list of physical requirements, including any object used by a step. '
                  'Reuse the supplied Chinese object names and keep unresolved requirements in the list so '
                  'they can be checked. Use short Chinese names for additions. Exclude unrelated items and '
                  'the robot itself. Distinguish separate instances when the goal calls for them. Use 1–24 entries.')
        plan = await self.request(prompt, json.dumps({'goal': goal, **draft}, ensure_ascii=False), concise=True)
        steps = plan.get('subtasks')
        if not isinstance(steps, list) or not 1 <= len(steps) <= 8 or not valid_text(plan.get('translation')):
            raise RunError('DeepSeek 未返回可执行的计划')
        if any(not isinstance(step, dict) or not valid_text(step.get('instruction')) or not valid_text(step.get('check'))
               for step in steps):
            raise RunError('每个子任务都需要英文指令及可观察的完成条件')
        objects = plan.get('required_objects')
        if not isinstance(objects, list) or not 1 <= len(objects) <= 24 or any(not valid_text(item) for item in objects):
            raise RunError('DeepSeek 未给出完整的任务物体清单')
        objects = [name.strip() for name in objects]
        if len({name.casefold() for name in objects}) != len(objects):
            raise RunError('任务物体清单有重复，请区分各个实例')
        commands = await self.english_instructions([step['instruction'] for step in steps])
        return {'translation': plan['translation'].strip(), 'subtasks': [
            {'instruction': command, 'check': step['check'].strip()} for step, command in zip(steps, commands)],
            'required_objects': objects}

    async def assess_view(self, goal, objects, images, options, *, subtasks=(), cue=None, cue_entries=()):
        prompt = ('Audit whether the physical requirements of the original user goal are fully accounted for '
                  'and adequately visible. Use the goal, known requirements, scene-dependent selections and '
                  'HEAD_FRONT together. Cross-check actions, sources, destinations, references, tools and '
                  'constraints in the goal and proposed subtasks. Do not let a proposed step override the '
                  'goal or add unnecessary props. Include any overlooked but necessary physical requirement '
                  'in additional_objects once, even if you cannot see or name its exact instance. If a required '
                  'set, count, or identity is unresolved, return an uncertain requirement describing what is '
                  'still unknown. Use only the supplied cue_entries as verified reference contents. If they '
                  'are empty and determine required object identities, report the unresolved selection. '
                  'Never assume a set or count is complete from the visible subset. If verified reference '
                  'entries already identify the full set in the checklist, audit those members individually '
                  'without adding a second item for the same set. '
                  'Evaluate every required object against the HEAD_FRONT image alone. Mark visible only when '
                  'the exact item or required set can be identified and verified, with the task-relevant region '
                  'usable and in frame. A destination needs its usable opening or placement area, and a '
                  'physical reference needs the relevant information in readable order. Use partial when the '
                  'item is identified but the needed region, count, or reference information is cut off or '
                  'occluded; missing when there is no visual match; uncertain when the identity, count, or match '
                  'cannot be verified. Compare the actual appearance, label, or other identifying feature '
                  'of each candidate to the requirement. Mark a similar but inconclusive match uncertain. '
                  'Seeing an attribute in a reference is not evidence of the corresponding target object. '
                  'Count distinct physical instances only when required, without double counting. Do not invent '
                  'evidence from the text or infer that a currently unseen object is absent from the room. '
                  'The other views can only help locate objects and suggest how to adjust HEAD_FRONT. '
                  'For each listed ID return exactly one status. For additions use short Chinese names and '
                  'exclude robot components and avoid alternate names or duplicates of listed requirements. '
                  'If any required object '
                  'is partial, missing, or uncertain, propose at most one small next adjustment, pitch first '
                  'when it could help. Use only the available directions in the input. Reassess the results of '
                  'earlier moves and avoid oscillating. Suggest a base direction only with spatial evidence, with pitch set to '
                  'hold; the views cannot establish clearance. If location cannot be inferred or occlusion '
                  'requires rearranging the scene, choose hold for both and explain what to inspect manually. '
                  'Describe the evidence and rationale in Chinese. If everything is visible, choose hold for '
                  'both. Return JSON only: {"objects":[{"id":1,"status":"visible|partial|missing|uncertain",'
                  '"evidence":"short Chinese observation"}],"additional_objects":[{"name":"Chinese requirement",'
                  '"status":"visible|partial|missing|uncertain","evidence":"short Chinese observation"}],'
                  '"pitch":"hold|up|down",'
                  '"base":"hold|forward|backward|turn_left|turn_right","reason":"short Chinese explanation"}.')
        steps = [{key: step[key] for key in ('instruction', 'check', 'objects') if key in step} for step in subtasks]
        parts = [{'type': 'text', 'text': json.dumps({'goal': goal, 'subtasks': steps, 'cue': cue,
            'cue_entries': cue_entries, 'adjustment_options': options, 'required_objects': [
            {'id': index, 'name': name} for index, name in enumerate(objects, 1)]}, ensure_ascii=False)}]
        for name, jpeg in images.items():
            parts.extend(image_parts(name, jpeg))
        result = await self.request(prompt, parts, concise=True)
        if 'additional_objects' not in result:
            raise RunError('DeepSeek 未返回任务物体完整性检查')
        return visibility_result(result, objects)

    async def prepare_task(self, goal, front):
        prompt = ('Analyze what the original user goal requires, using HEAD_FRONT to resolve scene-dependent '
                  'references where possible. Translate the goal faithfully to English. First decide if a '
                  'separate physical reference must be read to determine identities or order. A task that '
                  'only describes an object by its relative position or appearance has no such reference. '
                  'If a reference is needed, provide '
                  'its name, its exact source phrase from the goal, and the reading rule. If that reference '
                  'determines which objects are needed, copy the exact phrase naming the unresolved group '
                  'into selection_excerpt; otherwise use null. Do not read the reference contents here. '
                  'Then list independently required physical objects, even if unseen. Include manipulated '
                  'items, sources, destinations, supports, and external tools when needed by the goal. Exclude '
                  'the deferred reference and the objects it selects, unrelated props, and robot components. '
                  'Every item must point to an exact phrase in the original goal that establishes why it is '
                  'needed. Resolve spatial descriptions or sets only when the image supports their identity '
                  'and count. Preserve unresolved descriptions if the image is incomplete. Return JSON only: '
                  '{"translation":"English goal","requirements":[{"name":"short Chinese object name",'
                  '"role":"target|source|destination|tool|support|reference",'
                  '"goal_excerpt":"verbatim goal phrase identifying the physical requirement"}],'
                  '"cue":{"name":"physical reference in Chinese","order":"reading rule in Chinese",'
                  '"source_excerpt":"verbatim reference phrase","selection_excerpt":null}}. '
                  'Use cue:null if no reference needs reading. Use at most 24 requirements.')
        draft = await self.request(prompt, [{'type': 'text', 'text': goal}, *image_parts('HEAD_FRONT', front)],
                                   concise=True)
        translation, requirements, cue = draft.get('translation'), draft.get('requirements'), draft.get('cue')
        if ('cue' not in draft or not valid_text(translation) or not isinstance(requirements, list) or
                len(requirements) > 24):
            raise RunError('任务转译缺少物体或线索信息')
        if cue is not None and (not isinstance(cue, dict) or not valid_text(cue.get('name')) or
                                not valid_text(cue.get('order'))):
            raise RunError('缺少现场线索的来源或读取规则')
        source = cue.get('source_excerpt') if cue else None
        selection = cue.get('selection_excerpt') if cue else None
        objects = []
        for item in requirements:
            if not isinstance(item, dict) or not valid_text(item.get('name')) or not valid_text(item.get('goal_excerpt')):
                raise RunError('有任务物体缺少名称或对应的任务文本')
            excerpt = item['goal_excerpt'].strip()
            if excerpt not in goal or excerpt == source:
                continue
            if (valid_text(selection) and selection in goal and
                    (excerpt == selection or (item.get('role') == 'target' and excerpt in selection))):
                continue
            objects.append(item['name'].strip())
        return {'translation': translation.strip(), 'required_objects': list(dict.fromkeys(objects)),
                'cue': {'name': cue['name'].strip(), 'order': cue['order'].strip()} if cue else None}

    async def observe_cue(self, goal, cue, images, options):
        front = await self.read_cue_frame(goal, cue, images['HEAD_FRONT'], options)
        if front['ready'] and 'CHEST_FRONT' in images:
            try:
                reference = await self.read_cue_frame(goal, cue, images['CHEST_FRONT'], options)
            except RunError:
                return front
            if reference['ready'] and len(reference['entries']) > len(front['entries']):
                reason = '胸部参考视角看到更多条目，头部画面尚未覆盖完整线索。'
                pitch = 'down' if front['box'][3] >= 900 else 'up' if front['box'][1] <= 100 else 'hold'
                front.update(ready=False, entries=[], reason=reason,
                             objects=[{'name': cue['name'], 'status': 'partial', 'evidence': reason}],
                             head={'direction': pitch, 'delta_deg': PITCH_OPTIONS[pitch]})
        return front

    async def read_cue_frame(self, goal, cue, front, options):
        parts = [{'type': 'text', 'text': json.dumps({'goal': goal, 'cue': cue, 'adjustment_options': options},
                                                    ensure_ascii=False)}]
        located = await self.request(
            'Locate the entire specified physical reference in HEAD_FRONT, including its background and '
            'outer edges. A readable subsection does not establish the whole reference. Before '
            'transcribing anything, check whether the full outside boundary is visible. '
            'Mark partial if a side meets the frame edge and assign '
            '0 or 1000 to the clipped coordinate. Give a tight rectangle [left,top,right,bottom] in '
            'normalized 0–1000 coordinates, or null if it cannot be located. Choose pitch down for a lower '
            'cutoff, up for an upper cutoff, or hold if no permitted vertical change would help. Return JSON '
            'only: {"status":"partial","box":[500,750,650,1000],"pitch":"down",'
            '"evidence":"brief Chinese description of the visible edges"}. '
            'Valid status values are visible, partial, missing and uncertain.',
            [*parts, *image_parts('HEAD_FRONT', front)], concise=True)
        status, pitch, evidence = located.get('status'), located.get('pitch'), located.get('evidence')
        box = located.get('box')
        if status in ('visible', 'partial'):
            if (not isinstance(box, list) or len(box) != 4 or
                    any(type(value) not in (int, float) or not 0 <= value <= 1000 for value in box) or
                    box[0] >= box[2] or box[1] >= box[3]):
                raise RunError('现场线索的定位框无效')
            if box[1] <= 25 or box[3] >= 975 or box[0] <= 25 or box[2] >= 975:
                status = 'partial'
                pitch = 'down' if box[3] >= 975 else 'up' if box[1] <= 25 else 'hold'
                evidence = '线索边缘贴近画面边界，需看全后再读取。'
        entries = []
        if status == 'visible':
            result = await self.request(
                'Transcribe this enlarged region of the physical cue in exactly the supplied reading order. '
                'Use consecutive positions on the cue, preserving repeats and the original values. Ignore '
                'surrounding objects. Report only the values needed by the goal in concise Chinese, '
                'preserving identity-defining attributes, text, numbers or symbols. Do not append numbering or the name of '
                'the reference. Follow the supplied reading rule exactly, including its direction. '
                'Return an empty array '
                'if any entry or position is ambiguous. '
                'JSON only: {"entries":["one selector"],"evidence":"short Chinese explanation of what is legible"}.',
                [*parts, *image_parts('HEAD_FRONT_CUE_CROP', cue_crop(front, box))], concise=True)
            entries, evidence = result.get('entries'), result.get('evidence')
            if (not isinstance(entries, list) or len(entries) > 24 or
                    any(not valid_text(item) or len(item.strip()) > 80 for item in entries)):
                raise RunError('现场线索的识别结果格式错误')
            if not entries:
                status = 'uncertain'
        assessed = visibility_result({'objects': [{'id': 1, 'status': status, 'evidence': evidence}],
                                      'pitch': pitch, 'base': 'hold', 'reason': evidence}, [cue['name']])
        assessed['entries'] = [item.strip() for item in entries] if assessed['ready'] else []
        assessed['box'] = box
        return assessed

    async def plan_from_cue(self, goal, draft, entries):
        prompt = ('Decompose the goal into necessary serial, independently verifiable manipulation subtasks. '
                  'Use all observed reference entries, preserving the given order, including repeated entries. '
                  'When the user calls for a separate operation per entry, make one concrete subtask per entry. '
                  'A joint operation can use consecutive entries in a single subtask. Resolve each entry '
                  'to the concrete object, location, action or condition for that step. Record the mapping '
                  'in entry_indexes. Preserve the requested operation and keep the necessary pick and place '
                  'of one item in a single subtask. '
                  f'{SUBTASK_WORDING}'
                  'Include every scene object '
                  'used by a subtask, including external tools and destinations. Exclude robot components. '
                  'Use short Chinese names for objects '
                  'and reuse the supplied names for the same physical object. Name distinct instances '
                  'separately only when needed to meet the goal. Keep their distinguishing attributes '
                  'in the object names. Return only JSON: {"subtasks":[{"entry_indexes":[1],'
                  '"objects":["required physical object"],"instruction":"specific English action",'
                  '"check":"observable completion condition"}]}. Entry indexes start at 1.')
        result = await self.request(prompt, json.dumps({'goal': goal, **draft, 'entries': entries},
                                                       ensure_ascii=False), concise=True)
        steps = result.get('subtasks')
        if not isinstance(steps, list) or not 1 <= len(steps) <= len(entries):
            raise RunError('未能根据现场线索生成任务计划')
        used, planned = [], []
        for step in steps:
            indexes = step.get('entry_indexes') if isinstance(step, dict) else None
            if (not isinstance(indexes, list) or not indexes or
                    any(type(index) is not int or not 1 <= index <= len(entries) for index in indexes) or
                    not valid_text(step.get('instruction')) or not valid_text(step.get('check'))):
                raise RunError('子任务缺少明确的线索条目、指令或验收条件')
            objects = step.get('objects')
            if (not isinstance(objects, list) or not 1 <= len(objects) <= 24 or
                    any(not valid_text(name) for name in objects)):
                raise RunError('有子任务缺少所需物体清单')
            used.extend(indexes)
            objects = [name.strip() for name in objects]
            planned.append({'instruction': step['instruction'].strip(), 'check': step['check'].strip(),
                            'objects': objects})
        if used != list(range(1, len(entries) + 1)):
            raise RunError('子任务遗漏了现场线索条目，或打乱了顺序')
        commands = await self.english_instructions([step['instruction'] for step in planned])
        for step, command in zip(planned, commands):
            step['instruction'] = command
        return planned

    async def review(self, subtask, instruction, request, *, gripper_transitions=()):
        prompt = ('Decide whether to allow another action chunk after a gripper change at a synchronous '
                  'WALL-X action boundary. Use the latest images, actual robot state, and current subtask. '
                  'The reported gripper changes trigger this review. Independently verify the physical result '
                  'in the images. An opening or closing alone does not prove a release or a successful grasp. '
                  'Return blocked if the scene is unsafe or the robot is manipulating or attempting to '
                  'manipulate the wrong object. Give no recovery action in that case. '
                  'Return done as soon as the exact requested object and the stated completion criterion '
                  'are supported by visible evidence. When placing an object, verify it was released and '
                  'is at the destination. An object still held or hovering is unfinished. '
                  'Return continue only when the criterion is clearly unmet, the intended object is '
                  'identified, and another action on this same subtask is appropriate. Keep the existing '
                  'instruction unless there is a specific, observed reason to change the next action. '
                  'Use one short English command for any correction, scoped to the same object and goal. '
                  'Return uncertain when identity, completion or the appropriate next action cannot be '
                  'confirmed, including ambiguous matches or relevant occlusions. Also classify the target '
                  'independently. Use wrong if the robot is handling or targeting a different object, '
                  'confirmed if the intended target is identifiable and consistent with the robot action, '
                  'or uncertain if the match cannot be verified. Use an empty instruction '
                  'for done, uncertain or blocked. Return JSON only: '
                  '{"status":"done|continue|uncertain|blocked","target":"confirmed|wrong|uncertain",'
                  '"instruction":"English correction or empty string",'
                  '"reason":"short Chinese explanation grounded in the observation"}.')
        sensor = request['observation']
        criterion = {key: subtask[key] for key in ('instruction', 'check', 'objects') if key in subtask}
        parts = [{'type': 'text', 'text': json.dumps({'subtask': criterion, 'current_instruction': instruction,
                                                     'gripper_transitions': gripper_transitions,
                                                     'actual_state': {arm: sensor['state'][arm]
                                                                      for arm in ('left_ee', 'right_ee')}},
                                                    default=lambda value: value.tolist())}]
        for name in IMAGE_KEYS:
            parts.extend(image_parts(name, sensor['images'][name]))
        result = await self.request(prompt, parts, concise=True)
        status, target, reason = result.get('status'), result.get('target'), result.get('reason')
        if (status not in ('done', 'continue', 'uncertain', 'blocked') or
                target not in ('confirmed', 'wrong', 'uncertain') or not valid_text(reason)):
            raise RunError('DeepSeek 复核结果缺少有效状态、目标核对或说明')
        if target == 'wrong':
            status = 'blocked'
        elif target == 'uncertain' and status != 'blocked':
            status = 'uncertain'
        revised = ''
        if status == 'continue':
            revised = result.get('instruction') or instruction
            if not valid_text(revised):
                raise RunError('DeepSeek 未返回有效的后续指令')
            (revised,) = await self.english_instructions([revised])
        return {'status': status, 'target': target, 'instruction': revised, 'reason': reason}


def valid_text(value):
    return isinstance(value, str) and 0 < len(value.strip()) <= 2000


def valid_wallx_instruction(value):
    if not valid_text(value):
        return False
    command = value.strip()
    if not command.isascii() or not command.isprintable():
        return False
    verb = re.match(r'[A-Za-z]+\b', command)
    return verb is not None and verb.group().lower() in WALLX_VERBS


def image_parts(name, image):
    if isinstance(image, bytes):
        image = base64.b64encode(image).decode('ascii')
    url = image if image.startswith('data:image/') else 'data:image/jpeg;base64,' + image
    return [{'type': 'text', 'text': name}, {'type': 'image_url', 'image_url': {'url': url}}]


def cue_crop(jpeg, box):
    try:
        with Image.open(BytesIO(jpeg)) as full:
            left, top, right, bottom = box
            padding_x, padding_y = (right - left) * 0.22, (bottom - top) * 0.22
            region = full.crop((max(0, left - padding_x) * full.width / 1000,
                                max(0, top - padding_y) * full.height / 1000,
                                min(1000, right + padding_x) * full.width / 1000,
                                min(1000, bottom + padding_y) * full.height / 1000)).convert('RGB')
            scale = 640 / max(region.size)
            region = region.resize(tuple(max(1, round(size * scale)) for size in region.size), Image.Resampling.BICUBIC)
            output = BytesIO()
            region.save(output, format='JPEG', quality=93)
            return output.getvalue()
    except (OSError, ValueError, ZeroDivisionError) as exc:
        raise RunError('头部画面中的线索区域无法放大读取') from exc


def visibility_result(result, objects):
    observed = result.get('objects')
    if not isinstance(observed, list) or len(observed) != len(objects):
        raise RunError('视野检查未覆盖全部任务物体')
    by_id = {}
    for item in observed:
        if (not isinstance(item, dict) or type(item.get('id')) is not int or
                item.get('status') not in VISIBILITY_STATES or not valid_text(item.get('evidence'))):
            raise RunError('视野检查返回了无效的物体状态')
        by_id[item['id']] = item
    if by_id.keys() != set(range(1, len(objects) + 1)):
        raise RunError('视野检查未覆盖全部任务物体')
    results = [{'name': name, 'status': by_id[index]['status'], 'evidence': by_id[index]['evidence'].strip()}
               for index, name in enumerate(objects, 1)]
    additional = result.get('additional_objects', [])
    if not isinstance(additional, list) or len(additional) > 24:
        raise RunError('补充物体清单格式错误')
    by_name = {item['name'].casefold(): item for item in results}
    for item in additional:
        if (not isinstance(item, dict) or not valid_text(item.get('name')) or
                item.get('status') not in VISIBILITY_STATES or not valid_text(item.get('evidence'))):
            raise RunError('有补充物体缺少名称、状态或证据')
        name = item['name'].strip()
        evidence = item['evidence'].strip()
        if name.casefold() in by_name:
            existing = by_name[name.casefold()]
            if existing['status'] != item['status']:
                existing.update(status='uncertain', evidence=f'两处核查结论不一致。{existing["evidence"]} / {evidence}')
            continue
        result_item = {'name': name, 'status': item['status'], 'evidence': evidence}
        results.append(result_item)
        by_name[name.casefold()] = result_item
    ready = all(item['status'] == 'visible' for item in results)
    pitch, base, reason = result.get('pitch'), result.get('base'), result.get('reason')
    if (not isinstance(pitch, str) or pitch not in PITCH_OPTIONS or not isinstance(base, str) or
            base not in BASE_OPTIONS or not valid_text(reason)):
        raise RunError('视野检查返回了无效的调整建议')
    if ready:
        pitch, base = 'hold', 'hold'
    elif pitch != 'hold':
        base = 'hold'
    unit, amount = BASE_OPTIONS[base]
    return {'ready': ready, 'objects': results, 'reason': reason.strip(),
            'head': {'direction': pitch, 'delta_deg': PITCH_OPTIONS[pitch]},
            'base': {'direction': base, 'unit': unit, 'amount': amount}}


def observe_grippers(evaluator, observation):
    arms = observation['observation']['state']
    try:
        return evaluator.observe({arm: arms[f'{arm}_ee']['gripper'] for arm in ('left', 'right')})
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise RunError('夹爪反馈缺失或无效，已停止下发动作') from exc


async def execute_batches(state, robot_socket, model_socket, reviewer, subtask_timeout=SUBTASK_TIMEOUT):
    try:
        async with asyncio.timeout(WALLX_TIMEOUT):
            metadata = await model_socket.recv()
            if unpack(metadata).get('action_horizon') not in (None, 32):
                raise RunError('当前 WALL-X 服务的动作长度与配置不一致')
            await robot_socket.send(metadata)
            observation = read_observation(await robot_socket.recv())
    except TimeoutError as exc:
        raise RunError('等待 WALL-X 握手或机器人的首帧观测超时') from exc

    evaluator = Evaluator(evaluator_spec())
    observe_grippers(evaluator, observation)
    for index, subtask in enumerate(state.subtasks):
        state.step = index
        state.instruction = subtask['instruction']
        state.batch = state.batch_sent = state.batch_completed = 0
        state.last_review = None
        state.deadline = asyncio.get_running_loop().time() + subtask_timeout
        budget = asyncio.timeout_at(state.deadline)
        state.emit('step', f'子任务 {index + 1} 开始', instruction=state.instruction)
        reset_history = True
        try:
            async with budget:
                while True:
                    if not valid_wallx_instruction(state.instruction):
                        raise RunError('子任务指令未通过英文校验，已停止发送给 WALL-X')
                    state.phase = 'executing'
                    state.batch += 1
                    state.batch_sent = state.batch_completed = 0
                    state.activity = '等待 WALL‑X 响应'
                    request = {**observation, 'instruction': state.instruction,
                               'normalization': 'provided', 'use_history': True,
                               'reset_history': reset_history,
                               'return_body': {'car_pose': False, 'head_pose': False, 'lift': False}}
                    reset_history = False
                    async with asyncio.timeout(WALLX_TIMEOUT):
                        state.requested += 1
                        started = time.perf_counter()
                        await model_socket.send(pack(request))
                        response = await model_socket.recv()
                        infer_ms = action_details(response)
                    state.returned += 1
                    state.batch_sent = 1
                    state.emit('wallx', f'WALL-X 返回第 {state.returned} 段',
                               instruction=state.instruction, rows=32,
                               api_ms=round((time.perf_counter() - started) * 1000), infer_ms=infer_ms)
                    state.activity = '等待机器人执行当前段'
                    await robot_socket.send(response)
                    # In sync mode the next fresh observation acknowledges the preceding segment.
                    observation = read_observation(await robot_socket.recv())
                    state.completed += 1
                    state.batch_completed = 1
                    transitions = observe_grippers(evaluator, observation)
                    if not transitions:
                        continue
                    state.phase = 'reviewing'
                    state.activity = '等待 DeepSeek 复核，暂停发送新动作'
                    changes = '、'.join(
                        ('左夹爪' if item['arm'] == 'left' else '右夹爪') +
                        ('张开' if item['to'] == 'open' else '闭合') for item in transitions)
                    state.emit('review', f'{changes}，暂停下发动作并复核', status='needs_review')
                    started = time.perf_counter()
                    verdict = await reviewer.review(subtask, state.instruction, observation,
                                                    gripper_transitions=transitions)
                    state.last_review = verdict
                    state.emit('review', verdict['reason'], status=verdict['status'],
                               ms=round((time.perf_counter() - started) * 1000))
                    if verdict['status'] == 'done':
                        subtask['status'] = 'done'
                        break
                    if verdict['status'] != 'continue':
                        message = '复核无法确认，已停止' if verdict['status'] == 'uncertain' else 'DeepSeek 请求停止'
                        raise RunError(f'{message}。{verdict["reason"]}')
                    revised = verdict['instruction'].strip()
                    state.emit('step', '继续当前子任务，从最新观测重新请求动作', instruction=revised)
                    reset_history = True
                    state.instruction = revised
        except TimeoutError as exc:
            if budget.expired():
                raise RunError(f'子任务 {index + 1} 已超时（{subtask_timeout:g} 秒）') from exc
            raise RunError('WALL-X 单次请求超时，停止当前子任务') from exc
        finally:
            state.deadline = None
            state.activity = ''

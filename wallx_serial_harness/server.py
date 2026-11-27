import argparse
import asyncio
import getpass
import ipaddress
import os
import secrets
import threading
import webbrowser
from contextlib import AsyncExitStack
from pathlib import Path
from urllib.parse import urlsplit

from aiohttp import web
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

from evaluator import evaluator_script, evaluator_spec
from robot import CameraFeed, Robot, RobotSession
from runner import DeepSeek, MAX_MESSAGE, RunError, RunState, execute_batches, valid_text


HERE = Path(__file__).resolve().parent
WALLX_URL = 'wss://maas-api.x2robot.com/v1/vla/wallx'
HEAD_LIMIT = 3
BASE_LIMIT = 2


class Controller:
    def __init__(self, robot, relay_url, wallx_key, planner, camera, head_preview=False):
        self.robot, self.relay_url = robot, relay_url
        self.wallx_key, self.planner = wallx_key, planner
        self.camera = camera
        self.head_preview = head_preview
        self.state = None
        self.evaluator_scripts = {}
        self.task = None
        self.ticket = None
        self.connection = None
        self.release = None
        self.hold = False
        self.stop_requested = False
        self.reset_status = 'idle'
        self.reset_error = ''

    @property
    def busy(self):
        return self.task is not None and not self.task.done()

    def start(self, goal):
        if self.busy:
            raise RunError('已有任务或复位在运行')
        if self.hold:
            message = '请现场检查后重启面板' if self.head_preview else '请确认机器人已停止，再使用双臂复位'
            raise RunError(f'上一轮停止或回零未确认。{message}')
        if self.head_preview and not self.planner.key:
            raise RunError('头部预演需要 DEEPSEEK_API_KEY')
        if not self.head_preview and (not self.wallx_key or not self.planner.key):
            raise RunError('需要 WALLX_API_KEY 和 DEEPSEEK_API_KEY')
        self.state = RunState(goal)
        self.evaluator_scripts.clear()
        self.stop_requested = False
        self.reset_status = 'idle'
        self.reset_error = ''
        self.task = asyncio.create_task(self.run())
        self.task.add_done_callback(self.finish_cancelled)

    def finish_cancelled(self, task):
        if task.cancelled() and self.task is task:
            self.state.phase = 'cancelled'
            self.state.emit('system', '任务已取消')

    def cancel(self):
        if (self.busy and self.reset_status != 'homing' and not self.stop_requested and
                self.state.phase not in ('stopping', 'homing')):
            self.stop_requested = True
            self.task.cancel()

    def start_reset(self, *, confirmed_stopped=False):
        if self.head_preview:
            raise RunError('双臂复位请使用正式执行面板')
        if self.busy:
            raise RunError('任务或复位正在运行，请等待结束')
        if self.hold and not confirmed_stopped:
            raise RunError('上一轮停止或回零未确认，请先在现场确认机器人已停止')
        self.reset_status = 'homing'
        self.reset_error = ''
        self.task = asyncio.create_task(self.reset_arms())

    async def reset_arms(self):
        try:
            await asyncio.to_thread(self.robot.home_arms)
        except Exception as exc:
            self.hold = True
            self.reset_status = 'failed'
            self.reset_error = str(exc) if isinstance(exc, RunError) else '双臂复位未获确认，请现场检查'
        else:
            self.hold = False
            self.reset_status = 'done'

    async def apply_view_motion(self, direction):
        if self.head_preview and direction not in ('up', 'down'):
            raise RunError('头部预演只允许调整头部俯仰')
        stop = threading.Event()
        movement = asyncio.create_task(asyncio.to_thread(self.robot.adjust_view, direction, stop))
        try:
            result = await asyncio.shield(movement)
        except asyncio.CancelledError:
            stop.set()
            try:
                result = await movement
            except (RunError, OSError) as exc:
                result = {'status': 'uncertain', 'message': str(exc)}
            if result['status'] == 'uncertain':
                self.hold = True
                self.state.error = result['message']
                self.state.emit('error', result['message'])
            raise
        if result['status'] == 'uncertain':
            self.hold = True
        if result['status'] not in ('moved', 'limited'):
            raise RunError(result['message'])
        return result

    async def next_view(self, after):
        try:
            async with asyncio.timeout(4):
                while (frames := self.camera.visibility_frames(after)) is None:
                    await asyncio.sleep(0.15)
                return frames
        except TimeoutError as exc:
            raise RunError('未收到新的头部画面，已停止启动任务') from exc

    def set_subtasks(self, steps):
        token = secrets.token_urlsafe(10)
        subtasks, scripts = [], {}
        spec = evaluator_spec()
        source = evaluator_script(spec)
        for index, step in enumerate(steps, 1):
            script_id = f'{token}-{index}'
            scripts[script_id] = (f'step-{index:02d}-evaluator.py', source)
            subtasks.append({**step, 'status': 'pending', 'evaluator': spec,
                             'evaluator_url': f'/evaluators/{script_id}.py'})
        self.evaluator_scripts = scripts
        self.state.subtasks = subtasks
        self.state.emit('plan', f'已生成 {len(scripts)} 个子任务评测器脚本')

    async def check_view(self):
        state = self.state
        state.emit('plan', 'DeepSeek 正在结合任务文本和头部画面识别所需物体')
        frames = await self.next_view(self.camera.head_version())
        draft = await self.planner.prepare_task(state.goal, frames['HEAD_FRONT'])
        state.translation, state.cue = draft['translation'], draft['cue']
        known = list(dict.fromkeys(draft['required_objects']))
        if state.cue:
            name = state.cue['name']
            state.required_objects = [name, *(item for item in known if item != name)]
        else:
            plan = await self.planner.plan(state.goal, draft)
            self.set_subtasks(plan['subtasks'])
            state.required_objects = list(dict.fromkeys([*known, *plan['required_objects']]))
            state.emit('plan', f'已得到 {len(state.subtasks)} 个串行子任务')
        pitch = ['up', 'down']
        base = [] if self.head_preview else ['forward', 'backward', 'turn_left', 'turn_right']
        head_pass = True
        head_moves = base_moves = 0
        while True:
            head_choices = pitch if head_moves < HEAD_LIMIT else []
            base_choices = base if base_moves < BASE_LIMIT and not (head_pass and head_choices) else []
            options = {'pitch': ['hold', *head_choices], 'base': ['hold', *base_choices],
                       'recent_moves': state.view_moves}
            cue_result = None
            if state.cue:
                state.phase = 'reading_cue'
                state.emit('view', f'正在从头部画面读取{state.cue["name"]}')
                cue_result = await self.planner.observe_cue(state.goal, state.cue, frames, options)
                if cue_result['ready'] and cue_result['entries'] != state.cue_entries:
                    state.phase = 'planning'
                    state.cue_entries = cue_result['entries']
                    state.emit('plan', '已读到现场线索，正在生成具体子任务')
                    steps = await self.planner.plan_from_cue(state.goal, draft, state.cue_entries)
                    self.set_subtasks(steps)
                    state.required_objects = list(dict.fromkeys(
                        [state.cue['name'], *known, *(name for step in steps for name in step['objects'])]))
            state.phase = 'checking_view'
            state.visibility = None
            state.emit('view', '正在逐项核对任务物体，并检查清单是否有遗漏')
            visibility = await self.planner.assess_view(
                state.goal, state.required_objects, frames, options, subtasks=state.subtasks,
                cue=state.cue, cue_entries=state.cue_entries if cue_result and cue_result['ready'] else ())
            if cue_result is not None:
                # The dedicated crop of this same frame establishes whether the reference is readable.
                visibility['objects'][0] = cue_result['objects'][0]
                visibility['ready'] = all(item['status'] == 'visible' for item in visibility['objects'])
                if not cue_result['ready']:
                    visibility['reason'] = cue_result['reason'] + ' ' + visibility['reason']
                    if cue_result['head']['direction'] in head_choices:
                        visibility['head'] = cue_result['head']
            state.visibility = visibility
            if state.visibility['ready']:
                state.emit('view', '头部视野检查通过，所有任务物体均已确认')
                return True
            head_direction = state.visibility['head']['direction']
            base_direction = state.visibility['base']['direction']
            use_head = head_direction in head_choices
            if not use_head and base_direction not in base_choices:
                if head_pass and head_choices and base and base_moves < BASE_LIMIT:
                    head_pass = False
                    continue
                if self.head_preview:
                    state.emit('view', '仍有必需物体未确认，请查看逐项结果')
                    return False
                raise RunError('自动调整后仍未确认全部目标可见：' + state.visibility['reason'])
            direction = head_direction if use_head else base_direction
            state.phase = 'adjusting_view'
            state.emit('view', '正在自动调节头部俯仰' if use_head else '正在通过避障导航微调底盘',
                       direction=direction)
            result = await self.apply_view_motion(direction)
            state.view_moves.append({'direction': direction, **result})
            state.emit('view', result['message'])
            if result['status'] == 'limited':
                if use_head:
                    pitch.remove(direction)
                else:
                    base = []
            elif use_head:
                head_moves += 1
            else:
                base_moves += 1
            head_pass = False
            frames = await self.next_view(self.camera.head_version())

    async def accept_robot(self, socket):
        if (not self.busy or socket.remote_address[0] != self.robot.host or self.ticket is None or
                socket.request.path != self.ticket or self.connection.done()):
            await socket.close(code=1008, reason='No matching robot session')
            return
        self.connection.set_result(socket)
        await self.release.wait()

    async def drive(self):
        async with asyncio.timeout(35):
            downstream = await self.connection
        self.state.emit('system', '同步 robot_client 已连接')
        async with connect(WALLX_URL, additional_headers={'Authorization': 'Bearer ' + self.wallx_key},
                           proxy=None, open_timeout=10, close_timeout=2, max_size=MAX_MESSAGE,
                           compression=None, ping_interval=None) as upstream:
            await execute_batches(self.state, downstream, upstream, self.planner)

    async def run(self):
        state = self.state
        robot_session = None
        starting = None
        waiting = None
        driving = None
        outcome = 'failed'
        try:
            all_visible = await self.check_view()
            if self.head_preview:
                state.phase = 'preview_done' if all_visible else 'preview_blocked'
                state.emit('system', '预演已停止，面板保留物体核查和规划结果')
                return
            state.phase = 'connecting'
            self.connection = asyncio.get_running_loop().create_future()
            self.release = asyncio.Event()
            self.ticket = '/run/' + secrets.token_urlsafe(18)
            robot_session = RobotSession(self.robot, self.relay_url + self.ticket)
            starting = asyncio.create_task(asyncio.to_thread(robot_session.start))
            await asyncio.shield(starting)
            waiting = asyncio.create_task(asyncio.to_thread(robot_session.wait))
            driving = asyncio.create_task(self.drive())
            done, _ = await asyncio.wait((waiting, driving), return_when=asyncio.FIRST_COMPLETED)
            if driving not in done:
                raise RunError('机器人推理会话提前结束')
            await driving
            outcome = 'done'
        except asyncio.CancelledError:
            outcome = 'cancelled'
            state.emit('system', '收到停止请求')
        except (RunError, TimeoutError, ConnectionClosed, OSError) as exc:
            state.error = str(exc) if isinstance(exc, RunError) else '连接中断或超时，当前任务已停止'
            state.emit('error', state.error)
        except Exception as exc:
            state.error = f'执行异常（{type(exc).__name__}）'
            state.emit('error', state.error)
        finally:
            self.ticket = None
            if self.connection is not None and not self.connection.done():
                self.connection.cancel()
            if driving is not None and not driving.done():
                driving.cancel()
                await asyncio.gather(driving, return_exceptions=True)
            if starting is not None and not starting.done():
                await asyncio.gather(starting, return_exceptions=True)
            if robot_session is not None and robot_session.channel is not None:
                state.phase = 'stopping'
                state.emit('system', '停止并关闭 robot_client 推理会话')
                if waiting is None:
                    waiting = asyncio.create_task(asyncio.to_thread(robot_session.wait))
                try:
                    robot_session.interrupt()
                    if not await asyncio.wait_for(asyncio.shield(waiting), timeout=20):
                        raise RunError('机器人未确认 STOP/CLOSE')
                except (OSError, TimeoutError, RunError):
                    outcome = 'failed'
                    self.hold = True
                    state.error = '停止未获机器人确认，请现场确认机械臂已停止'
                    state.emit('error', state.error)
                finally:
                    robot_session.close()
            if self.release is not None:
                self.release.set()
            self.connection = None
            self.release = None

        if outcome == 'done':
            state.phase = 'homing'
            state.emit('system', '全部子任务通过复核，双臂开始回零')
            try:
                await asyncio.to_thread(self.robot.home_arms)
                state.homed = True
                state.emit('system', '已确认双臂回零、控制器待机')
            except (RunError, OSError, TimeoutError):
                state.homed = False
                state.error = '任务完成，但双臂回零未获确认'
                state.emit('error', state.error)
                self.hold = True
                outcome = 'failed'
        if outcome in ('failed', 'cancelled') and state.step >= 0:
            subtask = state.subtasks[state.step]
            if subtask['status'] != 'done':
                subtask['status'] = outcome
        state.phase = outcome
        state.deadline = None
        state.emit('system', '任务会话已结束，面板保留本轮状态')


def make_app(controller, camera):
    app = web.Application(client_max_size=16384)

    async def index(_request):
        return web.FileResponse(HERE / 'index.html', headers={'Cache-Control': 'no-store'})

    async def status(_request):
        return web.json_response({'run': controller.state.public() if controller.state else None,
                                  'head_preview': controller.head_preview,
                                  'busy': controller.busy, 'hold': controller.hold,
                                  'reset': {'phase': controller.reset_status, 'error': controller.reset_error},
                                  'camera_connected': camera.connected, 'cameras': camera.describe()},
                                 headers={'Cache-Control': 'no-store'})

    async def frame(request):
        camera_id = int(request.match_info['camera'])
        jpg = camera.snapshot(camera_id)
        if jpg is None:
            raise web.HTTPServiceUnavailable()
        return web.Response(body=jpg, content_type='image/jpeg', headers={'Cache-Control': 'no-store'})

    async def download_evaluator(request):
        script = controller.evaluator_scripts.get(request.match_info['script'])
        if script is None:
            raise web.HTTPNotFound()
        filename, source = script
        return web.Response(text=source, content_type='text/x-python',
                            headers={'Content-Disposition': f'attachment; filename="{filename}"',
                                     'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff'})

    def verify_local_action(request):
        if request.host.split(':', 1)[0] not in ('127.0.0.1', 'localhost'):
            raise web.HTTPForbidden()
        origin = request.headers.get('Origin')
        if origin is not None and origin != 'http://' + request.host:
            raise web.HTTPForbidden()
        if request.content_type != 'application/json':
            raise web.HTTPUnsupportedMediaType()

    async def start(request):
        verify_local_action(request)
        try:
            body = await request.json()
        except ValueError:
            raise web.HTTPBadRequest(text='请求不是有效 JSON')
        goal = body.get('goal') if isinstance(body, dict) else None
        if not valid_text(goal):
            raise web.HTTPBadRequest(text='请输入 1–2000 个字符的任务')
        try:
            controller.start(goal.strip())
        except RunError as exc:
            raise web.HTTPConflict(text=str(exc)) from exc
        return web.json_response({'accepted': True}, status=202)

    async def stop(request):
        verify_local_action(request)
        controller.cancel()
        return web.json_response({'accepted': True}, status=202)

    async def reset(request):
        verify_local_action(request)
        try:
            body = await request.json()
        except ValueError:
            raise web.HTTPBadRequest(text='请求不是有效 JSON')
        if not isinstance(body, dict):
            raise web.HTTPBadRequest(text='请求不是有效 JSON 对象')
        try:
            controller.start_reset(confirmed_stopped=body.get('confirmed_stopped') is True)
        except RunError as exc:
            raise web.HTTPConflict(text=str(exc)) from exc
        return web.json_response({'accepted': True}, status=202)

    app.add_routes([web.get('/', index), web.get('/state', status), web.get(r'/frame/{camera:[0-3]}', frame),
                    web.get(r'/evaluators/{script:[A-Za-z0-9_-]+}.py', download_evaluator),
                    web.post('/start', start), web.post('/stop', stop), web.post('/reset', reset)])
    return app


def settings(path):
    allowed = {'WALLX_API_KEY', 'DEEPSEEK_API_KEY', 'DEEPSEEK_BASE_URL', 'AGENT_MODEL', 'ROBOT_SSH_PASSWORD'}
    values = {}
    if path.is_file():
        for line in path.read_text(encoding='utf-8-sig').splitlines():
            name, sep, value = line.strip().partition('=')
            if sep and name.strip() in allowed and value.strip():
                values[name.strip()] = value.strip()
    values.update({name: os.environ[name] for name in allowed if os.environ.get(name)})
    return values


async def serve_panel(args, config):
    robot = Robot(args.robot_ip, args.ssh_user, config.get('ROBOT_SSH_PASSWORD', ''))
    planner = DeepSeek(config.get('DEEPSEEK_API_KEY', ''),
                       config.get('DEEPSEEK_BASE_URL', 'https://api.deepseek.com'),
                       config.get('AGENT_MODEL', 'deepseek-flash'))
    camera = CameraFeed(robot)
    relay_url = '' if args.head_preview else f'ws://{args.relay_ip}:{args.relay_port}'
    controller = Controller(robot, relay_url, config.get('WALLX_API_KEY'), planner,
                            camera, head_preview=args.head_preview)
    controller.hold = args.start_held
    runner = web.AppRunner(make_app(controller, camera), access_log=None)
    await runner.setup()
    try:
        async with AsyncExitStack() as stack:
            if not args.head_preview:
                await stack.enter_async_context(serve(controller.accept_robot, args.relay_ip, args.relay_port,
                                                       max_size=MAX_MESSAGE, compression=None, ping_interval=None,
                                                       close_timeout=2))
            await web.TCPSite(runner, '127.0.0.1', args.panel_port).start()
            threading.Thread(target=camera.read, daemon=True).start()
            url = f'http://127.0.0.1:{args.panel_port}/'
            mode = 'head preview' if args.head_preview else f'relay: {controller.relay_url}'
            print(f'Panel: {url} | {mode}', flush=True)
            if not args.no_browser:
                webbrowser.open(url)
            try:
                await asyncio.Future()
            finally:
                controller.cancel()
                if controller.busy:
                    await asyncio.gather(controller.task, return_exceptions=True)
    finally:
        camera.close()
        await runner.cleanup()


def main():
    parser = argparse.ArgumentParser(description='Serial DeepSeek + WALL-X harness')
    parser.add_argument('--env-file', type=Path, default=HERE / '.env')
    parser.add_argument('--robot-ip', required=True, type=ipaddress.IPv4Address)
    parser.add_argument('--ssh-user', default='xr')
    parser.add_argument('--relay-ip', type=ipaddress.IPv4Address,
                        help='Host IPv4 reachable by the robot client (required outside head preview)')
    parser.add_argument('--relay-port', type=int, default=18003)
    parser.add_argument('--panel-port', type=int, default=8766)
    parser.add_argument('--head-preview', action='store_true', help='Head motion and planning only')
    parser.add_argument('--start-held', action='store_true', help='Preserve an existing robot hold across a panel restart')
    parser.add_argument('--no-browser', action='store_true')
    args = parser.parse_args()
    if not args.head_preview and args.relay_ip is None:
        parser.error('--relay-ip is required outside head preview')
    args.robot_ip = str(args.robot_ip)
    if args.relay_ip is not None:
        args.relay_ip = str(args.relay_ip)
    config = settings(args.env_file)
    base = urlsplit(config.get('DEEPSEEK_BASE_URL', 'https://api.deepseek.com'))
    if base.scheme != 'https' or not base.hostname or base.username or base.password or base.query or base.fragment:
        parser.error('DEEPSEEK_BASE_URL must be a valid HTTPS base URL')
    if not config.get('ROBOT_SSH_PASSWORD'):
        config['ROBOT_SSH_PASSWORD'] = getpass.getpass('Robot SSH password: ')
    try:
        asyncio.run(serve_panel(args, config))
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()

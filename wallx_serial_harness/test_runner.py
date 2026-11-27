import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from aiohttp.test_utils import TestClient, TestServer

from evaluator import evaluator_spec
from evaluator_template import Evaluator
from runner import DeepSeek, EMBODIMENT, RunError, RunState, execute_batches, pack, unpack, visibility_result
from server import Controller, make_app


def observation(left=0.05, right=0.05):
    pose = {'position': [0.2, 0.1, 0.3], 'rotation_rpy': [0.0, 0.0, 0.0]}
    return pack({'embodiment': EMBODIMENT, 'instruction': 'Original goal',
                 'observation': {'images': dict.fromkeys(('front', 'left_wrist', 'right_wrist'), b'fake-image'),
                                 'state': {'left_ee': {**pose, 'gripper': left},
                                           'right_ee': {**pose, 'gripper': right}}}})


class ModelSocket:
    def __init__(self, delay=0):
        self.requests = []
        self.metadata = False
        self.delay = delay

    async def send(self, frame):
        self.requests.append(unpack(frame))

    async def recv(self):
        if not self.metadata:
            self.metadata = True
            return pack({'action_horizon': 32})
        await asyncio.sleep(self.delay)
        arm = {'position': [[0.0, 0.0, 0.0]] * 32, 'rotation_rpy': [[0.0, 0.0, 0.0]] * 32,
               'gripper': [0.0] * 32}
        return pack({'actions': dict.fromkeys(('left_ee', 'right_ee'), arm)})


class RobotSocket:
    def __init__(self, readings=None):
        self.messages = []
        self.observations = 0
        self.readings = iter(readings) if readings is not None else None

    async def send(self, frame):
        self.messages.append(frame)

    async def recv(self):
        self.observations += 1
        return observation(*next(self.readings)) if self.readings is not None else observation()


class BatchTests(unittest.IsolatedAsyncioTestCase):
    async def test_non_english_instruction_is_never_sent_to_wallx(self):
        for command in ('抓起紫色丝带', 'Pick up 紫色丝带', 'Recoja la cinta morada'):
            with self.subTest(command=command):
                state = RunState('goal', subtasks=[{'instruction': command, 'check': 'Held'}])
                model, robot = ModelSocket(), RobotSocket()
                with self.assertRaisesRegex(RunError, '未通过英文校验'):
                    await execute_batches(state, robot, model, MagicMock(), subtask_timeout=5)
                self.assertEqual(model.requests, [])
                self.assertEqual(len(robot.messages), 1)

    async def test_invalid_gripper_feedback_stops_before_sending_an_action(self):
        step = {'instruction': 'Check target', 'check': 'Target confirmed'}
        state = RunState('goal', subtasks=[step])
        model, robot = ModelSocket(), RobotSocket([(None, 0.05)])
        reviewer = MagicMock(review=AsyncMock())
        with self.assertRaisesRegex(RunError, '夹爪反馈缺失或无效'):
            await execute_batches(state, robot, model, reviewer, subtask_timeout=5)
        self.assertEqual(model.requests, [])
        self.assertEqual(len(robot.messages), 1)
        reviewer.review.assert_not_called()

    async def test_opening_and_closing_pause_for_review_and_resume_the_same_step(self):
        state = RunState('中文任务', subtasks=[{'instruction': 'Put the block in the box', 'check': 'In the box'},
                                               {'instruction': 'Pick up the tool', 'check': 'Held'}])
        readings = [(1.2, 0.05), (1.22, 0.05), (0.5, 0.05), (0.52, 0.05), (1.1, 0.05), (0.5, 0.05)]
        model, robot = ModelSocket(), RobotSocket(readings)
        checks = []

        class Reviewer:
            async def review(self, subtask, instruction, observed, *, gripper_transitions):
                checks.append((state.completed, subtask['check'], gripper_transitions[0]['to']))
                if len(checks) == 1:
                    await asyncio.sleep(0)
                    assert len(model.requests) == 2
                    return {'status': 'continue', 'instruction': instruction, 'reason': '抓住了但还没放入'}
                return {'status': 'done', 'instruction': instruction, 'reason': '达到验收条件'}

        await execute_batches(state, robot, model, Reviewer(), subtask_timeout=5)
        self.assertEqual(checks, [(2, 'In the box', 'closed'), (4, 'In the box', 'open'), (5, 'Held', 'closed')])
        self.assertEqual([r['instruction'] for r in model.requests],
                         ['Put the block in the box'] * 4 + ['Pick up the tool'])
        self.assertEqual([r['reset_history'] for r in model.requests], [True, False, True, False, True])
        self.assertEqual(model.requests[2]['observation']['state']['left_ee']['gripper'], 0.5)
        self.assertEqual(len(robot.messages), 6)
        self.assertEqual([step['status'] for step in state.subtasks], ['done', 'done'])

    async def test_unsafe_or_uncertain_review_does_not_send_another_action(self):
        for status in ('blocked', 'uncertain'):
            with self.subTest(status=status):
                state = RunState('goal', subtasks=[{'instruction': 'Pick up the block', 'check': 'first'},
                                                  {'instruction': 'Put it in the box', 'check': 'second'}])
                model, robot = ModelSocket(), RobotSocket([(1.2, 0.05), (0.5, 0.05)])
                reviewer = MagicMock()
                reviewer.review = AsyncMock(return_value={'status': status, 'instruction': '',
                                                           'reason': '无法确认夹爪中的物体'})

                with self.assertRaisesRegex(RunError, '无法确认夹爪中的物体'):
                    await execute_batches(state, robot, model, reviewer, subtask_timeout=5)

                reviewer.review.assert_awaited_once()
                self.assertEqual(state.last_review['status'], status)
                self.assertEqual([r['instruction'] for r in model.requests], ['Pick up the block'])
                self.assertEqual(len(robot.messages), 2)

    async def test_subtask_timeout_while_reviewing_does_not_send_another_action(self):
        state = RunState('goal', subtasks=[{'instruction': 'Pick up the block', 'check': 'first'}])
        model, robot = ModelSocket(), RobotSocket([(1.2, 0.05), (0.5, 0.05)])

        async def wait_for_verdict(*_, **_context):
            await asyncio.Future()

        reviewer = MagicMock(review=AsyncMock(side_effect=wait_for_verdict))
        with self.assertRaisesRegex(RunError, '子任务 1 已超时'):
            await execute_batches(state, robot, model, reviewer, subtask_timeout=0.05)
        reviewer.review.assert_awaited_once()
        self.assertEqual(len(model.requests), 1)
        self.assertEqual(len(robot.messages), 2)

    async def test_subtask_timeout_stops_before_next_step(self):
        state = RunState('goal', subtasks=[{'instruction': 'Pick up the block', 'check': 'first'},
                                          {'instruction': 'Put it in the box', 'check': 'second'}])
        model, robot = ModelSocket(delay=0.1), RobotSocket()
        with self.assertRaisesRegex(RunError, '子任务 1 已超时'):
            await execute_batches(state, robot, model, MagicMock(), subtask_timeout=0.02)
        self.assertEqual([r['instruction'] for r in model.requests], ['Pick up the block'])
        self.assertEqual(len(robot.messages), 1)

    async def test_wrong_target_overrides_a_continue_verdict(self):
        deepseek = DeepSeek('', 'https://example.invalid', 'test')
        result = {'status': 'continue', 'target': 'wrong', 'instruction': 'Move the other object',
                  'reason': '夹爪正在移动另一个物体'}
        with patch.object(deepseek, 'request', AsyncMock(return_value=result)):
            verdict = await deepseek.review({'check': 'Correct object on plate'}, 'Place the correct object',
                                             unpack(observation()))
        self.assertEqual(verdict['status'], 'blocked')
        self.assertEqual(verdict['instruction'], '')


class InstructionLanguageTests(unittest.IsolatedAsyncioTestCase):
    async def test_cue_plan_translates_only_the_commands_that_need_repair(self):
        planner = DeepSeek('', 'https://example.invalid', 'test')
        chinese = '把紫色卷放入盒中'
        english = 'Place the red roll inside the box.'
        steps = {'subtasks': [
            {'entry_indexes': [1], 'objects': ['紫色卷', '盒子'], 'instruction': chinese, 'check': '已入盒'},
            {'entry_indexes': [2], 'objects': ['红色卷', '盒子'], 'instruction': english, 'check': '已入盒'},
        ]}
        translated = 'Place the purple roll inside the box.'
        reply = AsyncMock(side_effect=[steps, {'instructions': [translated]}])
        with patch.object(planner, 'request', reply):
            planned = await planner.plan_from_cue('放入盒子', {}, ['紫色', '红色'])
        self.assertEqual([step['instruction'] for step in planned], [translated, english])
        self.assertEqual(json.loads(reply.await_args.args[1]), {'instructions': [chinese]})

    async def test_review_retranslates_a_chinese_correction_or_stops(self):
        planner = DeepSeek('', 'https://example.invalid', 'test')
        result = {'status': 'continue', 'target': 'confirmed', 'instruction': '松开紫色卷',
                  'reason': '还需要松开'}
        case = ({'check': 'The purple roll is released'}, 'Place the purple roll inside the box.',
                unpack(observation()))
        with patch.object(planner, 'request',
                          AsyncMock(side_effect=[result, {'instructions': ['Release the purple roll.']}])):
            verdict = await planner.review(*case)
        self.assertEqual(verdict['instruction'], 'Release the purple roll.')
        with patch.object(planner, 'request', AsyncMock(side_effect=[result, {'instructions': ['松开紫色卷']}])):
            with self.assertRaisesRegex(RunError, '无法生成有效英文动作指令'):
                await planner.review(*case)


class EvaluatorTests(unittest.IsolatedAsyncioTestCase):
    async def test_plan_generates_one_downloadable_standalone_script_per_step(self):
        planner = DeepSeek('', 'https://example.invalid', 'test')
        steps = [
            {'instruction': 'Put the washer inside the box', 'check': 'Washer is inside'},
            {'instruction': 'Fasten the latch', 'check': 'Latch is fastened'},
        ]
        model_plan = {'translation': 'Put away the washer and fasten the latch', 'subtasks': steps,
                      'required_objects': ['垫圈', '盒子', '锁扣']}
        with patch.object(planner, 'request', AsyncMock(return_value=model_plan)):
            plan = await planner.plan('把垫圈放到盒子里，再扣好锁扣', {})
        controller = Controller(MagicMock(), '', None, planner, MagicMock(), head_preview=True)
        controller.state = RunState('任务')
        controller.set_subtasks(plan['subtasks'])
        async with TestClient(TestServer(make_app(controller, controller.camera))) as client:
            async with client.get(controller.state.subtasks[0]['evaluator_url']) as response:
                self.assertEqual(response.status, 200)
                self.assertIn('step-01-evaluator.py', response.headers['Content-Disposition'])
                source = await response.text()
            async with client.get(controller.state.subtasks[1]['evaluator_url']) as response:
                self.assertEqual(response.status, 200)
                self.assertIn('step-02-evaluator.py', response.headers['Content-Disposition'])
                self.assertEqual(await response.text(), source)

        readings = [1.23, 0.80, 0.50, 0.52, 1.14]
        frames = [{'frame': index, 'grippers': {'left': [angle], 'right': 0.05}}
                  for index, angle in enumerate(readings)]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'evaluator.py'
            path.write_text(source, encoding='utf-8')
            child = await asyncio.create_subprocess_exec(sys.executable, '-X', 'utf8', str(path),
                                                         stdin=asyncio.subprocess.PIPE,
                                                         stdout=asyncio.subprocess.PIPE,
                                                         stderr=asyncio.subprocess.PIPE)
            payload = '\n'.join(json.dumps(frame) for frame in frames).encode()
            output, error = await child.communicate(payload)
        self.assertEqual(child.returncode, 0, error.decode())
        self.assertEqual([json.loads(line)['event'] for line in output.splitlines()],
                         ['progress', 'progress', 'needs_review', 'progress', 'needs_review'])

    def test_both_grippers_can_change_in_the_same_observation(self):
        judge = Evaluator(evaluator_spec())
        self.assertEqual(judge.observe({'left': 0.1, 'right': 1.3}), [])
        self.assertEqual(judge.observe({'left': 0.82, 'right': 0.78}), [])
        self.assertEqual(judge.observe({'left': 0.96, 'right': 0.57}), [
            {'arm': 'left', 'from': 'closed', 'to': 'open', 'angle_rad': 0.96},
            {'arm': 'right', 'from': 'open', 'to': 'closed', 'angle_rad': 0.57},
        ])
        self.assertEqual(judge.observe({'left': 0.95, 'right': 0.55}), [])


class ManualResetTests(unittest.IsolatedAsyncioTestCase):
    async def test_locked_panel_requires_confirmation_and_unlocks_only_after_homing(self):
        import threading

        release = threading.Event()
        robot = MagicMock()
        robot.home_arms.side_effect = lambda: release.wait(timeout=3)
        camera = MagicMock(connected=True, describe=MagicMock(return_value=[]))
        controller = Controller(robot, '', 'test', MagicMock(key='test'), camera)
        controller.state = RunState('上一轮', phase='failed', error='停止未获机器人确认')
        controller.hold = True
        async with TestClient(TestServer(make_app(controller, camera))) as client:
            async with client.post('/reset', json={}) as response:
                self.assertEqual(response.status, 409)
            robot.home_arms.assert_not_called()
            async with client.post('/reset', json={'confirmed_stopped': True}) as response:
                self.assertEqual(response.status, 202)
            try:
                async with client.get('/state') as response:
                    active = await response.json()
                self.assertTrue(active['busy'])
                self.assertTrue(active['hold'])
                self.assertEqual(active['reset']['phase'], 'homing')
                async with client.post('/start', json={'goal': 'Move the block'}) as response:
                    self.assertEqual(response.status, 409)
                async with client.post('/reset', json={'confirmed_stopped': True}) as response:
                    self.assertEqual(response.status, 409)
                controller.cancel()
            finally:
                release.set()
                await asyncio.wait_for(controller.task, timeout=2)
            async with client.get('/state') as response:
                status = await response.json()
        self.assertFalse(status['busy'])
        self.assertFalse(status['hold'])
        self.assertEqual(status['reset']['phase'], 'done')
        self.assertEqual(status['run']['error'], '停止未获机器人确认')
        robot.home_arms.assert_called_once()

    async def test_failed_manual_reset_keeps_panel_locked(self):
        robot = MagicMock()
        robot.home_arms.side_effect = RunError('双臂回零未获到位和待机确认')
        controller = Controller(robot, '', None, MagicMock(), MagicMock())
        controller.start_reset()
        await controller.task
        self.assertTrue(controller.hold)
        self.assertEqual(controller.reset_status, 'failed')
        self.assertIn('未获到位', controller.reset_error)

    async def test_head_preview_cannot_call_manual_homing(self):
        robot = MagicMock()
        controller = Controller(robot, '', None, MagicMock(), MagicMock(), head_preview=True)
        with self.assertRaisesRegex(RunError, '正式执行面板'):
            controller.start_reset()
        robot.home_arms.assert_not_called()


class LifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def test_blocked_gripper_review_closes_session_without_advancing_subtasks(self):
        import threading

        verdict = {'status': 'blocked', 'instruction': '', 'reason': '夹错了物体'}
        planner = MagicMock(key='test', review=AsyncMock(return_value=verdict))
        downstream = RobotSocket([(1.2, 0.05), (0.5, 0.05)])
        robot, model = MagicMock(), ModelSocket()
        step = {'instruction': 'Place the washer', 'check': 'In the box'}
        later = {'instruction': 'Place the next washer', 'check': 'In the box'}
        controller = Controller(robot, '', 'test', planner, MagicMock())

        async def preflight():
            controller.set_subtasks([step, later])
            return True

        async def drive():
            await execute_batches(controller.state, downstream, model, planner, subtask_timeout=5)

        controller.check_view = preflight
        controller.drive = drive
        stopped = threading.Event()
        session = MagicMock(channel=object())
        session.interrupt.side_effect = stopped.set
        session.wait.side_effect = lambda: stopped.wait(timeout=2)
        with patch('server.RobotSession', return_value=session):
            controller.start('Test')
            await asyncio.wait_for(controller.task, timeout=3)

        self.assertEqual(controller.state.phase, 'failed')
        self.assertEqual([item['status'] for item in controller.state.subtasks], ['failed', 'pending'])
        self.assertEqual([item['instruction'] for item in model.requests], [step['instruction']])
        self.assertEqual(len(downstream.messages), 2)
        self.assertIn('夹错了物体', controller.state.error)
        planner.review.assert_awaited_once()
        session.interrupt.assert_called_once()
        session.close.assert_called_once()
        robot.home_arms.assert_not_called()

    async def test_cue_preview_rechecks_all_targets_and_tools_after_head_movement(self):
        planner = MagicMock(key='test')
        cue = {'name': '桌面色卡', 'order': '从上到下'}
        goal = '按照桌面色卡，从上到下用镊子把对应颜色丝带放入盒子。'
        draft = {'translation': 'Use tweezers to put ribbons in the box in color card order',
                 'required_objects': ['盒子', '镊子'], 'cue': cue}
        planner.prepare_task = AsyncMock(return_value=draft)
        planner.observe_cue = AsyncMock(side_effect=[
            {'ready': False, 'head': {'direction': 'down', 'delta_deg': 5}, 'reason': '边缘被切掉',
             'objects': [{'name': '桌面色卡', 'status': 'partial', 'evidence': '只能看到上半部'}]},
            {'ready': True, 'entries': ['粉色', '绿色', '粉色'],
             'objects': [{'name': '桌面色卡', 'status': 'visible', 'evidence': '三个条目均可读'}]},
        ])
        targets = ['第一条粉色丝带', '绿色丝带', '第二条粉色丝带']
        planner.plan_from_cue = AsyncMock(return_value=[
            {'instruction': f'用镊子把{target}放入盒子', 'check': '已入盒', 'objects': [target, '盒子', '镊子']}
            for target in targets
        ])
        first_objects = ['桌面色卡', '盒子', '镊子']
        final_objects = [*first_objects, *targets]
        planner.assess_view = AsyncMock(side_effect=[
            visible_objects(first_objects),
            visible_objects(final_objects),
        ])
        camera = MagicMock()
        camera.visibility_frames.side_effect = [{'HEAD_FRONT': b'before'}, {'HEAD_FRONT': b'after'}]
        robot = MagicMock()
        robot.adjust_view.return_value = {'status': 'moved', 'message': '头部到位'}
        controller = Controller(robot, 'ws://localhost:18003', None, planner, camera, head_preview=True)
        with patch('server.RobotSession') as session, patch('server.connect') as wallx:
            controller.start(goal)
            await asyncio.wait_for(controller.task, timeout=1)
            session.assert_not_called()
            wallx.assert_not_called()
        robot.adjust_view.assert_called_once()
        self.assertEqual(robot.adjust_view.call_args.args[0], 'down')
        robot.home_arms.assert_not_called()
        planner.prepare_task.assert_awaited_once_with(goal, b'before')
        self.assertEqual(planner.observe_cue.call_args.args[2]['HEAD_FRONT'], b'after')
        planner.plan_from_cue.assert_awaited_once_with(goal, draft, ['粉色', '绿色', '粉色'])
        self.assertEqual([call.args[1] for call in planner.assess_view.await_args_list],
                         [first_objects, final_objects])
        self.assertEqual(planner.assess_view.await_args.args[2]['HEAD_FRONT'], b'after')
        self.assertEqual(controller.state.phase, 'preview_done')
        self.assertEqual(controller.state.cue_entries, ['粉色', '绿色', '粉色'])
        self.assertEqual([step['instruction'] for step in controller.state.subtasks],
                         [f'用镊子把{target}放入盒子' for target in targets])
        self.assertEqual(controller.state.requested, 0)

    async def test_unreadable_cue_still_checks_the_other_objects(self):
        planner = MagicMock(key='test')
        planner.prepare_task = AsyncMock(return_value={'translation': 'Sort by the labels',
                                                       'required_objects': ['托盘'],
                                                       'cue': {'name': '顺序表', 'order': '从左到右'}})
        planner.observe_cue = AsyncMock(return_value={
            'ready': False, 'head': {'direction': 'hold'}, 'reason': '顺序表被遮住',
            'objects': [{'name': '顺序表', 'status': 'partial', 'evidence': '遮挡'}],
        })
        planner.assess_view = AsyncMock(return_value=visible_objects(['顺序表', '托盘']))
        camera = MagicMock()
        camera.visibility_frames.return_value = {'HEAD_FRONT': b'frame'}
        controller = Controller(MagicMock(), '', None, planner, camera, head_preview=True)
        controller.start('按顺序表摆放物体到托盘上')
        await controller.task
        self.assertEqual(controller.state.phase, 'preview_blocked')
        self.assertIn('顺序表被遮住', controller.state.visibility['reason'])
        self.assertEqual([obj['status'] for obj in controller.state.visibility['objects']], ['partial', 'visible'])
        self.assertEqual(controller.state.subtasks, [])
        planner.plan_from_cue.assert_not_called()

    async def test_newly_discovered_requirement_can_block_a_direct_task_preview(self):
        planner = MagicMock(key='test')
        draft = {'translation': 'Put the washer on the spindle', 'required_objects': ['垫圈'], 'cue': None}
        planner.prepare_task = AsyncMock(return_value=draft)
        planner.plan = AsyncMock(return_value={**draft, 'subtasks': [{'instruction': 'Fit washer', 'check': 'Fitted'}]})
        assessed = visible_objects(['垫圈'], [{'name': '芯轴', 'status': 'missing', 'evidence': '头部未拍到'}])
        planner.assess_view = AsyncMock(return_value=assessed)
        camera = MagicMock()
        camera.visibility_frames.return_value = {'HEAD_FRONT': b'frame'}
        controller = Controller(MagicMock(), '', None, planner, camera, head_preview=True)
        with patch('server.RobotSession') as session:
            controller.start('把垫圈套在芯轴上')
            await controller.task
            session.assert_not_called()
        self.assertEqual(controller.state.phase, 'preview_blocked')
        self.assertEqual(controller.state.visibility['objects'][-1]['name'], '芯轴')

    async def test_head_adjustment_precedes_robot_start_and_uses_fresh_view(self):
        draft = {'translation': 'Put the block on the plate', 'required_objects': ['block', 'plate'],
                 'subtasks': [{'instruction': 'Put the block on the plate', 'check': 'Block on plate'}]}
        planner = MagicMock(key='test')
        planner.prepare_task = AsyncMock(return_value={**draft, 'cue': None})
        planner.plan = AsyncMock(return_value=draft)
        planner.assess_view = AsyncMock(side_effect=[{'ready': False, 'head': {'direction': 'down'},
                                                     'base': {'direction': 'hold'}}, {'ready': True}])
        camera = MagicMock()
        camera.head_version.side_effect = [10, 14]
        camera.visibility_frames.side_effect = [{'HEAD_FRONT': b'incomplete'}, {'HEAD_FRONT': b'complete'}]
        robot = MagicMock()
        robot.adjust_view.return_value = {'status': 'moved', 'message': 'confirmed'}
        controller = Controller(robot, 'ws://localhost:18003', 'test', planner, camera)
        with patch('server.RobotSession', side_effect=RunError('end test before motion')) as robot_session:
            controller.start('把方块放进盘子')
            await asyncio.wait_for(controller.task, timeout=1)
            self.assertEqual([call.args[0] for call in camera.visibility_frames.call_args_list], [10, 14])
            self.assertEqual(planner.assess_view.call_count, 2)
            self.assertEqual(planner.assess_view.call_args_list[0].args[3]['base'], ['hold'])
            self.assertEqual(robot.adjust_view.call_args.args[0], 'down')
            robot_session.assert_called_once()

    async def test_base_fallback_unavailability_blocks_wallx(self):
        planner = MagicMock(key='test')
        planner.prepare_task = AsyncMock(return_value={'translation': 'Goal', 'required_objects': ['block'], 'cue': None})
        planner.plan = AsyncMock(return_value={'translation': 'Goal', 'required_objects': ['block'],
                                               'subtasks': [{'instruction': 'Move', 'check': 'Placed'}]})
        missing = {'ready': False, 'head': {'direction': 'hold'}, 'base': {'direction': 'hold'}, 'reason': '仍未看到'}
        base_move = {**missing, 'base': {'direction': 'backward'}}
        planner.assess_view = AsyncMock(side_effect=[missing, base_move, missing])
        camera = MagicMock()
        camera.visibility_frames.return_value = {'HEAD_FRONT': b'frame'}
        robot = MagicMock()
        robot.adjust_view.return_value = {'status': 'limited', 'message': '底盘避障导航未激活'}
        controller = Controller(robot, 'ws://localhost:18003', 'test', planner, camera)
        with patch('server.RobotSession') as robot_session:
            controller.start('测试')
            await asyncio.wait_for(controller.task, timeout=1)
            robot_session.assert_not_called()
        self.assertEqual(robot.adjust_view.call_args.args[0], 'backward')
        self.assertEqual(controller.state.phase, 'failed')
        self.assertEqual(planner.assess_view.call_args.args[3]['base'], ['hold'])

    async def test_homing_only_after_clean_stop_and_successful_run(self):
        for successful in (True, False):
            calls = []

            class Session:
                def __init__(self, *_):
                    import threading
                    self.channel = None
                    self.stopped = threading.Event()

                def start(self):
                    self.channel = object()

                def wait(self):
                    return self.stopped.wait(timeout=1)

                def interrupt(self):
                    calls.append('stop')
                    self.stopped.set()

                def close(self):
                    calls.append('close')

            class Planner:
                key = 'test'

                async def prepare_task(self, goal, front):
                    return {'translation': 'Goal', 'required_objects': ['block'], 'cue': None}

                async def plan(self, goal, draft):
                    return {'translation': 'Goal', 'required_objects': ['block'],
                            'subtasks': [{'instruction': 'Move', 'check': 'Placed'}]}

                async def assess_view(self, goal, objects, frames, options, **context):
                    return {'ready': True}

            robot = MagicMock()
            robot.home_arms.side_effect = lambda: calls.append('home')
            camera = MagicMock()
            camera.visibility_frames.return_value = {'HEAD_FRONT': b'visible'}
            controller = Controller(robot, 'ws://localhost:18003', 'test', Planner(), camera)

            async def drive():
                if not successful:
                    raise RunError('simulated failure')

            controller.drive = drive
            with patch('server.RobotSession', Session):
                controller.start('任务')
                await controller.task
            self.assertEqual(calls, ['stop', 'close', 'home'] if successful else ['stop', 'close'])
            self.assertEqual(controller.state.phase, 'done' if successful else 'failed')


def visible_objects(names, additional=()):
    return visibility_result({'objects': [{'id': index, 'status': 'visible', 'evidence': '可辨认'}
                                          for index, _ in enumerate(names, 1)],
                              'additional_objects': list(additional), 'pitch': 'hold', 'base': 'hold',
                              'reason': '按头部画面核对'}, names)


class VisibilityTests(unittest.TestCase):
    def test_conflicting_duplicate_needs_confirmation(self):
        assessed = visible_objects(['托盘'], [{'name': '托盘', 'status': 'partial', 'evidence': '托盘边缘裁切'}])
        self.assertFalse(assessed['ready'])
        self.assertEqual([item['status'] for item in assessed['objects']], ['uncertain'])

    def test_visibility_requires_a_result_for_every_object_and_suggests_one_adjustment(self):
        objects = ['yellow block', 'pink plate']
        result = {'objects': [{'id': 2, 'status': 'partial', 'evidence': '盘沿被裁切'},
                              {'id': 1, 'status': 'visible', 'evidence': '可辨认'}],
                  'pitch': 'down', 'base': 'backward', 'reason': '先低头查看桌面下缘'}
        assessed = visibility_result(result, objects)
        self.assertFalse(assessed['ready'])
        self.assertEqual(assessed['objects'][0]['name'], 'yellow block')
        self.assertEqual(assessed['head']['delta_deg'], 5)
        self.assertEqual(assessed['base']['direction'], 'hold')
        result['pitch'] = 'hold'
        self.assertEqual(visibility_result(result, objects)['base']['amount'], 5)
        result['objects'][0]['id'] = 1
        with self.assertRaises(RunError):
            visibility_result(result, objects)

"""Offline checks of the on-site harness (no robot, no WALLX, no DeepSeek) - same style as the organiser's
test_harness.py. Run: python -m unittest -v test_onsite.py   (from this directory)"""
import asyncio
import os
import sys
import tempfile
import time
import unittest

import numpy as np

os.environ.update(AGENT_DIR=tempfile.mkdtemp(), AGENT_VERIFY_EVERY="2", AGENT_MIN_CHUNKS="1")
import onsite_harness as oh  # noqa: E402

oh.setup_env("task", __import__("pathlib").Path(os.environ["AGENT_DIR"]))
import agent_proxy  # noqa: E402
from websockets.asyncio.client import connect  # noqa: E402
from websockets.asyncio.server import serve  # noqa: E402
from websockets.exceptions import ConnectionClosed  # noqa: E402

pack, unpack = oh.official.pack, oh.official.unpack
PLAN_DELAY = 1.5


class FakeLLM:
    """Planner answers slowly (like DeepSeek's reasoning); the monitor says done / complete."""
    calls, seconds = 0, 0.0

    def ask_json(self, system, content, **kw):
        self.calls += 1
        if "task planner" in system:
            time.sleep(PLAN_DELAY)
            return {"steps": [{"instruction": "put the red tape roll into the brown box", "arm": "both", "check": "in box"}]}
        return {"status": "done", "complete": True, "seen": "fake", "reason": "fake"}


agent_proxy.DeepSeek = lambda *a, **k: FakeLLM()
agent_proxy.Agent._save = lambda self, views, tag: None


def observation(goal="Put the tape roll into the brown box.", lx=0.30, g=0.0):
    return {
        "embodiment": "quanta_x1_pro/gripper-g", "normalization": "provided", "instruction": goal,
        "observation": {
            "state": {"left_ee": {"position": [lx, 0.27, 0.18], "rotation_rpy": [0, 0, 0], "gripper": g},
                      "right_ee": {"position": [0.30, -0.27, 0.18], "rotation_rpy": [0, 0, 0], "gripper": g}},
            "images": {n: "data:image/jpeg;base64,aW1hZ2U=" for n in ("front", "left_wrist", "right_wrist")},
        },
        "control_context": {"left": [None] * 7, "right": [None] * 7},
    }


def reply(moving=True):
    p = np.linspace(0, 0.05 if moving else 0.0, 32)[:, None] * np.ones((1, 3))
    return pack({"embodiment": "quanta_x1_pro/gripper-g",
                 "actions": {a: {"position": p, "rotation_rpy": np.zeros((32, 3)), "gripper": np.zeros(32)}
                             for a in ("left_ee", "right_ee")}})


class OnsiteTests(unittest.IsolatedAsyncioTestCase):
    async def _relay(self, backend, n_requests, goal=None, fast_wait=0.3, run_dir=None, grasp_feedback=False,
                     audit_actions=False, guard_actions=False):
        received, got, closed = [], [], None
        async with serve(backend(received), "127.0.0.1", 0) as upstream:
            uri = f"ws://127.0.0.1:{upstream.sockets[0].getsockname()[1]}"
            relay = oh.OnsiteHarness(uri, {"Authorization": "Bearer test"},
                                     agent_factory=lambda: oh.OnsiteAgent(agent_proxy, fast_wait=fast_wait,
                                                                          grasp_feedback=grasp_feedback,
                                                                          guard_actions=guard_actions), run_dir=run_dir,
                                     audit_actions=audit_actions, guard_actions=guard_actions)
            async with serve(relay.handle, "127.0.0.1", 0) as server:
                async with connect(f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}") as client:
                    await client.recv()
                    try:
                        for _ in range(n_requests):
                            t0 = time.monotonic()
                            await client.send(pack(observation(goal) if goal else observation()))
                            got.append((await client.recv(), time.monotonic() - t0))
                    except ConnectionClosed as exc:
                        closed = exc.rcvd.code if exc.rcvd else None
        return received, got, closed

    async def test_action_audit_keeps_ground_truth_and_stops_on_invalid_chunk(self):
        import json
        from pathlib import Path

        original = reply()
        invalid = unpack(original)
        invalid["actions"]["left_ee"]["gripper"] = np.full(32, 1.89)
        invalid = pack(invalid)

        def backend(received):
            async def run(ws):
                await ws.send(pack({"action_horizon": 32, "row_dt_s": 0.0337}))
                async for frame in ws:
                    received.append(unpack(frame))
                    await ws.send(original if len(received) == 1 else invalid)
                    if len(received) == 2:
                        await ws.wait_closed()
                        return
            return run

        with tempfile.TemporaryDirectory() as path:
            run_dir = Path(path)
            _, got, closed = await self._relay(backend, 2, run_dir=run_dir, audit_actions=True)
            self.assertEqual([frame for frame, _ in got], [original])
            self.assertEqual(closed, 1011)
            records = [json.loads(row) for row in next((run_dir / "action_audit").glob("*.jsonl")).read_text().splitlines()]
            meta, good, bad = records
            self.assertEqual(meta["action_horizon"], 32)
            self.assertEqual(len(good["raw_actions"]["left_ee"]), 32)
            self.assertIsNone(good["adjusted_actions"])
            self.assertIn("wallx_ms", good)
            self.assertIn("gripper range", bad["reason"])
            failure_sample = next((run_dir / "calib").glob("*/01_state.json"))
            self.assertEqual(json.loads(failure_sample.read_text())["instruction"], good["goal"])

    async def test_action_audit_records_original_and_modified_chunks(self):
        import json
        from pathlib import Path
        from unittest.mock import patch

        original = unpack(reply())
        adjusted = unpack(reply())
        adjusted["actions"]["right_ee"]["position"] = original["actions"]["right_ee"]["position"] + 0.001
        original, adjusted = pack(original), pack(adjusted)

        def backend(received):
            async def run(ws):
                await ws.send(pack({"action_horizon": 32}))
                async for frame in ws:
                    received.append(unpack(frame))
                    await ws.send(original)
            return run

        with tempfile.TemporaryDirectory() as path, patch.object(oh.OnsiteAgent, "guard_reply", return_value=adjusted):
            run_dir = Path(path)
            _, got, _ = await self._relay(backend, 1, run_dir=run_dir, fast_wait=3.0, grasp_feedback=True,
                                          audit_actions=True, guard_actions=True)
            self.assertEqual([frame for frame, _ in got], [adjusted])
            trace = next((run_dir / "action_audit").glob("*.jsonl")).read_text().splitlines()
            event = json.loads(trace[1])
            self.assertNotEqual(event["instruction"], event["goal"])
            self.assertAlmostEqual(event["raw_actions"]["right_ee"][0][0], 0.0)
            self.assertAlmostEqual(event["adjusted_actions"]["right_ee"][0][0], 0.001)

    async def test_slow_planner_does_not_block_and_reply_is_byte_exact(self):
        rep = reply()

        def backend(received):
            async def run(ws):
                await ws.send(pack({"model": "mock"}))
                async for frame in ws:
                    received.append(unpack(frame))
                    await ws.send(rep)
            return run
        received, got, closed = await self._relay(backend, 6)
        self.assertTrue(all(r == rep for r, _ in got))                       # replies forwarded unchanged
        self.assertLess(max(dt for _, dt in got), PLAN_DELAY)                  # no request waited for the planner
        inst = [x["instruction"] for x in received]
        self.assertEqual(inst[0], "Put the tape roll into the brown box.")    # task text while DeepSeek plans
        self.assertIn("put the red tape roll into the brown box", inst)       # then the planned command
        for x in received:                                                     # only the instruction is changed
            self.assertEqual(x["observation"], observation()["observation"])
            self.assertEqual(x["control_context"], observation()["control_context"])

    async def test_calibration_dump_keeps_real_state_and_images(self):
        import json
        from pathlib import Path

        def backend(received):
            async def run(ws):
                await ws.send(pack({"model": "mock"}))
                async for frame in ws:
                    received.append(unpack(frame))
                    await ws.send(reply())
            return run
        run_dir = Path(tempfile.mkdtemp())
        await self._relay(backend, 8, run_dir=run_dir)
        sess = list((run_dir / "calib").iterdir())
        self.assertEqual(len(sess), 1)
        files = sorted(p.name for p in sess[0].iterdir())
        self.assertIn("00_front.jpg", files)
        self.assertEqual(len([f for f in files if f.endswith("_state.json")]), oh.CALIB_N)   # only the first N
        meta = json.loads((sess[0] / "00_state.json").read_text())
        self.assertEqual(meta["state"]["left_ee"]["position"], [0.30, 0.27, 0.18])
        self.assertIn("left_ee", meta["response_first_rows"])
        self.assertEqual((sess[0] / "00_front.jpg").read_bytes(), b"image")

    async def test_grasp_feedback_sends_pickup_first_and_keeps_action_bytes(self):
        rep = reply()

        def backend(received):
            async def run(ws):
                await ws.send(pack({"model": "mock"}))
                async for frame in ws:
                    received.append(unpack(frame))
                    await ws.send(rep)
            return run

        received, got, _ = await self._relay(backend, 1, grasp_feedback=True)
        self.assertEqual(received[0]["instruction"], "pick up the red tape roll")
        self.assertEqual(got[0][0], rep)

    async def test_verbatim_d1_instruction_reaches_the_policy_in_english(self):
        from unittest.mock import patch

        rep = reply()

        def backend(received):
            async def run(ws):
                await ws.send(pack({"model": "mock"}))
                async for frame in ws:
                    received.append(unpack(frame))
                    await ws.send(rep)
            return run

        goal = "把丝带卷放进收纳盒。"
        with patch.object(oh, "VERBATIM_DEMO", "d1"):
            received, got, _ = await self._relay(backend, 1, goal=goal, grasp_feedback=True)
        # the Chinese case text becomes "Put the tape roll into the brown box.": same plan and pickup-first command
        self.assertEqual(received[0]["instruction"], "pick up the red tape roll")
        self.assertEqual(got[0][0], rep)

    async def test_auto_demo_serves_each_webui_case_with_its_policy(self):
        import json
        from pathlib import Path
        from threading import Event
        from unittest.mock import patch
        from deepseek import _call_log

        rep = reply()
        received = []

        async def backend(ws):
            await ws.send(pack({"model": "mock", "action_horizon": 32}))
            async for frame in ws:
                received.append(unpack(frame)["instruction"])
                await ws.send(rep)

        d4_look_logged = Event()

        class LoggingLLM(FakeLLM):
            timeout = 25

            def ask_json(self, system, content, **kw):
                _call_log(role="planner" if "task planner" in system else "vision")
                return super().ask_json(system, content, **kw)

            def chat(self, system, content, **kw):
                _call_log(role="vision")
                d4_look_logged.set()
                return '{"box":"left"}'

        goals = ("把丝带卷放进收纳盒。", "掀开毛巾放到桌面一侧，再把露出的四件物品都放进收纳盒。")
        with tempfile.TemporaryDirectory() as tmp, patch.object(agent_proxy, "DeepSeek", lambda *a, **k: LoggingLLM()):
            async with serve(backend, "127.0.0.1", 0) as upstream:
                uri = f"ws://127.0.0.1:{upstream.sockets[0].getsockname()[1]}"
                def factory():
                    return oh.OnsiteAgent(agent_proxy, fast_wait=0.3, grasp_feedback=True,
                                          agent_factory=oh.auto_demo_agent(agent_proxy))

                relay = oh.OnsiteHarness(uri, {}, agent_factory=factory, run_dir=Path(tmp),
                                         audit_actions=True, auto_demo=True)
                async with serve(relay.handle, "127.0.0.1", 0) as server:
                    target = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
                    async with connect(target) as first, connect(target) as second:
                        await first.recv()
                        await second.recv()
                        for client, goal in zip((first, second), goals):
                            await client.send(pack(observation(goal)))
                            await client.recv()
                        self.assertTrue(await asyncio.to_thread(d4_look_logged.wait, 3))

                cases = {}
                for case in Path(tmp).glob("*_webui-eval_*"):
                    events = [json.loads(line) for line in (case / "agent_log.jsonl").read_text().splitlines()]
                    demo = next(e["demo"] for e in events if e["event"] == "auto_demo")
                    audits = list((case / "action_audit").glob("*.jsonl"))
                    self.assertEqual(len(audits), 1)
                    log = [json.loads(line) for line in (case / "llm_log.jsonl").read_text().splitlines()]
                    cases[demo] = {e["role"] for e in log}
                self.assertIn("planner", cases["d1"])
                self.assertEqual(cases["d4"], {"vision"})
        self.assertEqual(received, ["pick up the red tape roll", "Pick up the large towel."])
        with patch.dict(os.environ, {"AGENT_BLIND_DEMO": "1"}):
            self.assertFalse(oh.OnsiteHarness("ws://x", {}, auto_demo=True).single_session)
            self.assertTrue(oh.OnsiteHarness("ws://x", {}).single_session)

    async def test_auto_demo_holds_after_completion_until_webui_disconnects(self):
        received = []

        async def backend(ws):
            await ws.send(pack({"action_horizon": 32}))
            async for frame in ws:
                received.append(frame)

        class CompletedAgent(oh.OnsiteAgent):
            def step(self, observation, goal):
                if goal == "unread scene":
                    raise ValueError("The current view did not yield a plan")
                return None

        async with serve(backend, "127.0.0.1", 0) as upstream:
            uri = f"ws://127.0.0.1:{upstream.sockets[0].getsockname()[1]}"
            relay = oh.OnsiteHarness(uri, {}, agent_factory=lambda: CompletedAgent(agent_proxy), auto_demo=True)
            async with serve(relay.handle, "127.0.0.1", 0) as server:
                async with connect(f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}") as client:
                    await client.recv()
                    examples = (("unread scene", "onsite_vision_hold"),
                                ("task complete", "onsite_complete_hold"),
                                ("task complete", "onsite_complete_hold"))
                    for goal, source in examples:
                        await client.send(pack(observation(goal)))
                        held = unpack(await client.recv())
                        self.assertEqual(held["output_source"], source)
                        np.testing.assert_allclose(held["actions"]["left_ee"]["position"],
                                                   np.tile([0.30, 0.27, 0.18], (32, 1)))
        self.assertEqual(received, [])

    def test_synchronous_guard_holds_tail_in_api_units(self):
        agent = oh.OnsiteAgent(agent_proxy, grasp_feedback=True)
        agent.feedback.instruction_for("put the red cube on the pink plate", agent.to_agent_request(observation(g=0.9)))
        original = unpack(reply())
        original["actions"]["left_ee"]["gripper"] = np.full(32, 0.9)
        original["actions"]["right_ee"]["gripper"] = np.r_[np.full(5, 0.9), np.full(27, 0.05)]
        original["model_metadata"] = {"valid_rows": 31}
        adjusted = unpack(agent.guard_reply(pack(original)))
        self.assertEqual(adjusted["model_metadata"], original["model_metadata"])
        for arm in ("left_ee", "right_ee"):
            rows = np.asarray(adjusted["actions"][arm]["position"])
            np.testing.assert_array_equal(rows[:8], original["actions"][arm]["position"][:8])
            np.testing.assert_allclose(rows[8:], np.repeat(rows[7:8], 24, axis=0))
        self.assertAlmostEqual(adjusted["actions"]["right_ee"]["gripper"][-1], 0.05)
        agent.pool.shutdown()

    async def test_updated_d5_starts_with_card_selected_single_fold(self):
        from unittest.mock import patch

        class PinkFirst(FakeLLM):
            def ask_json(self, system, content, **kw):
                if "printed colour-order card" in system:
                    return {"bars": ["pink", "white"]}
                return super().ask_json(system, content, **kw)

        rep = reply()

        def backend(received):
            async def run(ws):
                await ws.send(pack({"model": "mock"}))
                async for frame in ws:
                    received.append(unpack(frame))
                    await ws.send(rep)
            return run

        goal = "按色卡从上到下操作。每条毛巾对折一次，放入收纳盒再碰下一条。"
        with patch.object(agent_proxy, "DeepSeek", return_value=PinkFirst()):
            received, got, closed = await self._relay(backend, 1, goal=goal)
        self.assertEqual([r["instruction"] for r in received], ["fold the pink towel in half once on the table"])
        self.assertEqual(got[0][0], rep)
        self.assertIsNone(closed)

    async def test_complete_closes_session_for_webui(self):
        def backend(received):
            async def run(ws):
                await ws.send(pack({"model": "mock"}))
                async for frame in ws:
                    received.append(unpack(frame))
                    await ws.send(reply(moving=False))
            return run
        received, got, closed = await self._relay(backend, 40, fast_wait=3.0)
        self.assertEqual(closed, 1000)          # agent judged the task complete -> operator ends it in WebUI
        self.assertNotIn(agent_proxy.HOME, [x["instruction"] for x in received])   # never asks WALLX to "home"

    async def test_timeout_closes_instead_of_replaying(self):
        release = asyncio.Event()

        def backend(received):
            async def run(ws):
                await ws.send(pack({"model": "mock"}))
                await ws.recv()
                await release.wait()
            return run
        received_box, got, closed = [], [], None
        async with serve(backend(received_box), "127.0.0.1", 0) as upstream:
            uri = f"ws://127.0.0.1:{upstream.sockets[0].getsockname()[1]}"
            relay = oh.OnsiteHarness(uri, {}, agent_factory=None, timeout=0.2)
            async with serve(relay.handle, "127.0.0.1", 0) as server:
                async with connect(f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}") as client:
                    await client.recv()
                    await client.send(pack(observation()))
                    with self.assertRaises(ConnectionClosed) as caught:
                        await asyncio.wait_for(client.recv(), 2)
                    self.assertEqual(caught.exception.rcvd.code, 1011)
            release.set()


class EmbodimentTests(unittest.TestCase):
    def test_teletwin_g_requests_pass_the_relay_checks(self):
        frame = observation()
        frame["embodiment"] = "teletwin_desktop/gripper-g"
        oh.validate_request(frame)                                   # the organisers' check alone rejects it
        with self.assertRaises(ValueError):
            oh.official.validate_request(frame)
        rows = oh.checked_actions({"embodiment": frame["embodiment"], "actions": unpack(reply())["actions"]},
                                  frame["embodiment"], 32)
        self.assertEqual(rows["left_ee"].shape, (32, 7))
        a = oh.OnsiteAgent(agent_proxy)
        a.reset("goal")
        self.addCleanup(a.pool.shutdown, wait=False)
        self.assertEqual(a.to_agent_request(frame)["state"]["follow1_pos"].shape, (7,))
        self.assertEqual(a.api_grip_max, 1.526)


class ConversionTests(unittest.TestCase):
    def test_state_is_offset_from_session_start_and_gripper_normalised(self):
        a = oh.OnsiteAgent(agent_proxy)
        a.reset("goal")
        r0 = a.to_agent_request(observation(lx=0.30, g=0.0))
        r1 = a.to_agent_request(observation(lx=0.35, g=0.763))
        np.testing.assert_allclose(r0["state"]["follow1_pos"][:3], [0, 0, 0], atol=1e-6)
        np.testing.assert_allclose(r1["state"]["follow1_pos"][0], 0.05, atol=1e-6)
        self.assertAlmostEqual(float(r1["state"]["follow1_pos"][6]), 0.5, places=3)
        self.assertEqual(r1["views"]["camera_front"], "aW1hZ2U=")             # data-URL prefix stripped
        self.assertEqual(agent_proxy.proprio(r1["state"])["left"]["opening"], 0.5)

    def test_optional_joint_angles_are_forwarded_to_feedback(self):
        agent = oh.OnsiteAgent(agent_proxy)
        frame = observation()
        frame["observation"]["extra_state"] = {
            "follow1_joints": [0.2, -0.5, 0.1, 1.4, 0.0, 0.2],
            "follow2_joints": ["invalid"],
        }
        state = agent.to_agent_request(frame)["state"]
        np.testing.assert_allclose(state["left_arm_joints"], frame["observation"]["extra_state"]["follow1_joints"])
        self.assertNotIn("right_arm_joints", state)
        self.assertIn("follow2_pos", state)


class BlindDemoTests(unittest.TestCase):
    """AGENT_BLIND_DEMO: wait for the scene plan, then keep the agent in the background as in the normal relay."""

    def run_blind(self, decide):
        from unittest.mock import patch

        class Stub:
            def __init__(self):
                self.items, self.done, self.n = [{"c": "black"}], False, 0

            def instruction_for(self, req, idle):
                self.n += 1
                return decide(self.n)

        with patch.dict(os.environ, {"AGENT_BLIND_DEMO": "1"}), patch.object(agent_proxy, "make_agent", lambda g: Stub()):
            a = oh.OnsiteAgent(agent_proxy)
            a.reset("Put the tape roll into the brown box.")
        self.addCleanup(a.pool.shutdown, wait=True, cancel_futures=True)
        return a

    def test_slow_or_failing_checks_after_the_plan_do_not_block_or_abort(self):
        def decide(n):
            if n == 2:
                raise RuntimeError("transient DeepSeek error")
            if n >= 3:
                time.sleep(1.0)
            return "put the black tape roll into the brown box"

        a = self.run_blind(decide)
        self.assertEqual(a.step(observation(), a.goal), "put the black tape roll into the brown box")
        self.assertFalse(a.awaiting_scene_plan)
        self.assertEqual(a.step(observation(), a.goal), "put the black tape roll into the brown box")
        t0 = time.monotonic()
        self.assertEqual(a.step(observation(), a.goal), "put the black tape roll into the brown box")
        self.assertLess(time.monotonic() - t0, 0.5)

    def scene_stub(self, plan_on_look):
        from unittest.mock import patch

        class Stub:
            def __init__(self):
                self.items, self.done, self.warmup, self.looks = [], False, 1, 0

            def instruction_for(self, req, idle):
                if self.warmup:
                    self.warmup = 0
                    self.looks += 1
                    if self.looks == plan_on_look:
                        self.items = [{"c": "black"}]
                        return "put the black tape roll into the brown box"
                return req["instruction"]

        with patch.dict(os.environ, {"AGENT_BLIND_DEMO": "1"}), patch.object(agent_proxy, "make_agent", lambda g: Stub()):
            a = oh.OnsiteAgent(agent_proxy)
            a.reset("Put the tape roll into the brown box.")
        self.addCleanup(a.pool.shutdown, wait=True, cancel_futures=True)
        return a

    def test_an_unread_scene_is_looked_at_again_with_the_arms_held(self):
        a = self.scene_stub(plan_on_look=3)
        for look in (1, 2):
            self.assertEqual(a.step(observation(), a.goal), a.goal)
            self.assertEqual((a.scene_failures, a.holding), (look, "scene_plan"))
            held = unpack(a.guard_reply(reply(moving=True)))["actions"]["left_ee"]["position"]
            np.testing.assert_allclose(held, np.tile([0.30, 0.27, 0.18], (32, 1)))
        self.assertEqual(a.step(observation(), a.goal), "put the black tape roll into the brown box")
        self.assertFalse(a.awaiting_scene_plan)
        self.assertIsNone(a.holding)

    def test_the_run_ends_after_the_last_unread_look(self):
        a = self.scene_stub(plan_on_look=99)
        a.step(observation(), a.goal)
        a.step(observation(), a.goal)
        with self.assertRaisesRegex(ValueError, "after 3 looks"):
            a.step(observation(), a.goal)

    def test_a_scene_plan_error_still_ends_the_run(self):
        from agent_struct import ScenePlanError

        def decide(n):
            if n == 2:
                raise ScenePlanError("no box for the uncovered items")
            return "lift the towel off and leave it on one side of the table"

        a = self.run_blind(decide)
        a.step(observation(), a.goal)
        with self.assertRaises(ScenePlanError):
            a.step(observation(), a.goal)


class HoldTests(unittest.TestCase):
    """AGENT_FAST_RECHECK: both arms stay at the measured pose while a first verdict is re-checked."""

    class Stub:
        fast_recheck, done, demo = True, False, "d1"

        def __init__(self):
            self.hold_reason, self.external, self.items, self.exclude = None, [], [], []

        def w(self, c):
            return {"purple": "light purple", "yellow": "earth-yellow"}.get(c, c)

    def agent(self):
        a = oh.OnsiteAgent(agent_proxy)
        a.reset("goal")
        a.agent = self.Stub()
        a.to_agent_request(observation(lx=0.31, g=0.4))
        self.addCleanup(a.pool.shutdown, wait=False)
        return a

    def test_hold_replaces_every_row_with_the_measured_pose(self):
        a = self.agent()
        a.agent.hold_reason = "placement"
        a._update_hold()
        self.assertEqual(a.holding, "placement")
        held = unpack(a.guard_reply(reply(moving=True)))["actions"]
        np.testing.assert_allclose(held["left_ee"]["position"], np.tile([0.31, 0.27, 0.18], (32, 1)))
        np.testing.assert_allclose(held["right_ee"]["rotation_rpy"], np.zeros((32, 3)))
        np.testing.assert_allclose(held["left_ee"]["gripper"], np.full(32, 0.4))
        a.agent.hold_reason = None
        a._update_hold()
        self.assertIsNone(a.holding)
        moving = unpack(a.guard_reply(reply(moving=True)))["actions"]
        self.assertGreater(np.ptp(moving["left_ee"]["position"][:, 0]), 0.04)      # released: WALL-X rows again

    def test_held_gripper_stays_inside_the_api_range(self):
        a = self.agent()
        a.to_agent_request(observation(g=-0.0101))            # a closed G jaw reads slightly below zero (real run)
        a.agent.hold_reason = "wrong_roll"
        a._update_hold()
        held = oh.checked_actions(unpack(a.guard_reply(reply())), "quanta_x1_pro/gripper-g", 32)
        np.testing.assert_allclose(held["left_ee"][:, 6], 0.0)
        a.to_agent_request(observation(g=1.89))               # hardware stop above the API range
        held = oh.checked_actions(unpack(a.guard_reply(reply())), "quanta_x1_pro/gripper-g", 32)
        np.testing.assert_allclose(held["right_ee"][:, 6], oh.API_GRIP_MAX["quanta_x1_pro/gripper-g"])

    def test_each_hold_reason_gets_its_own_limit(self):
        a = self.agent()
        a.agent.hold_reason = "placement"
        for _ in range(oh.HOLD_MAX_REQUESTS):
            a._update_hold()
            self.assertEqual(a.holding, "placement")
        a._update_hold()
        self.assertIsNone(a.holding)                      # a stalled re-check releases the arms
        a._update_hold()
        self.assertIsNone(a.holding)                      # and stays released for that reason
        a.agent.hold_reason = "extra"                     # a new reason (real run: placement -> arm choice) holds anew
        a._update_hold()
        self.assertEqual((a.holding, a.hold_requests), ("extra", 1))
        a.agent.hold_reason = "wrong_roll"                # a roll in the hand waits much longer
        for _ in range(oh.HOLD_MAX_REQUESTS + 5):
            a._update_hold()
        self.assertEqual(a.holding, "wrong_roll")
        self.assertGreater(oh.HOLD_MAX_HELD, oh.HOLD_MAX_REQUESTS)

    def test_pick_first_leaves_the_box_out_of_the_pickup_command(self):
        from unittest.mock import patch

        command = "put the light purple tape roll flat inside the brown box, below the rim, and release it"
        for flag, expected in (("1", "pick up the light purple tape roll"), ("", command)):
            with patch.dict(os.environ, {"AGENT_PICK_FIRST": flag}):
                a = oh.OnsiteAgent(agent_proxy, grasp_feedback=True, guard_actions=True)
            self.addCleanup(a.pool.shutdown, wait=False)
            req = a.to_agent_request(observation(g=0.6))
            self.assertEqual(a.feedback.instruction_for(command, req), expected, flag)

    def test_head_depth_arm_choice_holds_then_names_the_gripper(self):
        class Arms:
            pending, arm, targets = True, None, []

            def update(self, target, image):
                self.targets.append(target)

        a = self.agent()
        a.goal = "Put the tape rolls into the brown box in the card order."
        a.current = "put the red tape roll flat inside the brown box"
        a.arms = Arms()
        req = a.to_agent_request(observation())
        self.assertEqual(a._instruction(req), "put the red tape roll flat inside the brown box")
        self.assertEqual((a.holding, a.arms.targets), ("arm_select", ["red tape roll"]))
        a.arms.pending, a.arms.arm = False, "left"
        self.assertEqual(a._instruction(req), "Use the left gripper to put the red tape roll flat inside the brown box")
        self.assertIsNone(a.holding)
        a.current = "put the red tape roll back on the table"        # a correction names no pickup target
        self.assertEqual(a._instruction(req), "put the red tape roll back on the table")
        self.assertIsNone(a.arms.targets[-1])

    def pickup(self, verdict="red"):
        from types import SimpleNamespace
        from unittest.mock import patch

        a = self.agent()
        a.agent.items = [{"c": "purple"}, {"c": "yellow"}, {"c": "red"}]
        resets = []
        a.feedback = SimpleNamespace(carry=True, target="light purple tape roll", contact=SimpleNamespace(arm="left"),
                                     reset=lambda target=None: resets.append(target))
        a.to_agent_request(observation(lx=0.31, g=0.09))                     # left jaw stopped on a roll
        req = {"views": {"camera_left": "aW1hZ2U=", "camera_front": "aW1hZ2U="}}
        release = __import__("threading").Event()
        seen = {}

        def fake_held(llm, views, arm, words, model=None):
            seen.update(arm=arm, words=words)
            release.wait(2)
            return verdict

        with patch.object(oh, "held_roll", fake_held):
            a._pickup_confirmed(req)
            a._update_hold()
            self.assertEqual(a.holding, "grasp")          # still while the pickup check runs
            release.set()
            a.identity[0].result(timeout=2)
            a._update_hold()
        self.assertEqual(seen, {"arm": "left", "words": ["light purple", "earth-yellow", "red"]})
        return a, resets

    def test_a_wrong_roll_is_dropped_in_place(self):
        a, resets = self.pickup("red")
        self.assertEqual((a.holding, a.drop["colour"]), ("drop", "red"))
        rows = unpack(a.guard_reply(reply(moving=True)))["actions"]
        np.testing.assert_allclose(rows["left_ee"]["gripper"], np.full(32, oh.DROP_OPEN))      # that jaw opens
        np.testing.assert_allclose(rows["left_ee"]["position"], np.tile([0.31, 0.27, 0.18], (32, 1)))
        np.testing.assert_allclose(rows["right_ee"]["gripper"], np.full(32, 0.09))            # the other arm holds
        a.to_agent_request(observation(lx=0.31, g=0.45))                     # next observation: jaw open
        a._update_hold()
        self.assertIsNone(a.drop)
        self.assertEqual(a.agent.external, [("dropped", "red")])             # no put-back command for WALL-X
        self.assertEqual(resets, ["light purple tape roll"])                  # pick the named roll again
        self.assertIsNone(a.holding)
        frames = list((oh.Path(agent_proxy.STATE_DIR) / "frames").glob("grasp_*_left.jpg"))
        self.assertTrue(frames and frames[-1].read_bytes() == b"image")

    def test_a_jaw_that_stays_closed_falls_back_to_the_put_back_command(self):
        a, _ = self.pickup("red")                          # the verdict request already counts as the first
        for _ in range(oh.DROP_MAX_REQUESTS - 1):
            a.to_agent_request(observation(lx=0.31, g=0.09))
            a._update_hold()
            self.assertEqual(a.holding, "drop")
        a.to_agent_request(observation(lx=0.31, g=0.09))
        a._update_hold()
        self.assertIsNone(a.drop)
        self.assertEqual(a.agent.external, [("wrong_roll", "red")])
        self.assertEqual(a.holding, "wrong_roll")          # until the agent turns it into its correction

    def test_the_right_roll_or_no_verdict_changes_nothing(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        a = self.agent()
        a.agent.items = [{"c": "purple"}, {"c": "red"}]
        a.feedback = SimpleNamespace(carry=True, target="light purple tape roll", contact=SimpleNamespace(arm="left"))
        a.drop = None
        for verdict in ("light purple", "unsure", "none", RuntimeError("timeout")):
            def fake_held(llm, views, arm, words, model=None, verdict=verdict):
                if isinstance(verdict, Exception):
                    raise verdict
                return verdict

            with patch.object(oh, "held_roll", fake_held):
                a._pickup_confirmed({"views": {}})
                a.identity[0].result(timeout=2) if not isinstance(verdict, Exception) else a.identity[0].exception(2)
                a._update_hold()
            self.assertEqual(a.agent.external, [], verdict)
            self.assertIsNone(a.holding)

if __name__ == "__main__":
    unittest.main()

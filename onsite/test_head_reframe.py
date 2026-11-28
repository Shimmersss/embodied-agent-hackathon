"""Regression tests for the startup framing path and synchronous action replies."""
import base64
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve

import onsite_harness as onsite
from head_reframe import HeadReframe, ScenePlanExhausted
from run_demo import DEMO_GOALS, EMBODIMENT, client_command


META = {"action_horizon": 32, "valid_rows": 31, "row_dt_s": 0.0337}


def observation(pitch, frame, demo="demo1"):
    arm = {"position": [0.001, 0.002, 0.003], "rotation_rpy": [0.01, 0.02, 0.03], "gripper": 0.07}
    image = "data:image/jpeg;base64," + base64.b64encode(frame.encode()).decode()
    return {
        "embodiment": EMBODIMENT, "normalization": "provided", "instruction": DEMO_GOALS[demo],
        "control_context": {"left": [None] * 7, "right": [None] * 7},
        "return_body": {"car_pose": False, "head_pose": True, "lift": False},
        "observation": {
            "state": {"left_ee": arm, "right_ee": arm, "head_pose": [0.01, pitch], "lift": 0.6},
            "images": {name: image for name in ("front", "left_wrist", "right_wrist")},
        },
    }


class FramingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.safety = self.enterContext(patch("head_reframe.telemetry",
                                              return_value={"healthy": True, "speed": 0.0}))

    async def test_relay_waits_for_verified_view_before_forwarding_first_pick(self):
        namespace = SimpleNamespace(demo="demo1", embodiment=EMBODIMENT, container="test", seconds=60, port=8002)
        command = client_command(namespace, DEMO_GOALS["demo1"])
        self.assertIn('"head_pose": true', command[command.index("--return-body") + 1])
        received = []
        looks = []

        def planner(_request, _idle):
            looks.append(_request["views"]["camera_front"])
            if len(looks) <= 3:
                return DEMO_GOALS["demo1"]
            model.items = [{"c": "red"}]
            return "put the red tape roll flat inside the brown box"

        model = SimpleNamespace(items=[], instruction_for=planner, done=False, warmup=1)
        proxy = SimpleNamespace(VARIANT="struct", HOME="home", make_agent=lambda _goal: model,
                                log=lambda **_event: None, motion=lambda _a, _b: None)
        codec = onsite.official
        async def upstream(ws):
            await ws.send(codec.pack(META))
            async for frame in ws:
                request = codec.unpack(frame)
                received.append(request)
                actions = HeadReframe("test", META, onsite.b64, lambda **_: None).hold(observation(0.445, "reply"))
                actions["actions"]["head_pose"] = np.full((32, 2), 0.9)
                await ws.send(codec.pack(actions))

        with patch.dict("os.environ", {"AGENT_BLIND_DEMO": "1"}):
            async with serve(upstream, "127.0.0.1", 0) as source:
                relay = onsite.OnsiteHarness(f"ws://127.0.0.1:{source.sockets[0].getsockname()[1]}",
                    agent_factory=lambda: onsite.OnsiteAgent(proxy, head_reframe=True),
                    head_container="test", guard_actions=True)
                async with serve(relay.handle, "127.0.0.1", 0) as server:
                    async with connect(f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}") as client:
                        await client.recv()
                        async def exchange(pitch, frame):
                            await client.send(codec.pack(observation(pitch, frame)))
                            return codec.unpack(await client.recv())["actions"]
                        for frame in ("initial-1", "initial-2"):
                            hold = await exchange(0.4, frame)
                            self.assertEqual(set(hold), {"left_ee", "right_ee"})
                        move = await exchange(0.4, "initial-3")
                        self.assertEqual(set(move), {"left_ee", "right_ee", "head_pose"})
                        self.assertAlmostEqual(move["head_pose"][-1][1], 0.445)
                        np.testing.assert_allclose(move["left_ee"]["position"],
                                                   np.tile([0.001, 0.002, 0.003], (32, 1)))
                        self.assertFalse(received)
                        for pitch, frame in ((0.41, "in-motion"), (0.445, "fresh"), (0.445, "fresh")):
                            self.assertNotIn("head_pose", await exchange(pitch, frame))
                            self.assertFalse(received)
                        result = await exchange(0.445, "fresh-again")
                        self.assertNotIn("head_pose", result)
                        self.assertEqual(len(received), 1)
                        self.assertFalse(received[0]["return_body"]["head_pose"])
                        self.assertIn("red tape roll", received[0]["instruction"])

    def test_sweep_rechecks_both_sides_in_small_steps_then_exhausts(self):
        sweep = HeadReframe("test", META, onsite.b64, lambda **_: None)
        pose = 0.4
        read_at = []
        for step in range(6):
            if sweep.pending is None:
                move = sweep.recover(observation(pose, f"start{step}"))
            new_pose = float(move["actions"]["head_pose"][-1][1])
            self.assertLessEqual(abs(new_pose - pose), 0.045000001)
            self.assertIsNotNone(sweep.advance(observation(new_pose, f"first{step}")))
            move = sweep.advance(observation(new_pose, f"second{step}"))
            if move is None:
                read_at.append(new_pose)
            pose = new_pose
        np.testing.assert_allclose(read_at, [0.445, 0.49, 0.355, 0.31])
        with self.assertRaises(ScenePlanExhausted):
            sweep.recover(observation(pose, "unread"))

    def test_no_adjustment_when_safety_is_unavailable(self):
        self.safety.return_value = {"healthy": False, "speed": None}
        sweep = HeadReframe("test", META, onsite.b64, lambda **_: None)
        with self.assertRaisesRegex(ValueError, "stationary base"):
            sweep.recover(observation(0.4, "unread", "demo3"))
        self.assertIsNone(sweep.pending)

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
    async def _relay(self, backend, n_requests, goal=None, fast_wait=0.3, run_dir=None):
        received, got, closed = [], [], None
        async with serve(backend(received), "127.0.0.1", 0) as upstream:
            uri = f"ws://127.0.0.1:{upstream.sockets[0].getsockname()[1]}"
            relay = oh.OnsiteHarness(uri, {"Authorization": "Bearer test"},
                                     agent_factory=lambda: oh.OnsiteAgent(agent_proxy, fast_wait=fast_wait), run_dir=run_dir)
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


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""On-site harness: robot client (public_v2, sync) -> our DeepSeek agent -> WALLX API.

Built on the organiser's demo (official/participant-guide-demo/participant-guide/harness.py, used unchanged):
the same relay, request validation, MessagePack helpers and byte-exact reply forwarding. What we add:

* the agent is our sim-tested agent (sim_x2real/agent/agent_proxy.py: DeepSeek plans, checks camera images,
  retries / re-plans); its LLM is DeepSeek;
* public_v2 observations are converted to the agent's input format: arm poses become offsets from the pose at the
  start of the session, the gripper is divided by its range (G 1.526 / H 4.6);
* DeepSeek never blocks the robot: the agent runs in a worker thread; while it thinks, requests go to WALLX with
  the current instruction (the task text itself until the first plan is ready);
* the agent generates no motion of its own (AGENT_NO_HOME=1): when it decides the task is complete, the harness
  closes the session and the operator ends it in WebUI (the only place to stop / home / score).

Run (on the laptop in the robot network):
  export WALLX_HEADERS_FILE=~/.wallx_headers.json   # {"Authorization": "Bearer <key>"}, chmod 600 (make_headers.sh)
  export DEEPSEEK_KEY_FILE=~/.deepseek_key          # first line = key, chmod 600
  python onsite_harness.py --host <laptop IP> --port 8001 [--variant task] [--passthrough]
then set model_address = ws://<laptop IP>:8001 in WebUI ("编辑模型配置").
"""
from __future__ import annotations

import argparse
import base64
import asyncio
import concurrent.futures
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "official" / "participant-guide-demo" / "participant-guide"))
sys.path.insert(0, str(ROOT / "sim_x2real" / "agent"))

import numpy as np  # noqa: E402
from websockets.asyncio.client import connect  # noqa: E402
from websockets.asyncio.server import serve  # noqa: E402
from websockets.exceptions import ConnectionClosed  # noqa: E402

import harness as official  # noqa: E402  (organiser's demo, unchanged)

GRIP_MAX = {"quanta_x1_pro": 1.526, "quanta_x1_pro/gripper-g": 1.526, "quanta_x1_pro/gripper-h": 4.6}
IDLE_POS, IDLE_GRIP = 0.002, 0.02          # m / normalised: a WALLX chunk that moves less than this is "idle"


def setup_env(variant: str, run_dir: Path):
    """Agent settings for the real robot (read by agent_proxy at import)."""
    os.environ.setdefault("AGENT_VARIANT", variant)
    os.environ.setdefault("AGENT_NO_HOME", "1")       # only WebUI may home / stop the robot
    os.environ.setdefault("AGENT_WARMUP_CHUNKS", "1")  # the head is already set up on site: plan at once
    os.environ.setdefault("AGENT_PUT_SENSOR", "0")     # round 2: interrupts WALLX's own re-grasp
    os.environ.setdefault("AGENT_DIR", str(run_dir))
    run_dir.mkdir(parents=True, exist_ok=True)


def b64(image) -> str:
    """public_v2 images are JPEG Base64 strings (optionally data-URL prefixed); the agent wants plain Base64."""
    if isinstance(image, (bytes, bytearray)):
        import base64
        return base64.b64encode(image).decode("ascii")
    s = str(image)
    return s.split(",", 1)[1] if s.startswith("data:") else s


class OnsiteAgent:
    """Adapter: public_v2 observation -> agent_proxy.Agent, without blocking the robot on DeepSeek."""

    def __init__(self, agent_module, fast_wait: float = 0.1):
        self.ap = agent_module
        self.fast_wait = fast_wait
        self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self.reason = ""
        self.reset(None)

    def reset(self, goal):
        self.agent = self.ap.make_agent() if goal is not None else None
        self.goal = goal
        self.home = None
        self.current = goal               # until the first plan: the task text itself (works well with WALLX)
        self.future = None
        self.idle = False
        self.complete = False
        self.calls = 0
        self.prev_state = None            # measured arm state of the previous request
        self.still_run = 0                # consecutive requests in which both arms (and grippers) did not move
        self.skipped = 0                  # requests that ran while the agent was thinking
        self.sent_before = None

    # -- format conversion ------------------------------------------------------------------------------------
    def to_agent_request(self, observation: dict) -> dict:
        obs = observation["observation"]
        gmax = GRIP_MAX.get(observation.get("embodiment"), 1.526)
        state = {}
        for arm, key in (("left_ee", "follow1_pos"), ("right_ee", "follow2_pos")):
            st = obs["state"][arm]
            p = np.asarray(st["position"], float)
            r = np.asarray(st["rotation_rpy"], float)
            if self.home is None or arm not in self.home:
                self.home = self.home or {}
                self.home[arm] = (p.copy(), r.copy())
            hp, hr = self.home[arm]
            g = float(np.asarray(st["gripper"], float)) / gmax
            state[key] = np.r_[p - hp, (r - hr + np.pi) % (2 * np.pi) - np.pi, g].astype(np.float32)
        imgs = obs["images"]
        return {"instruction": self.goal,
                "views": {"camera_front": b64(imgs["front"]), "camera_left": b64(imgs["left_wrist"]),
                          "camera_right": b64(imgs["right_wrist"])},
                "state": state}

    # -- decision -----------------------------------------------------------------------------------------------
    def _run(self, req: dict, idle: bool) -> str:
        return self.agent.instruction_for(req, idle)

    def step(self, observation: dict, goal: str) -> str | None:
        """Instruction for this request, or None when the agent has declared the task complete."""
        if goal != self.goal:
            self.reset(goal)
        if self.complete:
            return None
        req = self.to_agent_request(observation)
        self._measure(req["state"])
        if self.future is None:
            self.calls += 1
            self.sent_before = getattr(self.agent, "sent", None)
            self.future = self.pool.submit(self._run, req, self.idle)
        else:
            self.skipped += 1
        try:
            out = self.future.result(timeout=self.fast_wait)
        except concurrent.futures.TimeoutError:
            return self.current            # DeepSeek still thinking: keep WALLX busy with the current instruction
        except Exception as exc:          # LLM / agent failure: keep the last instruction, log, carry on
            self.future = None
            self.ap.log(event="onsite_agent_error", error=repr(exc))
            return self.current
        self.future = None
        if self.skipped:                  # as in the sim (agent_proxy.Background): thinking time counts for the step
            if getattr(self.agent, "sent", None) == self.sent_before and hasattr(self.agent, "chunks"):
                self.agent.chunks += self.skipped
                self.agent.since_check += self.skipped
            self.skipped = 0
        if self.agent.done:
            self.complete = True
            self.ap.log(event="onsite_complete", calls=self.calls)
            return None
        if out and out != self.ap.HOME:
            self.current = out
        return self.current

    def _measure(self, state: dict):
        """Arms stopped = measured end-effector poses and grippers (from the joint encoders) unchanged, within noise,
        for IDLE_CHUNKS requests in a row (agent_proxy.STILL_POS / STILL_GRIP)."""
        m = self.ap.motion(self.prev_state, state) if self.prev_state is not None else None
        self.prev_state = {k: np.asarray(v, float).copy() for k, v in state.items()}
        if m is None or self.ap.IDLE_SOURCE == "command":
            return
        self.still_run = self.still_run + 1 if (m[0] < self.ap.STILL_POS and m[1] < self.ap.STILL_GRIP) else 0
        self.idle = self.still_run >= self.ap.IDLE_CHUNKS
        if self.agent is not None:
            self.agent.idle_run = self.still_run
        self.calls_m = getattr(self, "calls_m", 0) + 1
        if self.calls_m % 50 == 0:        # measured motion, to calibrate the thresholds on the real robot
            self.ap.log(event="motion_sample", pos_mm=round(m[0] * 1000, 2), grip=round(m[1], 3), still_run=self.still_run)

    def observe_reply(self, reply_frame: bytes):
        """Idle = WALLX's 32 rows barely move (both arms, position and gripper)."""
        try:
            r = official.unpack(reply_frame)
            acts = r.get("actions") or {}
            moving = False
            for arm in ("left_ee", "right_ee"):
                a = acts.get(arm) or {}
                p = np.asarray(a.get("position"), float).reshape(-1, 3)
                g = np.asarray(a.get("gripper"), float).reshape(-1)
                if np.ptp(p, axis=0).max() > IDLE_POS or np.ptp(g) > IDLE_GRIP * 1.526:
                    moving = True
            if self.ap.IDLE_SOURCE == "command":      # old signal: WALLX's commanded rows barely move
                self.idle = bool(acts) and not moving
        except Exception:
            pass


CALIB_N = int(os.environ.get("ONSITE_CALIB_N", "6"))


def calib_dump(run_dir: Path, session: str, index: int, observation: dict, response_frame: bytes | None = None):
    """First requests of every session: the real robot's state (arm poses, head, lift, ...) and the three camera
    images, plus WALLX's first action rows. 2026-11-25: the sim's head pitch, home arm pose and table geometry were
    our guesses; with these files the sim is calibrated to the real robot. Never contains keys (state + images only)."""
    if index >= CALIB_N:
        return
    try:
        d = run_dir / "calib" / session
        d.mkdir(parents=True, exist_ok=True)
        obs = observation.get("observation") or {}
        for name, img in (obs.get("images") or {}).items():
            raw = img.split(",", 1)[-1] if isinstance(img, str) else img
            data = base64.b64decode(raw) if isinstance(raw, str) else bytes(raw)
            (d / f"{index:02d}_{name}.jpg").write_bytes(data)
        meta = {k: v for k, v in observation.items() if k not in ("observation",)}
        meta["state"] = obs.get("state")
        meta["extra_state"] = obs.get("extra_state")
        meta["other_observation_keys"] = sorted(k for k in obs if k not in ("images", "state"))
        if response_frame is not None:
            resp = official.unpack(response_frame)
            acts = (resp or {}).get("actions") or {}
            meta["response_first_rows"] = {arm: {k: (np.asarray(v).tolist()[:2] if v is not None else None)
                                                 for k, v in (blk or {}).items()} if isinstance(blk, dict)
                                           else np.asarray(blk).tolist()[:2] for arm, blk in acts.items()}
            meta["response_keys"] = sorted(resp.keys()) if isinstance(resp, dict) else None
        (d / f"{index:02d}_state.json").write_text(json.dumps(meta, default=lambda o: np.asarray(o).tolist(), indent=1))
    except Exception as exc:                      # never break the relay
        print(json.dumps({"event": "calib_dump_error", "error": repr(exc)[:200]}), flush=True)


class OnsiteHarness(official.Harness):
    """The organiser's relay loop with our agent; replies are still forwarded byte-exact."""

    def __init__(self, upstream_url, headers=None, agent_factory=None, timeout=60, run_dir: Path | None = None):
        super().__init__(upstream_url, headers, agent=None, agent_every=1, timeout=timeout)
        self.agent_factory = agent_factory
        self.run_dir = run_dir

    async def handle(self, downstream):
        agent = self.agent_factory() if self.agent_factory else None    # fresh state per WebUI session
        index = 0
        session = time.strftime("%H%M%S")
        try:
            async with connect(self.upstream_url, additional_headers=self.headers, proxy=None, ping_interval=None,
                               compression=None, open_timeout=10, close_timeout=2,
                               max_size=official.MAX_FRAME_BYTES) as upstream:
                metadata = await asyncio.wait_for(upstream.recv(), self.timeout)
                if not isinstance(official.unpack(metadata), dict):
                    raise ValueError("Expected WALLX metadata object")
                await downstream.send(metadata)
                async for frame in downstream:
                    started = time.monotonic()
                    observation = official.unpack(frame)
                    official.validate_request(observation)
                    raw_obs = observation if index < CALIB_N else None
                    goal = official.instruction_text(observation.get("instruction"))
                    instruction = goal
                    if agent is not None:
                        instruction = await asyncio.to_thread(agent.step, observation, goal)
                        if instruction is None:
                            print(json.dumps({"event": "complete", "index": index}), flush=True)
                            print("Agent judged the task complete. End the session in WebUI.", flush=True)
                            await downstream.close(code=1000, reason="Task complete; end the session in WebUI")
                            return
                        observation["instruction"] = instruction
                        frame = official.pack(observation)
                    await asyncio.wait_for(upstream.send(frame), self.timeout)
                    response = await asyncio.wait_for(upstream.recv(), self.timeout)
                    await asyncio.wait_for(downstream.send(response), self.timeout)
                    if raw_obs is not None and self.run_dir is not None:
                        calib_dump(self.run_dir, session, index, raw_obs, response)
                    if agent is not None:
                        agent.observe_reply(response)
                    print(json.dumps({"event": "chunk", "index": index, "instruction": instruction,
                                      "elapsed_ms": round((time.monotonic() - started) * 1000, 1)}), flush=True)
                    index += 1
        except ConnectionClosed:
            print("Connection closed; end/confirm the session in WebUI.", flush=True)
        except Exception as error:
            print(f"Harness failed: {type(error).__name__}. Stop the session in WebUI.", flush=True)
            await downstream.close(code=1011, reason="Harness failure; stop in WebUI")


async def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--passthrough", action="store_true", help="relay only (direct WALLX baseline)")
    parser.add_argument("--variant", default="task", choices=["struct", "super", "vla", "task", "hybrid", "local", "base", "direct"])
    parser.add_argument("--fast-wait", type=float, default=0.1, help="s to wait for the agent before relaying (decisions without an LLM call take ms; the robot must not idle while DeepSeek thinks)")
    parser.add_argument("--run-dir", default=str(HERE / "runs" / time.strftime("%Y%m%d_%H%M%S")))
    args = parser.parse_args()
    headers_file = os.environ.get("WALLX_HEADERS_FILE")
    headers = json.loads(Path(headers_file).read_text()) if headers_file else {}
    if not isinstance(headers, dict):
        parser.error("WALLX_HEADERS_FILE must contain a JSON object")
    factory = None
    if not args.passthrough:
        setup_env(args.variant, Path(args.run_dir))
        import agent_proxy
        factory = lambda: OnsiteAgent(agent_proxy, fast_wait=args.fast_wait)  # noqa: E731
    relay = OnsiteHarness(official.WALLX_URL, headers, agent_factory=factory, run_dir=Path(args.run_dir))
    async with serve(relay.handle, args.host, args.port, ping_interval=None, compression=None,
                     max_size=official.MAX_FRAME_BYTES):
        print(f"Onsite harness listening at ws://{args.host}:{args.port} "
              f"({'passthrough' if args.passthrough else 'agent ' + args.variant}; logs {args.run_dir})", flush=True)
        await asyncio.Future()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("Harness exited. Confirm the robot session is stopped in WebUI.")

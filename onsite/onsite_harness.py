#!/usr/bin/env python3
"""On-site harness: robot client (public_v2, sync) -> our DeepSeek agent -> WALLX API.

Built on the organiser's demo (official/participant-guide-demo/participant-guide/harness.py, used unchanged):
the same relay, request validation, MessagePack helpers and byte-exact reply forwarding. What we add:

* the agent is our sim-tested agent (sim_x2real/agent/agent_proxy.py: DeepSeek plans, checks camera images,
  retries / re-plans); its LLM is DeepSeek;
* public_v2 observations are converted to the agent's input format: arm poses become offsets from the pose at the
  start of the session, the gripper is divided by the API range (G 1.526 / H 4.6);
* optional --guard-actions holds the remaining rows of a synchronous action block after a detected closing motion,
  so that the next observation can confirm grasping before the model proceeds;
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
from contextvars import copy_context
from pathlib import Path
from uuid import uuid4

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "official" / "participant-guide-demo" / "participant-guide"))
sys.path.insert(0, str(ROOT / "sim_x2real" / "agent"))

import numpy as np  # noqa: E402
from websockets.asyncio.client import connect  # noqa: E402
from websockets.asyncio.server import serve  # noqa: E402
from websockets.exceptions import ConnectionClosed  # noqa: E402

import harness as official  # noqa: E402  (organiser's demo, unchanged)
from deepseek import CASE_RUN_DIR  # noqa: E402
from grasp_feedback import GraspFeedback, supported_task, target_of  # noqa: E402
from verbatim import detect_demo, task_for as verbatim_task  # noqa: E402

# run_demo.py sets this for a Demo whose official instruction is typed verbatim (A-board update, 2026-11-28):
# the relay turns that instruction into the English task the structured policy is tuned on, once for all users.
VERBATIM_DEMO = os.environ.get("AGENT_VERBATIM_DEMO")
from head_reframe import (SCENE_LOOKS, HeadReframe, ScenePlanExhausted, plan_with_reframe,  # noqa: E402
                          without_body_actions)

# teletwin_desktop/gripper-g: the organisers recommend this embodiment name for the same G gripper (2026-11-27);
# the range is taken as the G gripper's until replies show otherwise (the action audit rejects anything above it).
API_GRIP_MAX = {"quanta_x1_pro": 1.526, "quanta_x1_pro/gripper-g": 1.526, "quanta_x1_pro/gripper-h": 4.6,
                "teletwin_desktop/gripper-g": 1.526}
G_HARDWARE_OPEN_RAD = 1.89
IDLE_POS, IDLE_GRIP = 0.002, 0.02          # m / normalised: a WALLX chunk that moves less than this is "idle"
ACTION_FIELDS = ("position", "rotation_rpy", "gripper")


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


# AGENT_FAST_RECHECK: at most this many consecutive requests keep both arms still while a first verdict is re-checked
# (a stalled DeepSeek must not freeze the run; 2026-11-27 checks took up to 120 s).
HOLD_MAX_REQUESTS = int(os.environ.get("ONSITE_HOLD_MAX_REQUESTS", "16"))
# With a roll in the gripper, releasing the hold early lets WALL-X carry a possibly wrong roll on (real Demo1,
# 2026-11-27: the red roll was carried for ~30 s after the 16-request limit). These reasons wait longer.
HOLD_MAX_HELD = int(os.environ.get("ONSITE_HOLD_MAX_HELD", "45"))
HELD_REASONS = ("grasp", "wrong_roll")
# A roll the pickup check names wrongly is dropped where it was lifted: both arms hold, that jaw opens. Real Demo1
# run 4: "put the red / earth-yellow tape roll back on the table" made WALL-X put the roll into the box (2 of 2) and
# "take it out of the box" then failed (43 and 52 requests). Raw API jaw values (G gripper, range 0-1.526).
DROP_OPEN = 0.60           # WALL-X opens to 0.43-0.58 before a pickup
DROP_DONE = 0.25           # measured opening that counts as released (a held roll stops the jaw at 0.08-0.10)
DROP_MAX_REQUESTS = 4      # still closed after this many: fall back to the agent's put-back correction

def head_pitch() -> float | None:
    """Head pitch from the sensor bridge (ONSITE_SENSOR_PORT), for the operator when the scene cannot be read."""
    port = os.environ.get("ONSITE_SENSOR_PORT")
    if not port:
        return None
    try:
        import urllib.request

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as reply:
            head = json.load(reply).get("head") or {}
        return head.get("pitch")
    except (OSError, ValueError):
        return None

PICKUP_CHECK = ("The {arm} gripper has just closed on a tape roll and lifted it. Look at the {arm} wrist camera "
                "(between the fingers) and the head camera. Which roll is held between the {arm} gripper's fingers? "
                'Choose exactly one of: {choices}, "none" if the fingers hold nothing, or "unsure". '
                'Return only {{"held": "<choice>"}}.')


def held_roll(llm, views: dict, arm: str, words: list[str], model: str = "deepseek-flash") -> str:
    """One quick DeepSeek look at which roll a gripper holds (a fresh view right after the lift)."""
    from deepseek import DeepSeek, image_part

    llm = llm or DeepSeek(model, timeout=20)
    content = [{"type": "text", "text": PICKUP_CHECK.format(arm=arm, choices=", ".join(f'"{w}"' for w in words))}]
    for key in (f"camera_{arm}", "camera_front"):
        if views.get(key):
            content.append(image_part(views[key]))
    answer = llm.ask_json("You inspect a robot gripper. Reply with JSON only.", content, max_tokens=800)
    held = str(answer.get("held", "unsure")).strip().lower()
    return held if held in words or held in ("none", "unsure") else "unsure"


class OnsiteAgent:
    """Adapter: public_v2 observation -> agent_proxy.Agent, without blocking the robot on DeepSeek."""

    def __init__(self, agent_module, fast_wait: float = 0.1, grasp_feedback: bool = False, guard_actions: bool = False,
                 head_reframe: bool = False, agent_factory=None):
        self.head_reframe = head_reframe
        self.agent_factory = agent_factory
        self.ap = agent_module
        self.fast_wait = fast_wait
        self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        # AGENT_PICK_FIRST (on in run_demo): the pickup phase says only "pick up the X". Real Demo1 run 5: with the
        # whole "put the light purple roll into the brown box" command the left gripper went for the box and closed
        # empty three times next to it.
        pick_first = os.environ.get("AGENT_PICK_FIRST") == "1"
        self.feedback = (GraspFeedback(agent_module.log, inline_pickup=guard_actions and not pick_first,
                                       recover_release=guard_actions) if grasp_feedback else None)
        self.reason = ""
        self.reset(None)

    def reset(self, goal):
        from agent_struct import team_design_task

        self.agent = (self.agent_factory or self.ap.make_agent)(goal) if goal is not None else None
        self.design_plan = bool(goal) and self.ap.VARIANT != "direct" and team_design_task(goal)
        self.goal = goal
        self.home = None
        self.motion_started = None
        self.api_grip_max = API_GRIP_MAX["quanta_x1_pro/gripper-g"]
        self.embodiment = None
        self.current = goal               # until the first plan: the task text itself (works well with WALLX)
        self.future = None
        self.idle = False
        self.complete = False
        self.calls = 0
        self.prev_state = None            # measured arm state of the previous request
        self.still_run = 0                # consecutive requests in which both arms (and grippers) did not move
        self.skipped = 0                  # requests that ran while the agent was thinking
        self.sent_before = None
        self.awaiting_pick_plan = self.feedback is not None and bool(goal) and supported_task(goal)
        self.awaiting_design_plan = self.design_plan
        self.blind_demo = os.environ.get("AGENT_BLIND_DEMO") == "1"
        self.awaiting_scene_plan = self.blind_demo and bool(goal)
        self.scene_failures = 0
        self.measured = None              # last observed absolute arm poses (public_v2 units), for holding still
        self.holding = None               # reason both arms are held still on this request, if any
        self.hold_requests = 0
        self.hold_expired = False
        self.hold_for = None              # the reason the current hold count belongs to
        self.identity = None              # running pickup check: (future, arm, target word)
        self.drop = None                  # wrong roll being released in place: {"arm", "colour", "requests"}
        self.identity_pool = None
        self.carried = False              # the grasp feedback's carry state on the previous request
        self.arms = None                  # ONSITE_SENSOR_PORT + ONSITE_ARM_HINT: head-depth choice of the gripper
        port = os.environ.get("ONSITE_SENSOR_PORT")
        if goal and port and os.environ.get("ONSITE_ARM_HINT") == "1":
            from deepseek import DeepSeek
            from head_depth import ArmSelector

            model = os.environ.get("AGENT_MODEL", "deepseek-flash")
            self.arms = ArmSelector(self.ap.log, int(port), lambda: DeepSeek(model, timeout=30))
        if self.feedback is not None:
            self.feedback.reset()

    def _instruction(self, req: dict) -> str:
        instruction = self.current
        if self.feedback is not None and supported_task(self.goal):
            instruction = self.feedback.instruction_for(self.current, req)
            carry = bool(self.feedback.carry)
            if carry and not self.carried:
                self._pickup_confirmed(req)
            self.carried = carry
        if self.arms is not None:
            from head_depth import with_arm

            target = target_of(self.current) if supported_task(self.goal or "") else None
            self.arms.update(target, (req.get("views") or {}).get("camera_front"))
            if target and self.arms.arm:
                instruction = with_arm(instruction, self.arms.arm)
        self._update_hold()
        return instruction

    def _pickup_confirmed(self, req: dict):
        """D1: a confirmed pickup says nothing about which roll is held. Keep it still and let the agent look."""
        contact = self.feedback.contact
        arm = contact.arm if contact is not None else None
        frame = None
        if arm and self.agent is not None:
            image = (req.get("views") or {}).get(f"camera_{arm}")
            frames = Path(self.ap.state_dir()) / "frames"
            try:
                frames.mkdir(parents=True, exist_ok=True)
                frame = frames / f"grasp_{time.strftime('%H%M%S')}_{arm}.jpg"
                frame.write_bytes(base64.b64decode(image))
            except (OSError, TypeError, ValueError):
                frame = None
        self.ap.log(event="onsite_pickup_frame", arm=arm, target=self.feedback.target,
                    frame=frame.name if frame else None)
        agent = self.agent
        if not (getattr(agent, "fast_recheck", False) and getattr(agent, "demo", None) == "d1" and arm and agent.items):
            return
        colours = [x["c"] for x in agent.items] + list(agent.exclude)
        words = {agent.w(c): c for c in colours}
        target = (self.feedback.target or "").removesuffix(" tape roll")
        model = os.environ.get("AGENT_MODEL", "deepseek-flash")
        views = dict(req.get("views") or {})
        if self.identity_pool is None:
            self.identity_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="pickup")

        def look():
            return held_roll(None, views, arm, list(words), model)

        self.identity = (self.identity_pool.submit(copy_context().run, look), arm, target, words, time.monotonic())
        self.ap.log(event="pickup_check_start", arm=arm, target=target)

    def _pickup_result(self):
        """Hand a finished pickup check to the agent; a different roll is put back without a second look."""
        if self.identity is None or not self.identity[0].done():
            return
        future, arm, target, words, started = self.identity
        self.identity = None
        try:
            held = future.result()
        except Exception as exc:                  # no verdict: the regular checks carry on
            self.ap.log(event="pickup_check", arm=arm, target=target, held=None, error=repr(exc)[:160])
            return
        self.ap.log(event="pickup_check", arm=arm, target=target, held=held,
                    seconds=round(time.monotonic() - started, 1))
        if held not in ("none", "unsure", target) and held in words:
            self.drop = {"arm": arm, "colour": words[held], "requests": 0}
            self.ap.log(event="pickup_drop_start", arm=arm, held=held, target=target)

    def _drop_progress(self):
        """Release a wrongly picked roll in place; fall back to the agent's correction if the jaw stays closed."""
        drop = self.drop
        if drop is None or not self.measured:
            return
        opening = self.measured[f"{drop['arm']}_ee"][2]
        if opening >= DROP_DONE:
            self.drop = None
            self.agent.external.append(("dropped", drop["colour"]))
            if self.feedback is not None:
                self.feedback.reset(self.feedback.target)     # pick the named roll again
            self.carried = False
            self.ap.log(event="pickup_drop_done", arm=drop["arm"], colour=drop["colour"], requests=drop["requests"],
                        jaw=round(opening, 4))
        elif drop["requests"] >= DROP_MAX_REQUESTS:
            self.drop = None
            self.agent.external.append(("wrong_roll", drop["colour"]))
            self.ap.log(event="pickup_drop_failed", arm=drop["arm"], colour=drop["colour"], jaw=round(opening, 4))
        else:
            drop["requests"] += 1

    def _update_hold(self):
        agent = self.agent
        reason = None
        self._pickup_result()
        self._drop_progress()
        if getattr(agent, "fast_recheck", False) and not getattr(agent, "done", False):
            reason = agent.hold_reason
        if self.drop is not None:
            reason = "drop"                       # before anything else: the wrong roll must not travel
        if reason is None and self.awaiting_scene_plan and self.scene_failures:
            reason = "scene_plan"
        if reason is None and self.identity is not None:
            reason = "grasp"
        if reason is None and any(kind == "wrong_roll" for kind, _ in list(getattr(agent, "external", None) or [])):
            reason = "wrong_roll"                 # a pickup verdict the agent has not turned into a command yet
        if reason is None and self.arms is not None and self.arms.pending:
            reason = "arm_select"
        if reason != self.hold_for:
            # A new reason starts its own count (real run: a placement hold that turned into the arm choice for the
            # next roll hit the limit at once, and WALL-X moved before the gripper was named).
            if self.holding:
                self.ap.log(event="onsite_hold_end", reason=self.holding, requests=self.hold_requests)
            self.holding, self.hold_requests, self.hold_expired, self.hold_for = None, 0, False, reason
        if reason is None or self.hold_expired:
            self.holding = None
            return
        limit = HOLD_MAX_HELD if reason in HELD_REASONS else HOLD_MAX_REQUESTS
        if self.hold_requests >= limit:
            self.ap.log(event="onsite_hold_expired", reason=reason, requests=self.hold_requests)
            self.holding, self.hold_expired = None, True
            return
        if not self.holding:
            self.ap.log(event="onsite_hold_start", reason=reason)
        self.holding = reason
        self.hold_requests += 1

    def hold_reply(self, reply_frame: bytes) -> bytes:
        """Replace every WALL-X row of both arms with the measured pose and gripper (sync inference only)."""
        reply = official.unpack(reply_frame)
        if not isinstance(reply, dict) or "error" in reply or not self.measured:
            return reply_frame
        actions = reply.get("actions") or {}
        embodiment = reply.get("embodiment", self.embodiment or "quanta_x1_pro/gripper-g")
        for arm in ("left_ee", "right_ee"):
            action = actions.get(arm)
            if not isinstance(action, dict) or arm not in self.measured:
                return reply_frame
            rows = len(np.asarray(action.get("position", [])))
            if rows < 1:
                return reply_frame
            p, r, g = self.measured[arm]
            if self.drop is not None and arm == f"{self.drop['arm']}_ee":
                g = DROP_OPEN                     # open this jaw where it is: the wrong roll falls back on the table
            # The measured G jaw reads slightly below 0 when closed (-0.010 on 2026-11-27) and up to the 1.89 rad
            # hardware stop when open; commands must stay inside the API range.
            g = float(np.clip(g, 0.0, self.api_grip_max))
            action.update(position=np.tile(p, (rows, 1)), rotation_rpy=np.tile(r, (rows, 1)),
                          gripper=np.full(rows, g))
        try:
            checked_actions(reply, embodiment, None)
        except (ValueError, KeyError) as error:
            self.ap.log(event="onsite_hold_rejected", reason=str(error)[:120])
            return reply_frame
        return official.pack(reply)

    # -- format conversion ------------------------------------------------------------------------------------
    def to_agent_request(self, observation: dict) -> dict:
        obs = observation["observation"]
        self.embodiment = observation["embodiment"]
        self.api_grip_max = API_GRIP_MAX[self.embodiment]
        state = {}
        extra = obs.get("extra_state")
        self.measured = {}
        for arm, key in (("left_ee", "follow1_pos"), ("right_ee", "follow2_pos")):
            st = obs["state"][arm]
            p = np.asarray(st["position"], float)
            r = np.asarray(st["rotation_rpy"], float)
            self.measured[arm] = (p.copy(), r.copy(), float(np.asarray(st["gripper"], float)))
            if self.home is None or arm not in self.home:
                self.home = self.home or {}
                self.home[arm] = (p.copy(), r.copy())
            hp, hr = self.home[arm]
            g = float(np.asarray(st["gripper"], float)) / self.api_grip_max
            state[key] = np.r_[p - hp, (r - hr + np.pi) % (2 * np.pi) - np.pi, g].astype(np.float32)
            if isinstance(extra, dict):
                try:
                    joints = np.asarray(extra.get(key.replace("_pos", "_joints"), []), float)
                except (ValueError, TypeError):
                    continue
                if joints.shape == (6,) and np.isfinite(joints).all():
                    state[f"{arm.removesuffix('_ee')}_arm_joints"] = joints
        imgs = obs["images"]
        return {"instruction": self.goal,
                "views": {"camera_front": b64(imgs["front"]), "camera_left": b64(imgs["left_wrist"]),
                          "camera_right": b64(imgs["right_wrist"])},
                "state": state}

    # -- decision -----------------------------------------------------------------------------------------------
    @property
    def policy_holds(self) -> bool:
        return bool(getattr(self.agent, "holds_for_review", False))

    def _run(self, req: dict, idle: bool) -> str:
        return self.agent.instruction_for(req, idle)

    def step(self, observation: dict, goal: str) -> str | None:
        """Instruction for this request, or None when the agent has declared the task complete."""
        if goal != self.goal:
            self.reset(goal)
        if self.complete:
            return None
        self.policy_waiting = False
        req = self.to_agent_request(observation)
        if self.motion_started is None and any(
                np.linalg.norm(req["state"][key][:3]) >= 0.005 or np.max(np.abs(req["state"][key][3:6])) >= 0.02
                for key in ("follow1_pos", "follow2_pos")):
            self.motion_started = time.monotonic()
            self.ap.log(event="onsite_motion_start")
        self._measure(req["state"])
        if self.future is None:
            self.calls += 1
            self.sent_before = getattr(self.agent, "sent", None)
            self.future = self.pool.submit(copy_context().run, self._run, req, self.idle)
        else:
            self.skipped += 1
        waiting_for_plan = self.awaiting_scene_plan or self.awaiting_design_plan or self.awaiting_pick_plan
        try:
            plan_wait = 90 if self.awaiting_scene_plan else 45 if self.awaiting_design_plan else 20 if self.awaiting_pick_plan else self.fast_wait
            out = self.future.result(timeout=32 if self.policy_holds else plan_wait)
        except concurrent.futures.TimeoutError:
            if self.policy_holds:
                self.policy_waiting = True
                self.ap.log(event="new_d4_waiting", reason="visual check still running")
                return "conformance check"
            if self.awaiting_scene_plan:
                raise TimeoutError("The observation-based demo decision timed out")
            if waiting_for_plan:
                raise TimeoutError("The initial ordered task plan timed out")
            return self._instruction(req)
        except Exception as exc:          # LLM / agent failure: keep the last instruction, log, carry on
            from agent_struct import ScenePlanError

            self.future = None
            self.ap.log(event="onsite_agent_error", error=repr(exc))
            if self.policy_holds:
                self.policy_waiting = True
                return "conformance check"
            if waiting_for_plan or isinstance(exc, ScenePlanError):    # blind D4 re-plan after uncovering
                raise
            return self._instruction(req)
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
        if self.awaiting_scene_plan and (not getattr(self.agent, "items", None) or self.current == self.goal):
            self.scene_failures += 1
            pitch = None if self.head_reframe else head_pitch()
            if hasattr(self.agent, "warmup"):
                self.agent.warmup = 1
            if self.scene_failures >= SCENE_LOOKS:
                if self.head_reframe:
                    raise ScenePlanExhausted("The current view did not yield a scene plan")
                self.ap.log(event="scene_plan_failed", looks=self.scene_failures, head_pitch=pitch)
                raise ValueError(f"The current scene did not yield a demo plan after {self.scene_failures} looks")
            self.ap.log(event="scene_plan_retry", look=self.scene_failures, head_pitch=pitch)
            return self._instruction(req)
        self.awaiting_scene_plan = False
        if self.awaiting_design_plan and (not self.agent.items or self.current == self.goal):
            raise ValueError("Read the colour card before starting the ordered task")
        self.awaiting_design_plan = False
        if self.awaiting_pick_plan and not target_of(self.current):
            raise ValueError("The initial plan does not name a pickup target")
        self.awaiting_pick_plan = False
        return self._instruction(req)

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
                if np.ptp(p, axis=0).max() > IDLE_POS or np.ptp(g) > IDLE_GRIP * self.api_grip_max:
                    moving = True
            if self.ap.IDLE_SOURCE == "command":      # old signal: WALLX's commanded rows barely move
                self.idle = bool(acts) and not moving
        except Exception:
            pass

    def guard_reply(self, reply_frame: bytes) -> bytes:
        """Apply the same grip-transition guard used in simulation to public_v2 action rows."""
        if self.holding:
            return self.hold_reply(reply_frame)
        if self.feedback is None or self.feedback.target is None or not self.home:
            return reply_frame
        reply = official.unpack(reply_frame)
        if not isinstance(reply, dict) or "error" in reply:
            return reply_frame
        actions = reply.get("actions") or {}
        fields = {"left_ee": "follow1_pos", "right_ee": "follow2_pos"}
        native = {}
        for arm, field in fields.items():
            action = actions.get(arm)
            if not isinstance(action, dict) or arm not in self.home:
                return reply_frame
            hp, hr = self.home[arm]
            try:
                p, r, g = (np.asarray(action[name], dtype=float) for name in ("position", "rotation_rpy", "gripper"))
            except (KeyError, TypeError, ValueError):
                return reply_frame
            if p.shape != (32, 3) or r.shape != p.shape or g.shape != (32,):
                return reply_frame
            native[field] = np.column_stack((p - hp, (r - hr + np.pi) % (2 * np.pi) - np.pi, g / self.api_grip_max))
        guarded = self.feedback.guard_sim_actions(native)
        if guarded is native:
            return reply_frame
        for arm, field in fields.items():
            hp, hr = self.home[arm]
            rows = guarded[field]
            changed = np.any(rows != native[field], axis=1)
            original = actions[arm]
            p, r, g = (np.asarray(original[name], dtype=float).copy() for name in ("position", "rotation_rpy", "gripper"))
            p[changed] = rows[changed, :3] + hp
            r[changed] = (rows[changed, 3:6] + hr + np.pi) % (2 * np.pi) - np.pi
            g[changed] = np.clip(rows[changed, 6], 0.0, 1.0) * self.api_grip_max
            original.update(position=p, rotation_rpy=r, gripper=g)
        self.ap.log(event="onsite_action_adjusted", target=self.feedback.target)
        return official.pack(reply)


def validate_request(request: dict):
    """The organisers' request checks. Their harness predates teletwin_desktop/gripper-g, which the WALL-X API guide
    lists for the same G gripper range [0, 1.526]; check such a request as its quanta_x1_pro G equivalent."""
    if isinstance(request, dict) and request.get("embodiment") == "teletwin_desktop/gripper-g":
        request = {**request, "embodiment": "quanta_x1_pro/gripper-g"}
    official.validate_request(request)


def scripted_toss(agent, embodiment: str, horizon: int, valid_rows: int):
    """Rows of the new D4 towel toss in the public_v2 frame, or None when no toss is running."""
    policy = getattr(agent, "agent", None)
    toss = getattr(policy, "toss", None)
    if (toss is None or toss.finished or getattr(agent, "policy_waiting", False) or not agent.home
            or getattr(policy, "sent", None) != "scripted towel toss"):
        return None
    rows = toss.next_rows(horizon, valid_rows)
    actions = {}
    for arm, key in (("left_ee", "follow1_pos"), ("right_ee", "follow2_pos")):
        hp, hr = agent.home[arm]
        block = rows[key]
        actions[arm] = {"position": block[:, :3] + hp,
                        "rotation_rpy": (block[:, 3:6] + hr + np.pi) % (2 * np.pi) - np.pi,
                        "gripper": np.clip(block[:, 6], 0.0, 1.0) * API_GRIP_MAX[embodiment]}
    return {"embodiment": embodiment, "actions": actions, "valid_rows": valid_rows, "output_source": "new_demo4_toss"}


def checked_actions(reply: dict, embodiment: str, horizon: int | None) -> dict[str, np.ndarray]:
    """Validate the two synchronized public_v2 arm trajectories before forwarding them."""
    if not isinstance(reply, dict) or "error" in reply:
        raise ValueError("WALLX did not return an action reply")
    if reply.get("embodiment", embodiment) != embodiment:
        raise ValueError("WALLX action embodiment differs from the observation")
    actions = reply.get("actions")
    if not isinstance(actions, dict):
        raise ValueError("WALLX reply is missing actions")
    rows_by_arm = {}
    for arm in ("left_ee", "right_ee"):
        block = actions.get(arm)
        if not isinstance(block, dict) or not all(field in block for field in ACTION_FIELDS):
            raise ValueError(f"WALLX reply is missing fields for {arm}")
        p, r, g = (np.asarray(block[field]) for field in ACTION_FIELDS)
        count = len(p) if p.ndim == 2 else 0
        if not count or p.shape != (count, 3) or r.shape != p.shape or g.shape != (count,):
            raise ValueError(f"WALLX reply has inconsistent row shapes for {arm}")
        if horizon is not None and count != horizon:
            raise ValueError(f"WALLX reply row count differs from the advertised horizon for {arm}")
        if any(a.dtype.kind not in "fiu" or not np.isfinite(a).all() for a in (p, r, g)):
            raise ValueError(f"WALLX reply contains non-finite or non-numeric actions for {arm}")
        if np.any((g < -1e-6) | (g > API_GRIP_MAX[embodiment] + 1e-6)):
            raise ValueError(f"WALLX reply exceeds the API gripper range for {arm}")
        rows_by_arm[arm] = np.column_stack((p, r, g))
    count = len(rows_by_arm["left_ee"])
    if len(rows_by_arm["right_ee"]) != count:
        raise ValueError("WALLX reply arm horizons differ")
    valid_rows = reply.get("valid_rows", count)
    if type(valid_rows) is not int or not 1 <= valid_rows <= count:
        raise ValueError("WALLX reply has invalid valid_rows")
    return rows_by_arm


def audit_write(path: Path, **entry):
    try:
        with path.open("a") as ledger:
            ledger.write(json.dumps(entry, default=official.json_state, allow_nan=False) + "\n")
    except (OSError, ValueError, TypeError) as error:
        print(json.dumps({"event": "action_audit_error", "error_type": type(error).__name__}), flush=True)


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
        embodiment = observation.get("embodiment")
        meta["api_gripper_max"] = API_GRIP_MAX.get(embodiment)
        if embodiment in ("quanta_x1_pro", "quanta_x1_pro/gripper-g", "teletwin_desktop/gripper-g"):
            meta["physical_gripper_open_max_rad"] = G_HARDWARE_OPEN_RAD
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
    """The organiser's relay loop with an optional synchronous grasp guard."""

    def __init__(self, upstream_url, headers=None, agent_factory=None, timeout=60, run_dir: Path | None = None,
                 guard_actions=False, audit_actions=False, head_container=None, auto_demo=False):
        super().__init__(upstream_url, headers, agent=None, agent_every=1, timeout=timeout)
        self.agent_factory = agent_factory
        self.run_dir = run_dir
        self.guard_actions = guard_actions
        self.audit_actions = audit_actions
        self.head_container = head_container
        self.auto_demo = auto_demo
        self.single_session = os.environ.get("AGENT_BLIND_DEMO") == "1" and not auto_demo
        self.session_claimed = False

    async def handle(self, downstream):
        if self.single_session:
            if self.session_claimed:
                await downstream.close(code=1008, reason="This demo session has already been used")
                return
            self.session_claimed = True
        agent = self.agent_factory() if self.agent_factory else None    # fresh state per WebUI session
        run_dir = self.run_dir
        index = 0
        session = f"{time.strftime('%H%M%S')}_{uuid4().hex[:8]}"
        if self.auto_demo and agent is not None and run_dir is not None:
            run_dir = run_dir / f"{time.strftime('%Y%m%d_%H%M%S')}_webui-eval_{session.split('_')[1]}"
            run_dir.mkdir(parents=True, exist_ok=True)
            CASE_RUN_DIR.set(str(run_dir))  # each WebSocket task and its workers keep this case’s log path
            print(json.dumps({"session": session, "event": "session_dir", "run_dir": str(run_dir)}), flush=True)
        audit = None
        raw_obs = None
        framing = None
        framing_goal = None
        logged_verbatim = None

        def log_framing(**entry):
            if audit is not None:
                audit_write(audit, index=index, **entry)
            print(json.dumps({"session": session, "index": index, **entry}), flush=True)

        try:
            if self.audit_actions and run_dir is not None:
                audit_dir = run_dir / "action_audit"
                audit_dir.mkdir(parents=True, exist_ok=True)
                audit = audit_dir / f"{session}.jsonl"
            async with connect(self.upstream_url, additional_headers=self.headers, proxy=None, ping_interval=None,
                               compression=None, open_timeout=10, close_timeout=2,
                               max_size=official.MAX_FRAME_BYTES) as upstream:
                metadata = await asyncio.wait_for(upstream.recv(), self.timeout)
                meta = official.unpack(metadata)
                if not isinstance(meta, dict):
                    raise ValueError("Expected WALLX metadata object")
                horizon = meta.get("action_horizon")
                if audit is not None:
                    audit_write(audit, event="metadata", action_horizon=horizon, row_dt_s=meta.get("row_dt_s"),
                                valid_rows=meta.get("valid_rows"))
                await downstream.send(metadata)
                async for frame in downstream:
                    raw_obs = None
                    started = time.monotonic()
                    observation = official.unpack(frame)
                    validate_request(observation)
                    if self.guard_actions and (observation.get("use_rtc") or observation.get("prev_action_chunk")):
                        print("Action guard requires synchronous inference in WebUI.", flush=True)
                        await downstream.close(code=1008, reason="Action guard requires synchronous inference")
                        return
                    raw_obs = observation if index < CALIB_N else None
                    goal = official.instruction_text(observation.get("instruction"))
                    demo = detect_demo(goal) if self.auto_demo else VERBATIM_DEMO
                    if demo:
                        verbatim, goal = goal, verbatim_task(demo, goal)
                        if verbatim != logged_verbatim:
                            logged_verbatim = verbatim
                            print(json.dumps({"session": session, "event": "verbatim_task", "demo": demo,
                                              "verbatim": verbatim, "task": goal}, ensure_ascii=False), flush=True)
                    instruction = goal
                    if agent is not None:
                        vision_error = None
                        if self.head_container:
                            if framing is None:
                                framing = HeadReframe(self.head_container, meta, b64, log_framing)
                                framing_goal = goal
                            if goal != framing_goal:
                                raise ValueError("A changed task requires a fresh framing session")
                            instruction, local = await plan_with_reframe(agent, observation, goal, framing)
                            if local is not None:
                                checked_actions(local, observation["embodiment"], horizon)
                                response = official.pack(local)
                                await asyncio.wait_for(downstream.send(response), self.timeout)
                                if "head_pose" in local["actions"]:
                                    log_framing(event="scene_head_chunk", valid_rows=local["valid_rows"],
                                                  head_pose=local["actions"]["head_pose"].tolist())
                                if raw_obs is not None and run_dir is not None:
                                    calib_dump(run_dir, session, index, raw_obs, response)
                                index += 1
                                continue
                        else:
                            try:
                                instruction = await asyncio.to_thread(agent.step, observation, goal)
                            except (TimeoutError, ValueError) as exc:
                                if not self.auto_demo:
                                    raise
                                vision_error = str(exc)
                                instruction = None
                        toss = agent.policy_holds and scripted_toss(agent, observation["embodiment"], horizon,
                                                                    meta.get("valid_rows", horizon))
                        if toss:
                            checked_actions(toss, observation["embodiment"], horizon)
                            await asyncio.wait_for(downstream.send(official.pack(toss)), self.timeout)
                            if audit is not None:
                                audit_write(audit, index=index, event="new_d4_toss",
                                            state=observation["observation"]["state"],
                                            actions=checked_actions(toss, observation["embodiment"], horizon))
                            index += 1
                            continue
                        d4_hold = agent.policy_holds and (agent.policy_waiting or agent.agent.hold_reason)
                        if d4_hold or (self.auto_demo and instruction is None):
                            state = observation["observation"]["state"]
                            embodiment = observation["embodiment"]
                            actions = {}
                            for arm in ("left_ee", "right_ee"):
                                measured = state[arm]
                                actions[arm] = {
                                    "position": np.tile(measured["position"], (horizon, 1)),
                                    "rotation_rpy": np.tile(measured["rotation_rpy"], (horizon, 1)),
                                    "gripper": np.full(horizon, np.clip(float(measured["gripper"]), 0, API_GRIP_MAX[embodiment])),
                                }
                            if d4_hold:
                                source, reason = "new_demo4_hold", agent.agent.hold_reason or "new_d4_review"
                            elif vision_error is not None:
                                source, reason = "onsite_vision_hold", vision_error
                            else:
                                source, reason = "onsite_complete_hold", "complete"
                            local = {"embodiment": embodiment, "actions": actions,
                                     "valid_rows": meta.get("valid_rows", horizon), "output_source": source}
                            checked_actions(local, observation["embodiment"], horizon)
                            await asyncio.wait_for(downstream.send(official.pack(local)), self.timeout)
                            if audit is not None:
                                audit_write(audit, index=index, event="new_d4_hold" if d4_hold else source,
                                            reason=reason)
                            index += 1
                            continue
                        if instruction is None:
                            print(json.dumps({"event": "complete", "index": index}), flush=True)
                            print("Agent judged the task complete. End the session in WebUI.", flush=True)
                            await downstream.close(code=1000, reason="Task complete; end the session in WebUI")
                            return
                        observation = {**observation, "instruction": instruction}
                        if framing is not None:
                            observation["return_body"] = {"car_pose": False, "head_pose": False, "lift": False}
                        frame = official.pack(observation)
                    sent_at = time.monotonic()
                    await asyncio.wait_for(upstream.send(frame), self.timeout)
                    response = await asyncio.wait_for(upstream.recv(), self.timeout)
                    received_at = time.monotonic()
                    if self.audit_actions:
                        original = official.unpack(response)
                        embodiment = observation["embodiment"]
                        raw_actions = checked_actions(original, embodiment, horizon)
                    original_response = response
                    if framing is not None:
                        model_reply = official.unpack(response)
                        arm_reply = without_body_actions(model_reply)
                        if arm_reply is not model_reply:
                            response = official.pack(arm_reply)
                    if self.guard_actions and agent is not None:
                        response = agent.guard_reply(response)
                    adjusted = response != original_response
                    if self.audit_actions and adjusted:
                        adjusted_actions = checked_actions(official.unpack(response), embodiment, horizon)
                    await asyncio.wait_for(downstream.send(response), self.timeout)
                    if audit is not None:
                        audit_write(audit, event="chunk", index=index, goal=goal, instruction=instruction,
                                    state=observation["observation"]["state"], embodiment=embodiment,
                                    raw_actions=raw_actions, adjusted_actions=adjusted_actions if adjusted else None,
                                    output_source=original.get("output_source"), valid_rows=original.get("valid_rows"),
                                    agent_ms=round((sent_at - started) * 1000, 1),
                                    wallx_ms=round((received_at - sent_at) * 1000, 1),
                                    relay_ms=round((time.monotonic() - received_at) * 1000, 1))
                    if raw_obs is not None and run_dir is not None:
                        calib_dump(run_dir, session, index, raw_obs, response)
                    if agent is not None:
                        agent.observe_reply(response)
                    motion_s = (time.monotonic() - agent.motion_started
                                if agent is not None and agent.motion_started is not None else None)
                    print(json.dumps({"event": "chunk", "index": index, "instruction": instruction,
                                      "motion_elapsed_s": None if motion_s is None else round(motion_s, 3),
                                      "elapsed_ms": round((time.monotonic() - started) * 1000, 1)}), flush=True)
                    index += 1
        except ConnectionClosed:
            print("Connection closed; end/confirm the session in WebUI.", flush=True)
        except Exception as error:
            if audit is not None:
                if raw_obs is not None:
                    calib_dump(run_dir, session, index, raw_obs)
                audit_write(audit, event="failure", index=index, error_type=type(error).__name__,
                            reason=str(error)[:200] if isinstance(error, ValueError) else None)
            print(f"Harness failed: {type(error).__name__}. Stop the session in WebUI.", flush=True)
            await downstream.close(code=1011, reason="Harness failure; stop in WebUI")


def auto_demo_agent(agent_module):
    """WebUI evaluation: each case's (translated) instruction picks the policy -- new D4 for D4, else structured."""
    def make(goal):
        demo = detect_demo(goal)
        agent_module.log(event="auto_demo", demo=demo, task=goal)
        if demo == "d4":
            from new_demo4 import NewDemo4Agent

            return NewDemo4Agent()
        return agent_module.make_agent(goal)
    return make

async def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--passthrough", action="store_true", help="relay only (direct WALLX baseline)")
    parser.add_argument("--variant", default="task", choices=["struct", "super", "vla", "task", "hybrid", "local", "base", "direct"])
    parser.add_argument("--grasp-feedback", action="store_true", help="verify named tape/cube pickups with wrist and arm feedback before placement")
    parser.add_argument("--guard-actions", action="store_true", help="hold action rows after a grasp transition in synchronous inference")
    parser.add_argument("--new-demo4", action="store_true", help="use the experimental towel and packing policy")
    parser.add_argument("--auto-demo", action="store_true",
                        help="WebUI evaluation: pick the Demo from each verbatim case instruction (new D4 for D4)")
    parser.add_argument("--head-reframe", metavar="CONTAINER", help="retry blind scene planning with head pitch adjustments")
    parser.add_argument("--audit-actions", action="store_true", help="check public_v2 action shapes and ranges and record model and forwarded rows")
    parser.add_argument("--fast-wait", type=float, default=0.1, help="s to wait for the agent before relaying (decisions without an LLM call take ms; the robot must not idle while DeepSeek thinks)")
    parser.add_argument("--run-dir", default=str(HERE / "runs" / time.strftime("%Y%m%d_%H%M%S")))
    args = parser.parse_args()
    if args.grasp_feedback and (args.passthrough or args.variant != "struct"):
        parser.error("--grasp-feedback requires --variant struct with the agent enabled")
    if args.guard_actions and not args.grasp_feedback:
        parser.error("--guard-actions requires --grasp-feedback")
    if args.head_reframe and not (args.guard_actions and args.audit_actions and os.environ.get("AGENT_BLIND_DEMO") == "1"):
        parser.error("--head-reframe requires a blind demo with action guard and audit enabled")
    if args.new_demo4 and not (args.guard_actions and args.audit_actions and os.environ.get("AGENT_BLIND_DEMO") == "1"):
        parser.error("--new-demo4 requires a blind demo with action guard and audit enabled")
    if args.auto_demo and (args.new_demo4 or args.head_reframe or not (args.guard_actions and args.audit_actions
                                                                     and os.environ.get("AGENT_BLIND_DEMO") == "1")):
        parser.error("--auto-demo needs action guard, audit and AGENT_BLIND_DEMO=1, without --new-demo4 / --head-reframe")
    headers_file = os.environ.get("WALLX_HEADERS_FILE")
    headers = json.loads(Path(headers_file).read_text()) if headers_file else {}
    if not isinstance(headers, dict):
        parser.error("WALLX_HEADERS_FILE must contain a JSON object")
    factory = None
    if not args.passthrough:
        setup_env(args.variant, Path(args.run_dir))
        import agent_proxy
        if args.grasp_feedback and agent_proxy.VARIANT != "struct":
            parser.error("Set AGENT_VARIANT=struct or unset it before enabling grasp feedback")
        agent_factory = None
        if args.new_demo4:
            from new_demo4 import NewDemo4Agent

            def agent_factory(_goal):
                return NewDemo4Agent()

        elif args.auto_demo:
            agent_factory = auto_demo_agent(agent_proxy)

        factory = lambda: OnsiteAgent(agent_proxy, fast_wait=args.fast_wait, grasp_feedback=args.grasp_feedback,  # noqa: E731
                                      guard_actions=args.guard_actions, head_reframe=bool(args.head_reframe),
                                      agent_factory=agent_factory)
    relay = OnsiteHarness(official.WALLX_URL, headers, agent_factory=factory, run_dir=Path(args.run_dir),
                         guard_actions=args.guard_actions, audit_actions=args.audit_actions,
                         head_container=args.head_reframe, auto_demo=args.auto_demo)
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

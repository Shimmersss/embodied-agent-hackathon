"""Agent harness: sits between the PolicySpace WALLX gateway and a WALLX backend.

    ManaEnv -> gateway :8001 -> agent_proxy :8002 -> WALLX backend (:8003 mock, or the real service)

Every policy request carries the three camera views. The agent
  1. plans once: task instruction + head image -> list of atomic sub-instructions (DeepSeek, vision);
  2. forwards each request to WALLX with the *current sub-instruction* in place of the task text;
  3. checks progress with DeepSeek on the camera views whenever the arms go idle, every VERIFY_EVERY
     chunks, or when a step runs out of budget;
  4. on failure asks DeepSeek for a recovery plan from the current image (re-grasp, skip, reorder).
It never reads simulator state, so the same loop runs against the real WALLX and the real robot.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from contextlib import closing, nullcontext

import msgpack
import msgpack_numpy
import numpy as np
from websockets.sync.client import connect
from websockets.sync.server import serve

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from deepseek import CASE_RUN_DIR, DeepSeek, image_part  # noqa: E402
from card import read_card  # noqa: E402
from grasp_feedback import GraspFeedback, supported_task  # noqa: E402
import prompts  # noqa: E402

BACKEND = os.environ.get("AGENT_BACKEND", "ws://127.0.0.1:8003")
STATE_DIR = os.environ.get("AGENT_DIR", "/home/chase/LZX/shida/state/agent")
TRACE_EVERY = int(os.environ.get("AGENT_TRACE_EVERY", "0"))       # save observed RGB strips for sim diagnosis
GRASP_FEEDBACK = os.environ.get("AGENT_GRASP_FEEDBACK", "0") == "1"
VERIFY_EVERY = int(os.environ.get("AGENT_VERIFY_EVERY", "6"))     # chunks (1 chunk = 32 steps = 1.07 s sim)
STEP_BUDGET = int(os.environ.get("AGENT_STEP_BUDGET", "40"))      # chunks before a step counts as stuck
MIN_CHUNKS = int(os.environ.get("AGENT_MIN_CHUNKS", "2"))         # never judge a step before this many chunks
MAX_RECOVERIES = int(os.environ.get("AGENT_MAX_RECOVERIES", "1000"))   # never give up while time is left (round 6: super quit a d1c5 run at 377/450 requests; on site the harness would close the session)
WARMUP_CHUNKS = int(os.environ.get("AGENT_WARMUP_CHUNKS", "3"))  # chunks before the first look
HOME_BASE_H = float(os.environ.get("AGENT_HOME_BASE_H", "0.164"))  # gripper base height above the table at the start
                                                                   # pose (m); sim Quanta X1 at lift 0.379, re-measure on site
# On the real robot only WebUI may home or stop the arms (participant guide), and WALLX does not know a home pose:
# AGENT_NO_HOME=1 plans no "Return both arms to the home position." steps, retries a failed step directly, and
# marks the agent done after the final check (the harness then hands over to the operator).
NO_HOME = os.environ.get("AGENT_NO_HOME", "") not in ("", "0")
IDLE_EPS = 0.002                                                  # m: arm command range inside one chunk
IDLE_CHUNKS = int(os.environ.get("AGENT_IDLE_CHUNKS", "11"))      # consecutive still chunks before "arms idle"
# "Arms stopped" from the MEASURED arm state (2026-11-25): the request carries both end-effector poses and grippers,
# computed by the robot from its joint encoders. A request counts as still when, since the previous request, every
# arm moved less than STILL_POS and every gripper less than STILL_GRIP (encoder noise is below that; calibrate from
# the logged deltas on the first real run). AGENT_IDLE_SOURCE=command uses the old signal (WALLX's commanded rows).
STILL_POS = float(os.environ.get("AGENT_STILL_POS", "0.003"))     # m per request
STILL_GRIP = float(os.environ.get("AGENT_STILL_GRIP", "0.02"))    # gripper opening (0..1) per request
IDLE_SOURCE = os.environ.get("AGENT_IDLE_SOURCE", "state")
# (WALLX-like policies pause while aligning; the mock waits up to 10 chunks per waypoint, so shorter windows
#  declared healthy grasps failed and restarted them)
REF_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ref")   # wrist-camera examples of a successful hold
ORACLE = bool(os.environ.get("AGENT_ORACLE"))                     # run playbooks.PLANS verbatim, no LLM (physics tuning)
CASE_ID = os.environ.get("SHIDA_CASE", "")
SCORE_FILE = os.environ.get("SHIDA_SCORE_FILE", "")
DONE_FILE = os.environ.get("AGENT_DONE_FILE", "")                # written when the agent declares the task finished
HIDE_ORDER = bool(os.environ.get("AGENT_HIDE_ORDER"))             # strip the spelled-out colour order -> must read the card
HOME = "Return both arms to the home position."
RETRY_PREFIX = ["", "Try again: ", "Try once more: ", "Again: "]
# Agent variants compared on the same cases (see 框架学习与改进计划.md):
#   base  - pick / place / hand-over steps; any failure -> DeepSeek re-plans the rest (global)
#   local - like base, but a failed step is retried locally first (RoboClaw / Agentic Robot): arms home, same
#           instruction again; DeepSeek re-plans only after AGENT_LOCAL_RETRIES failures. The gripper sensor flags
#           an empty grasp (opened, then closed to ~0) without waiting for an image check. No "Try again:" prefixes.
#   task  - local + one plain command per object ("put the red tape roll into the brown box"); WALLX picks the arm
#   vla   - control group: the task text goes to WALLX unchanged; the agent only checks and retries
#   super - redesign (agent_super.py): understand the task, fewest whole commands, monitor without interrupting,
#           tiered recovery (resend -> rephrase -> re-plan), no home motions
#   direct- control group without any agent: the task text goes to WALLX, nothing is checked or retried
#   hybrid- first the whole task text (like vla), one local retry; if it still fails DeepSeek splits what is left
#           into one plain command per object (like task)
VARIANT = os.environ.get("AGENT_VARIANT", "base")
LOCAL = VARIANT in ("local", "task", "vla", "hybrid")
PER_OBJECT = VARIANT in ("task", "hybrid")          # re-plans use one plain command per object
LOCAL_RETRIES = int(os.environ.get("AGENT_LOCAL_RETRIES", "2"))
EMPTY_OPEN = float(os.environ.get("AGENT_EMPTY_OPEN", "0.15"))   # gripper opening (0..1): opened at least this wide,
EMPTY_CLOSED = 0.03                                               # then closed below this ...
EMPTY_CHUNKS = int(os.environ.get("AGENT_EMPTY_CHUNKS", "2"))    # ... for this many chunks (x 32 steps) = empty grasp
# WALLX re-grasps by itself after a miss; on "put" commands a quick verdict can cut that short (round 2, D2c1)
PUT_SENSOR = os.environ.get("AGENT_PUT_SENSOR", "1") != "0"
HOME_TOL = 0.02                            # m: arms count as home when every offset from the reset pose is below this
# Round 5 (2026-11-24): evaluate the agent the way it runs on site, and interrupt WALLX less.
# BACKGROUND: the agent (DeepSeek) thinks in a worker thread while the robot keeps executing the current instruction
#   (the on-site harness never stops the robot for DeepSeek; before this the sim robot stood still while it thought).
# CALM: act on a bad verdict only after CONFIRM in a row; a whole-task command gets PATIENCE chunks before it counts
#   as stuck (WALLX retracting between two grasp attempts looked like "stuck" / "failed" to a single check).
BACKGROUND = os.environ.get("AGENT_BACKGROUND", "1") != "0"
FAST_WAIT = float(os.environ.get("AGENT_FAST_WAIT", "0.3"))       # s to wait for the agent before relaying
CALM = os.environ.get("AGENT_CALM", "1") != "0"
CONFIRM = int(os.environ.get("AGENT_CONFIRM", "2")) if CALM else 1
PATIENCE = int(os.environ.get("AGENT_PATIENCE", "120"))           # chunks for a whole-task command (~2 min of robot time)


def with_home(steps: list) -> list:
    """Make the plan end with the home step (sim), or drop home steps entirely (on site)."""
    steps = [s for s in steps if s.get("instruction") != HOME] if NO_HOME else steps
    if not NO_HOME and (not steps or steps[-1]["instruction"] != HOME):
        steps = steps + [home_step()]
    return steps


def home_step() -> dict:
    return {"instruction": HOME, "arm": "both", "check": "Both arms are back at the home pose and hold nothing.", "code": "M1"}


def state_dir():
    return CASE_RUN_DIR.get() or STATE_DIR


def log(**kw):
    kw["t"] = round(time.time(), 3)
    line = json.dumps(kw, ensure_ascii=False)
    with open(os.path.join(state_dir(), "agent_log.jsonl"), "a") as f:
        f.write(line + "\n")
    print(line, flush=True)


def motion(prev, state) -> tuple[float, float] | None:
    """Largest end-effector move (m) and gripper change (0..1) of both arms between two measured states."""
    try:
        dp = dg = 0.0
        for k in ("follow1_pos", "follow2_pos"):
            a, b = np.asarray(prev[k], float).reshape(-1), np.asarray(state[k], float).reshape(-1)
            dp = max(dp, float(np.abs(b[:3] - a[:3]).max()))
            dg = max(dg, abs(float(b[6] - a[6])))
        return dp, dg
    except Exception:
        return None


def idle(resp: dict) -> bool:
    """True when both arms' commanded EE positions and grippers barely change over the chunk."""
    for k in ("follow1_pos", "follow2_pos"):
        a = np.asarray(resp.get(k))
        if a.ndim != 2 or a.shape[1] < 7:
            return False
        if np.ptp(a[:, :3], axis=0).max() > IDLE_EPS or np.ptp(a[:, 6]) > 0.02:
            return False
    return True


def proprio(state) -> dict:
    """Arm state from the WALLX request (same on the real robot): EE offset from the reset pose + gripper opening."""
    out = {}
    for arm, key in (("left", "follow1_pos"), ("right", "follow2_pos")):
        try:
            v = np.asarray((state or {}).get(key), dtype=float).reshape(-1)
            out[arm] = {"height_cm": round((HOME_BASE_H + v[2]) * 100, 1), "forward_cm": round(v[0] * 100, 1),
                        "opening": round(float(v[6]), 2)}
        except Exception:
            pass
    return out


def hide_order(task: str) -> str:
    return re.sub(r"\s+-\s+[a-z ,]+(?=\.)", "", task)


class Agent:
    def __init__(self):
        self.llm = DeepSeek(os.environ.get("AGENT_MODEL", "deepseek-flash"))
        self.task = None
        self.warmup = 0
        self.state = None
        self.step_start_head = None
        self.idle_run = 0
        self.on_disturb = None
        self.steps: list[dict] = []
        self.i = 0
        self.sent = None
        self.attempt = 0
        self.chunks = 0
        self.since_check = 0
        self.idle_checks = 0
        self.recoveries = 0
        self.done = False
        self.history: list[dict] = []
        self.reissued: dict[str, int] = {}
        self.n_req = 0
        self.bad_run = 0             # consecutive bad verdicts (CALM)
        self.done_run = 0            # consecutive "done" verdicts (CALM: a step is done after CONFIRM in a row)
        self.t0 = time.time()

    def budget(self) -> int:
        """Chunks a step may run before it counts as stuck: whole-task commands get more time when CALM."""
        return PATIENCE if CALM and self.steps and self.steps[self.i].get("code") == "-" else STEP_BUDGET

    # ------------------------------------------------------------------ LLM roles
    def _views(self, views: dict, which: tuple[str, ...]) -> list:
        parts = []
        for name in which:
            if views.get(name):
                parts += [{"type": "text", "text": f"[{prompts.VIEW_NAMES[name]}]"}, image_part(views[name])]
        return parts

    def _save(self, views: dict, tag: str):
        d = os.path.join(state_dir(), "frames")
        os.makedirs(d, exist_ok=True)
        import base64
        import io
        from PIL import Image
        ims = [Image.open(io.BytesIO(base64.b64decode(views[k]))).convert("RGB")
               for k in ("camera_left", "camera_front", "camera_right") if views.get(k)]
        h = min(im.height for im in ims)
        ims = [im.resize((int(im.width * h / im.height), h)) for im in ims]
        strip = Image.new("RGB", (sum(im.width for im in ims), h))
        x = 0
        for im in ims:
            strip.paste(im, (x, 0))
            x += im.width
        strip.save(os.path.join(d, f"{self.n_req:04d}_{tag}.jpg"), quality=80)

    def plan(self, views: dict):
        if ORACLE:
            import playbooks
            pb = playbooks.PLANS[CASE_ID]
            self.steps = [{"instruction": t} for t in pb["steps"]]
            self.on_disturb = pb.get("on_disturb")
            self.i, self.chunks = 0, 0
            self._save(views, "plan")
            log(event="plan", oracle=True, steps=self.steps)
            return
        task = hide_order(self.task) if HIDE_ORDER else self.task
        if VARIANT in ("vla", "hybrid"):
            self.steps = with_home([{"instruction": task, "arm": "both", "code": "-", "check": f"The whole task is done: {task}"}])
            self.i, self.attempt, self.chunks, self.since_check = 0, 0, 0, 0
            self._save(views, "plan")
            log(event="plan", variant=VARIANT, task=task, steps=self.steps)
            return
        card = None
        os.makedirs(os.path.join(state_dir(), "frames"), exist_ok=True)
        if "card" in task.lower() and views.get("camera_front"):
            try:
                card = read_card(self.llm, views["camera_front"], os.path.join(state_dir(), "frames", "card_crop.jpg"))
            except Exception as exc:
                card = {"found": False, "error": repr(exc)}
            log(event="card", **card)
        content = [{"type": "text", "text": prompts.plan_request(task, card, teach_on=not PER_OBJECT)}] + self._views(views, ("camera_front",))
        out = self.llm.ask_json(prompts.PLANNER_TASK if PER_OBJECT else prompts.PLANNER, content, max_tokens=3000)
        self.steps = with_home([s for s in out.get("steps", []) if s.get("instruction")])
        self.i, self.attempt, self.chunks, self.since_check = 0, 0, 0, 0
        self._save(views, "plan")
        log(event="plan", variant=VARIANT, task=task, card_order=out.get("card_order"), notes=out.get("notes"), steps=self.steps)

    def verify(self, views: dict, arms_idle: bool) -> dict:
        step = self.steps[self.i]
        arm = step.get("arm", "both")
        which = ("camera_front",) + {"left": ("camera_left",), "right": ("camera_right",)}.get(arm, ("camera_left", "camera_right"))
        pp = proprio(self.state)
        text = prompts.verify_request(self.task, step, self.steps[:self.i], self.chunks, arms_idle, pp)
        content = [{"type": "text", "text": text}]
        if self.step_start_head:
            content += [{"type": "text", "text": "[head camera when this step started]"}, image_part(self.step_start_head)]
        content += [{"type": "text", "text": "Current images:"}] + self._views(views, which)
        out = self.llm.ask_json(prompts.VERIFIER, content, max_tokens=1500)
        out["proprio"] = pp
        out["status"] = str(out.get("status", "in_progress")).lower()
        if out["status"] != "done" and self.idle_run >= 3 and step["instruction"].lower().lstrip().startswith("pick up"):
            # head view cannot show height and the full scene confuses held vs. lying objects: ask once more with
            # only the picking arm's wrist camera and reference images of a successful hold
            hold = self.holding_check(views, step)
            out["hold_check"] = hold
            if hold.get("holding") is True:
                out["status"] = "done"
        self._save(views, f"s{self.i}_{out['status']}")
        log(event="verify", step=self.i, instruction=step["instruction"], chunk=self.chunks, idle=arms_idle, **out)
        return out

    def holding_check(self, views: dict, step: dict) -> dict:
        arm = step.get("arm") or ("left" if "left arm" in step["instruction"] else "right")
        cam = {"left": "camera_left", "right": "camera_right"}.get(arm)
        if not cam or not views.get(cam):
            return {}
        import base64
        content = [{"type": "text", "text": "Reference images: wrist cameras of grippers that ARE holding an object - the object "
                                            "appears large, right between the two black fingertips, close to the camera."}]
        for f in sorted(os.listdir(REF_DIR)):
            with open(os.path.join(REF_DIR, f), "rb") as fh:
                content.append(image_part(base64.b64encode(fh.read()).decode()))
        obj = step["instruction"].split("Pick up the", 1)[-1].split(" with")[0].strip()
        content += [{"type": "text", "text": f"Current {arm} wrist camera. Is the {obj} held between this gripper's fingertips "
                                             "(large and close, like in the references), or are the fingers empty / is the object "
                                             "still lying small and far away on the table? Reply JSON only: "
                                             "{\"holding\": true|false, \"seen\": \"<one sentence>\"}"},
                    image_part(views[cam])]
        try:
            out = self.llm.ask_json("You check robot grasps from wrist camera images. Reply with JSON only.", content, max_tokens=800)
        except Exception as exc:
            out = {"error": repr(exc)}
        log(event="hold_check", step=self.i, **out)
        return out

    def recover(self, views: dict, reason: str, failed: str | None = None):
        self.recoveries += 1
        failed_step = self.steps[self.i] if self.i < len(self.steps) else {"instruction": failed or "final task check"}
        if VARIANT == "vla":       # control group: no re-planning, just start the whole task again from home
            again = [{"instruction": self.task, "arm": "both", "code": "-", "check": f"The whole task is done: {self.task}"}]
            self.steps = self.steps[:self.i] + ([] if NO_HOME else [home_step()]) + with_home(again)
            self.attempt, self.chunks, self.since_check, self.idle_checks = 0, 0, 0, 0
            self.done = False
            log(event="recover", n=self.recoveries, reason=reason, variant=VARIANT)
            return
        text = prompts.recover_request(self.task, self.history, failed_step, self.steps[self.i + 1:], reason,
                                       teach_on=not PER_OBJECT)
        out = self.llm.ask_json(prompts.PLANNER_TASK if PER_OBJECT else prompts.PLANNER,
                                [{"type": "text", "text": text}] + self._views(views, ("camera_front", "camera_left", "camera_right")), max_tokens=3000)
        new = with_home([s for s in out.get("steps", []) if s.get("instruction")])
        if not new:      # (only possible with NO_HOME) never leave the plan empty: retry the failed step / the task
            fi = failed_step.get("instruction")
            new = [dict(failed_step)] if fi and fi != "final task check" else \
                [{"instruction": self.task, "arm": "both", "code": "-", "check": f"The whole task is done: {self.task}"}]
        self.steps = self.steps[:self.i] + new
        self.attempt, self.chunks, self.since_check, self.idle_checks = 0, 0, 0, 0
        self.done = False
        log(event="recover", n=self.recoveries, reason=reason, analysis=out.get("analysis"), steps=new)

    def final_check(self, views: dict) -> dict:
        text = prompts.final_request(self.task, self.history)
        out = self.llm.ask_json(prompts.VERIFIER, [{"type": "text", "text": text}] + self._views(views, ("camera_front", "camera_left", "camera_right")), max_tokens=1500)
        out["complete"] = bool(out.get("complete"))
        self._save(views, "final_" + ("ok" if out["complete"] else "missing"))
        log(event="final_check", **out)
        return out

    def _finish(self, views: dict) -> bool:
        """Plan exhausted: check the whole task; returns True if the agent may stop."""
        f = self.final_check(views)
        if f["complete"] or self.recoveries >= MAX_RECOVERIES:
            self.done = True
            if DONE_FILE:          # tell the evaluation that the agent has finished (ends the case early)
                with open(DONE_FILE, "w") as fh:
                    fh.write(json.dumps({"complete": f["complete"], "t": time.time()}))
            log(event="plan_complete", complete=f["complete"], llm_calls=self.llm.calls, llm_seconds=round(self.llm.seconds, 1),
                wall=round(time.time() - self.t0, 1), recoveries=self.recoveries)
            return True
        self.history.append({"step": "final task check", "result": "failed", "reason": f.get("missing") or f.get("reason")})
        self.recover(views, "task not complete: " + str(f.get("missing") or f.get("reason")), failed="final task check")
        return False

    @staticmethod
    def _mock_holding() -> bool:
        """Oracle only: the mock reports its current waypoint; "hold" = primitive finished."""
        try:
            with open(os.environ.get("SHIDA_MOCK_STATUS", "/home/chase/LZX/shida/state/mock_status")) as f:
                return f.read().strip() == "hold"
        except OSError:
            return False

    def _oracle(self, views: dict) -> str:
        """Playbook runner: next step once the arms have been still for 3 chunks (the mock finished its primitive)."""
        self.chunks += 1
        disturbed = False
        if self.on_disturb and SCORE_FILE:
            try:
                with open(SCORE_FILE) as f:
                    disturbed = bool(json.load(f).get("disturbed"))
            except Exception:
                disturbed = False
        if disturbed:
            if True:
                log(event="oracle_disturb", at_step=self.i)
                self.steps = self.steps[:self.i] + [{"instruction": t} for t in self.on_disturb]
                self.on_disturb = None
                self.chunks = 0
                self._save(views, f"s{self.i}_disturb")
        elif self.chunks >= 3 and (self._mock_holding() or self.chunks >= 90):
            log(event="oracle_next", step=self.i, chunks=self.chunks, idle=self.idle_run)
            self._save(views, f"s{self.i}_end")
            self.i += 1
            self.chunks = 0
            if self.i >= len(self.steps):
                self.done = True
                if DONE_FILE:
                    with open(DONE_FILE, "w") as fh:
                        fh.write(json.dumps({"oracle": True, "t": time.time()}))
                log(event="plan_complete", oracle=True, wall=round(time.time() - self.t0, 1))
                return HOME
        instr = self.steps[self.i]["instruction"]
        if self.chunks == 0 and self.sent and self.sent.endswith(instr):
            self.reissued[instr] = self.reissued.get(instr, 0) + 1
            instr = f"Attempt {self.reissued[instr] + 1}: " + instr
        elif self.chunks > 0 and self.sent and self.sent.endswith(instr):
            instr = self.sent
        if instr != self.sent:
            log(event="send", step=self.i, instruction=instr)
        self.sent = instr
        return instr

    def _sensor_check(self, views: dict) -> str | None:
        """Cheap checks from the arm sensors (variants local/task/vla). Returns "home_done", a failure reason, or None."""
        step = self.steps[self.i]
        pp = proprio(self.state)
        if step["instruction"] == HOME:
            try:
                v = np.concatenate([np.asarray(self.state[k], float).reshape(-1)[:3] for k in ("follow1_pos", "follow2_pos")])
                prev = step.get("_prev")
                step["_prev"] = v.tolist()
                settled = prev is not None and np.abs(v - np.asarray(prev)).max() < 0.005
                # exactly home, or stopped close to it (after some WALLX motions the arm ends ~8 cm short of home)
                if self.chunks >= 2 and (np.abs(v).max() < HOME_TOL or (settled and np.abs(v).max() < 0.12)):
                    log(event="home_reached", step=self.i, chunk=self.chunks, residual_cm=round(float(np.abs(v).max()) * 100, 1))
                    return "home_done"
            except Exception:
                pass
            return None
        low = step["instruction"].lower()
        if not any(w in low for w in (("pick up", "put ", "stack ") if PUT_SENSOR else ("pick up",))):
            return None
        arm = step.get("arm") if step.get("arm") in ("left", "right") else None
        arms = [arm] if arm else ["left", "right"]
        opening = {a: pp.get(a, {}).get("opening", 0.0) for a in arms}
        g = step.setdefault("_grip", {a: {"max": 0.0, "prev": None, "still": 0, "held": False} for a in arms})
        empty = []
        for a in arms:
            st, o = g[a], opening[a]
            st["max"] = max(st["max"], o)
            # holding = the gripper closed by >=0.1 from its widest and stopped with the fingers apart (on an object);
            # after that, a release + close (end of a put) is not an empty grasp
            if st["prev"] is not None and abs(o - st["prev"]) < 0.02 and o > EMPTY_CLOSED and st["max"] - o >= 0.1:
                st["still"] += 1
                if st["still"] >= 2:
                    st["held"] = True
            else:
                st["still"] = 0
            st["prev"] = o
            if not st["held"] and st["max"] >= EMPTY_OPEN and o <= EMPTY_CLOSED:
                empty.append(a)
        step["_closed_run"] = step.get("_closed_run", 0) + 1 if empty else 0
        if step["_closed_run"] >= EMPTY_CHUNKS * max(1, VERIFY_EVERY // 6):
            self._save(views, f"s{self.i}_empty_grasp")
            log(event="sensor_fail", step=self.i, instruction=step["instruction"], arms=empty,
                grip={a: {k: g[a][k] for k in ("max", "held")} for a in arms}, opening=opening)
            return f"gripper sensor: the {'/'.join(empty)} gripper opened and then closed on nothing"
        return None

    def _fail(self, views: dict, reason: str) -> bool:
        """A step failed. Local variants: back home and retry the same step first; then (or in base) DeepSeek re-plans.
        Returns True when the agent has finished the episode."""
        step = self.steps[self.i]
        self.history.append({"step": step["instruction"], "result": "failed", "reason": reason})
        limit = 1 if (VARIANT == "hybrid" and step.get("code") == "-") else LOCAL_RETRIES
        if LOCAL and step["instruction"] != HOME and step.get("_attempts", 0) < limit:
            step["_attempts"] = step.get("_attempts", 0) + 1
            for k in ("_grip", "_closed_run", "_prev"):
                step.pop(k, None)
            if not NO_HOME:
                self.steps.insert(self.i, home_step())
            self.attempt, self.chunks, self.since_check, self.idle_checks = 0, 0, 0, 0
            log(event="local_retry", step=self.i + 1, instruction=step["instruction"], attempt=step["_attempts"], reason=reason)
            return False
        if self.recoveries < MAX_RECOVERIES:
            self.recover(views, reason)
            return False
        log(event="give_up_step", step=self.i)
        self.i += 1
        self.chunks = 0
        return self.i >= len(self.steps) and self._finish(views)

    # ------------------------------------------------------------------ control loop
    def instruction_for(self, req: dict, last_idle: bool) -> str:
        self.n_req += 1
        views = req.get("views") or {}
        self.state = req.get("state")
        if self.task is None:
            self.task = req.get("instruction") or ""
            self.warmup = WARMUP_CHUNKS
            log(event="episode", task=self.task, backend=BACKEND, variant=VARIANT)
        if self.warmup > 0:
            # let the policy settle the head on the table before looking (the first frame looks straight ahead)
            self.warmup -= 1
            if self.warmup == 0:
                self.plan(views)
            else:
                self.sent = HOME
                return HOME
        if self.done:
            return HOME
        if ORACLE:
            return self._oracle(views)
        self.chunks += 1
        self.since_check += 1
        if LOCAL:
            r = self._sensor_check(views)
            if r == "home_done":
                self.history.append({"step": HOME, "result": "done"})
                self.i += 1
                self.attempt, self.chunks, self.idle_checks, self.since_check = 0, 0, 0, 0
                if self.i >= len(self.steps) and self._finish(views):
                    return HOME
            elif r and self._fail(views, r):
                return HOME
        budget = self.budget()
        due = self.chunks > MIN_CHUNKS and (last_idle or self.since_check >= VERIFY_EVERY or self.chunks >= budget)
        if due and LOCAL and self.steps[self.i]["instruction"] == HOME:
            due = self.chunks >= STEP_BUDGET // 4      # home is judged from the arm sensors, not by DeepSeek
        if due:
            self.since_check = 0
            v = self.verify(views, last_idle)
            status = v["status"]
            if status == "in_progress" and last_idle:
                self.idle_checks += 1
            self.bad_run = self.bad_run + 1 if status == "failed" else 0
            self.done_run = self.done_run + 1 if status == "done" else 0
            if status == "done" and self.done_run < CONFIRM and self.steps[self.i]["instruction"] != HOME:
                log(event="done_unconfirmed", step=self.i, run=self.done_run)       # look again before moving on
                self.since_check = max(0, VERIFY_EVERY - 3)
            elif status == "done":
                self.done_run = 0
                self.history.append({"step": self.steps[self.i]["instruction"], "result": "done"})
                self.i += 1
                self.attempt, self.chunks, self.idle_checks, self.bad_run = 0, 0, 0, 0
                if self.i >= len(self.steps) and self._finish(views):
                    return HOME
            elif self.bad_run >= CONFIRM or self.chunks >= budget or self.idle_checks >= 2:
                self.bad_run = 0
                reason = v.get("reason") or ("step budget exceeded" if self.chunks >= budget else "arms idle, step not achieved")
                if self._fail(views, reason):
                    return HOME
        instr = self.steps[self.i]["instruction"]
        if LOCAL:
            pass                   # plain instruction every time: WALLX is stateless per request
        elif self.chunks == 0 and self.sent and self.sent.endswith(instr):
            # same text re-issued after a failure: mark it as a fresh attempt (a new string restarts WALLX)
            self.reissued[instr] = self.reissued.get(instr, 0) + 1
            k = self.reissued[instr]
            instr = (RETRY_PREFIX[k] if k < len(RETRY_PREFIX) else f"Attempt {k + 1}: ") + instr
        elif self.chunks > 0 and self.sent and self.sent.endswith(instr):
            instr = self.sent
        if instr != self.sent:
            log(event="send", step=self.i, instruction=instr, proprio=proprio(self.state))
            self.step_start_head = views.get("camera_front")
        self.sent = instr
        return instr


PROGRAM = os.environ.get("AGENT_PROGRAM", "")                    # program-as-policy mode (cap_runtime)


def program_handler(ws):
    """ASPIRE-style mode: a task program drives WALLX through cap_runtime's API; this loop only relays requests."""
    sys.path.insert(0, os.environ.get("CAP_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "cap")))
    import cap_runtime
    robot = cap_runtime.Robot(log, STATE_DIR, DONE_FILE)
    started = False
    with connect(BACKEND, max_size=None, compression=None, open_timeout=30) as be:
        ws.send(be.recv())
        for raw in ws:
            req = msgpack.unpackb(raw, object_hook=msgpack_numpy.decode)
            if (req.get("instruction") or "") == "conformance check":
                be.send(raw)
                ws.send(be.recv())
                continue
            req["instruction"] = robot.on_request(req)
            if not started:
                log(event="episode", task=robot.task, backend=BACKEND, program=PROGRAM)
                robot.start(PROGRAM)
                started = True
            be.send(msgpack.packb(req, default=msgpack_numpy.encode))
            out = be.recv()
            robot.on_response(idle(msgpack.unpackb(out, object_hook=msgpack_numpy.decode)))
            ws.send(out)


class DirectAgent(Agent):
    """Control group (AGENT_VARIANT=direct): no agent at all - WALLX gets the task text, nothing is checked."""

    def instruction_for(self, req: dict, last_idle: bool) -> str:
        self.n_req += 1
        if self.task is None:
            self.task = req.get("instruction") or ""
            log(event="episode", task=self.task, backend=BACKEND, variant=VARIANT)
            log(event="send", step=0, instruction=self.task)
        return self.task


def make_agent(task=None):
    if task and VARIANT != "direct" and not ORACLE:
        from agent_struct import StructAgent, team_design_task
        if team_design_task(task):
            return StructAgent()
    """The agent for this run: super (redesign), direct (no agent) or the variants of Agent."""
    if VARIANT == "super":
        from agent_super import SuperAgent
        return SuperAgent()
    if VARIANT == "struct":
        from agent_struct import StructAgent
        return StructAgent()
    if VARIANT == "direct":
        return DirectAgent()
    return Agent()


class Background:
    """Runs agent.instruction_for in a worker thread, as the on-site harness does (onsite/onsite_harness.py): while
    DeepSeek thinks, requests keep going to WALLX with the current instruction instead of the robot standing still.
    Non-LLM decisions return within FAST_WAIT, so they apply to the same request. Chunks that ran while the agent was
    busy are added to its counters (when its instruction did not change). The task text is sent until the agent has
    an instruction; HOME is only forwarded once the agent is done (on site only WebUI may home the robot)."""

    def __init__(self, agent, wait: float = FAST_WAIT):
        import concurrent.futures as cf
        self.cf = cf
        self.agent, self.wait = agent, wait
        self.pool = cf.ThreadPoolExecutor(max_workers=1)
        self.future = None
        self.current = None
        self.skipped = 0
        self.sent_before = None
        self.total_skipped = 0

    @property
    def sent(self):
        return self.current

    def instruction_for(self, req: dict, last_idle: bool) -> str:
        if self.current is None:
            self.current = req.get("instruction") or HOME
        if self.future is None:
            self.sent_before = self.agent.sent
            self.future = self.pool.submit(self.agent.instruction_for, dict(req), last_idle)  # copy: the handler rewrites req
        else:
            self.skipped += 1
        try:
            out = self.future.result(timeout=self.wait)
        except self.cf.TimeoutError:
            return self.current
        except Exception as exc:              # LLM outage: keep the robot on the current instruction
            self.future, self.skipped = None, 0
            log(event="agent_error", error=repr(exc))
            return self.current
        self.future = None
        if self.skipped:
            self.total_skipped += self.skipped
            if self.agent.sent == self.sent_before and hasattr(self.agent, "chunks"):
                self.agent.chunks += self.skipped
                self.agent.since_check += self.skipped
            self.skipped = 0
        if out and (out != HOME or getattr(self.agent, "done", False)):
            self.current = out
        return self.current


def handler(ws):
    if PROGRAM:
        return program_handler(ws)
    from agent_struct import team_design_task
    from rgbd_grasp import RGBDGrasp

    agent = None
    feedback = (GraspFeedback(log, tape_rim=os.environ.get("AGENT_TAPE_GRASP_RIM", ""),
                              inline_pickup=os.environ.get("AGENT_GRASP_INLINE", "0") == "1",
                              recover_release=os.environ.get("AGENT_GRASP_RELEASE_RECOVERY") == "1")
                if GRASP_FEEDBACK and VARIANT != "direct" and not ORACLE else None)
    wait_for_plan = (VARIANT == "struct" and not ORACLE
                     and os.environ.get("AGENT_WAIT_FOR_PLAN", "0") == "1")
    trace_head_depth = os.environ.get("AGENT_HEAD_DEPTH_TRACE", "0") == "1"
    guard_rows = os.environ.get("WALLX_EXEC", "32") == "32"  # shorter horizons use RTC's original action tail
    align = None
    grounder = None
    if os.environ.get("AGENT_RGBD_ALIGN") == "1" and VARIANT == "struct" and not ORACLE:
        execute_rows = int(os.environ.get("WALLX_EXEC", "32"))
        if execute_rows < 32 and os.environ.get("WALLX_RTC", "1") != "0":
            raise ValueError("RGB-D action correction requires synchronous WALL-X inference")
        if os.environ.get("AGENT_VLM_GROUND") == "1":
            from vlm_ground import VLMGrounder
            grounder = VLMGrounder(log, os.environ.get("AGENT_MODEL", "deepseek-flash"))
        align = RGBDGrasp(
            log, execute_rows,
            hold_over_plate=os.environ.get("AGENT_RGBD_CARRY_Z") == "1",
            block_stationary_close=os.environ.get("AGENT_RGBD_BLOCK_STATIONARY_CLOSE") == "1",
            measured_pregrasp=os.environ.get("AGENT_RGBD_MEASURED_PREGRASP") == "1",
            ring_carry=os.environ.get("AGENT_RGBD_RING_CARRY") == "1",
            grounder=grounder,
            advance_open_prefix=os.environ.get("AGENT_RGBD_ADVANCE_OPEN_PREFIX") == "1",
            active_align=os.environ.get("AGENT_VLM_ACTIVE_ALIGN") == "1",
            active_depth_fallback=os.environ.get("AGENT_VLM_ACTIVE_DEPTH_FALLBACK") == "1",
            wrist_recheck=os.environ.get("AGENT_RGBD_WRIST_RECHECK") == "1",
            wrist_limit=os.environ.get("AGENT_RGBD_WRIST_LIMIT") == "1",
        )
    with (closing(grounder) if grounder is not None else nullcontext(),
          connect(BACKEND, max_size=None, compression=None, open_timeout=30) as be):
        hello = be.recv()
        ws.send(hello)
        last_idle, idle_run, n_req, prev_state, moves = False, 0, 0, None, []
        previous_feedback_instruction = None
        for raw in ws:
            req = msgpack.unpackb(raw, object_hook=msgpack_numpy.decode)
            if (req.get("instruction") or "") == "conformance check":
                be.send(raw)
                ws.send(be.recv())
                continue
            task = req.get("instruction") or ""
            structured_task = VARIANT != "direct" and not ORACLE and team_design_task(task)
            if agent is None:
                agent = make_agent(task)
                if BACKGROUND and VARIANT != "direct" and not ORACLE:
                    agent = Background(agent)
                    log(event="background", fast_wait=FAST_WAIT, calm=CALM, confirm=CONFIRM, patience=PATIENCE)
            if TRACE_EVERY > 0 and n_req % TRACE_EVERY == 0 and req.get("views"):
                try:
                    getattr(agent, "agent", agent)._save(req["views"], f"trace_{n_req:04d}")
                except Exception as exc:
                    log(event="trace_error", request=n_req, error=repr(exc))
            if trace_head_depth and n_req in (3, 12, 24):
                state = req.get("state") or {}
                head = (req.get("views") or {}).get("camera_front")
                if head and "head_height_m" in state:
                    try:
                        depth_fields = {k: v for k, v in state.items() if k.startswith("head_") or k.endswith("_head_tip_w")}
                        np.savez_compressed(os.path.join(state_dir(), f"head_depth_{n_req:04d}.npz"),
                                            rgb_jpeg_b64=head, **depth_fields)
                    except (ValueError, OSError) as exc:
                        log(event="trace_error", request=n_req, error=repr(exc))
            prev = agent.sent
            try:
                req["instruction"] = agent.instruction_for(req, last_idle)
            except Exception as exc:          # LLM outage: keep the robot safe and the episode alive
                log(event="agent_error", error=repr(exc))
                req["instruction"] = agent.sent or HOME
            grasp_task = supported_task(task)
            grip_active = (feedback is not None and align is None
                           and (VARIANT == "struct" or structured_task) and grasp_task)
            if grip_active or wait_for_plan or structured_task:
                prev = previous_feedback_instruction
                decision = getattr(agent, "agent", agent)
                pending = (decision.task is None or decision.warmup > 0
                           or isinstance(agent, Background) and agent.future is not None and decision.sent is None)
                if req["instruction"] == task and (pending or structured_task):
                    if n_req == 0:
                        log(event="wait_for_plan", variant=VARIANT, grasp_feedback=grip_active)
                    req["instruction"] = "conformance check"
                elif grip_active:
                    req["instruction"] = feedback.instruction_for(req["instruction"], req)
                previous_feedback_instruction = req["instruction"]
            if align is not None:
                decision = getattr(agent, "agent", agent)
                req["instruction"] = align.instruction_for(req["instruction"], req, getattr(decision, "demo", ""))
            if req["instruction"] != prev:
                idle_run, last_idle = 0, False
            be.send(msgpack.packb(req, default=msgpack_numpy.encode))
            out = be.recv()
            if grip_active and guard_rows and req["instruction"] != "conformance check":
                actions = msgpack.unpackb(out, object_hook=msgpack_numpy.decode)
                guarded = feedback.guard_sim_actions(actions)
                if guarded is not actions:
                    out = msgpack.packb(guarded, default=msgpack_numpy.encode)
            if align is not None and align.target:
                actions = msgpack.unpackb(out, object_hook=msgpack_numpy.decode)
                guarded = align.guard(actions)
                if guarded is not actions:
                    out = msgpack.packb(guarded, default=msgpack_numpy.encode)
            # "idle" = commands unchanged for IDLE_CHUNKS chunks in a row (short dwells inside a motion don't count)
            m = motion(prev_state, req.get("state")) if prev_state is not None else None
            prev_state = {k: np.asarray((req.get("state") or {}).get(k, []), float).copy() for k in ("follow1_pos", "follow2_pos")}
            if m is not None:
                moves.append(m)
                still = m[0] < STILL_POS and m[1] < STILL_GRIP
            if IDLE_SOURCE == "command" or m is None:
                still = idle(msgpack.unpackb(out, object_hook=msgpack_numpy.decode))
            idle_run = idle_run + 1 if still else 0
            last_idle = idle_run >= IDLE_CHUNKS
            getattr(agent, "agent", agent).idle_run = idle_run
            ws.send(out)
            n_req += 1
            if isinstance(agent, Background) and n_req % 50 == 0:   # the sim drops the socket at the end: log as we go
                log(event="background_done", requests=n_req, requests_while_thinking=agent.total_skipped)
            if n_req % 50 == 0 and moves:                            # measured motion per request, for calibration
                dp = np.array([x[0] for x in moves]); dg = np.array([x[1] for x in moves])
                log(event="motion_stats", requests=n_req, pos_mm_p10=round(float(np.percentile(dp, 10)) * 1000, 2),
                    pos_mm_p50=round(float(np.median(dp)) * 1000, 2), grip_p50=round(float(np.median(dg)), 3),
                    still_share=round(float(np.mean((dp < STILL_POS) & (dg < STILL_GRIP))), 2))
                moves = []
        if isinstance(agent, Background):
            log(event="background_done", requests_while_thinking=agent.total_skipped)


if __name__ == "__main__":
    os.makedirs(STATE_DIR, exist_ok=True)
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8002
    with serve(handler, "127.0.0.1", port, max_size=None, compression=None) as s:
        s.serve_forever()

"""Supervisor agent (AGENT_VARIANT=super): the redesign after comparing variants on real WALLX (2026-11-24).

Lessons it is built on (see 框架学习与改进计划.md, 进度汇报_2026-11-24.md):
* WALLX works best with whole, plain commands ("put the red tape roll into the brown box"); fine-grained
  pick / place / hand-over steps made it fail (base 4/30 vs whole commands 14-20/30). So the agent does not
  decompose motions: it UNDERSTANDS the task (card order, targets, distractors) and writes the fewest commands.
* Interrupting WALLX's own re-grasp hurts (round 2). The monitor separates "progressing" (incl. a miss followed by
  a new attempt) from "stuck" / "failed" (Agentic Robot), and only stuck / failed / disturbed trigger anything.
* Recovery is tiered and local first (RoboClaw, MALLVi): resend the same command -> DeepSeek rewrites the command
  (more explicit object, simpler goal) -> re-read the scene and re-plan what is left.
* Every command has a done_when check (RoboClaw success_check); the final check covers the goal state and the
  objects that must stay untouched. Two images per check: head at command start + now (change, not snapshot).
* No home motions at all (on site only WebUI may home): behaves in the sim exactly as it would on the robot.
The LLM is DeepSeek (same client as agent_proxy).
"""
from __future__ import annotations

import json
import os
import time

import agent_proxy as ap
import prompts
from card import read_card
from deepseek import image_part

ROBOT = prompts.ROBOT[:prompts.ROBOT.index("Moving an object across")].rstrip() + \
    "\nWALLX decides which arm to use and passes objects between its hands by itself when needed."

UNDERSTAND = f"""You are the task-understanding module of a robot agent.
{ROBOT}

WALLX was trained on whole, plain English commands such as "put the spoon into the bowl" and performs the whole
pick-and-place by itself. It does badly with fine-grained steps (pick up / place / hand over / move arm).
Turn the task into the FEWEST WALLX commands that achieve it:
- If the task is one simple move WALLX can do as stated, use ONE command (a plain rewording of the task is fine).
- If the task has an order (from a colour card or the text), several objects, or similar-looking distractors, write
  one command per object in the required order, naming each object unambiguously (colour + type, and where it lies
  if two look alike) and its destination, e.g. "put the red tape roll into the brown box",
  "put the red cube onto the pink plate", "stack the yellow cube on top of the red cube".
- A colour card: read its bars top to bottom (unless the task says otherwise); objects whose colour is not on the
  card must not be used.
- Never mention arms, never split one move into several, never add "return home".
- Everything the task does not require (distractors) stays untouched: list it in "do_not_touch".
For every command give "done_when": what the head camera shows once it is done.
Reply JSON only:
{{"card_order": [..] or null, "scene": "<one sentence>", "do_not_touch": ["..."],
  "goal_state": "<the final scene in one sentence>",
  "steps": [{{"instruction": "...", "done_when": "..."}}]}}"""

MONITOR = """You are the execution monitor of a robot agent. WALLX (a vision-language-action policy) is executing one
command. You get the head camera image from when this command started, the current head and wrist camera images,
and the arm sensors. Classify the current state:
- "done": the command's done_when is clearly met in the current head image.
- "progressing": WALLX is still working on it - approaching, grasping, carrying, or trying again after a miss.
  Such policies often miss once and re-grasp by themselves: a gripper that closed empty is NOT a failure while the
  arm keeps moving towards the object.
- "stuck": no progress: the arms are idle (see the sensors) or keep repeating the same motion without effect, and
  the command is not done.
- "failed": something WALLX will not fix by itself: the object fell off the table or out of reach, something was
  knocked over, or WALLX is handling the wrong object (e.g. one that must stay untouched).
- "disturbed": compared with the start image, a person changed the scene (objects moved, swapped, removed or put
  back) in a way that affects the task.
A false "done" ends the task early and loses everything, a missed "done" only costs a few seconds: say done only when you are sure. The head camera looks down at an angle, so an object just behind or beside another can look stacked or "on" it: count X as on / stacked on Y only if X clearly rests on top (check the wrist views too); side by side, touching, or on the rim is not done.
Reply JSON only: {"status": "done|progressing|stuck|failed|disturbed", "seen": "<one sentence>", "reason": "<one sentence>"}"""

REPHRASE = f"""You help a robot agent whose command was not achieved by WALLX.
{ROBOT}
WALLX understands whole, plain English commands (e.g. "put the red cube onto the pink plate"). Write ONE alternative
command for the same goal that may work better: describe the object more explicitly (colour, shape, where it lies:
left / right / near / far / next to what), or, if the object was never grasped at all, a simpler goal such as
"pick up the red tape roll". Never mention arms or returning home.
Reply JSON only: {{"instruction": "...", "done_when": "...", "why": "<one sentence>"}}"""

FINAL = """You check whether a robot finished its task. You see the head and wrist camera images now.
A false "done" ends the task early and loses everything, a missed "done" only costs a few seconds: say done only when you are sure. The head camera looks down at an angle, so an object just behind or beside another can look stacked or "on" it: count X as on / stacked on Y only if X clearly rests on top (check the wrist views too); side by side, touching, or on the rim is not done.
Reply JSON only: {"complete": true|false, "seen": "<one sentence>", "missing": "<what is still not done, or empty>"}"""


class SuperAgent(ap.Agent):
    def __init__(self):
        super().__init__()
        self.do_not_touch: list = []
        self.goal_state = ""
        self.card = None
        self.replans = 0
        self.done_run = 0

    # ---------------------------------------------------------------- LLM roles
    def understand(self, views: dict, remaining_for: str | None = None):
        task = ap.hide_order(self.task) if ap.HIDE_ORDER else self.task
        if ap.CALM and not remaining_for and "card" not in task.lower():
            # do no harm: start exactly like direct (the whole task text, which WALLX does best); split it into
            # per-object commands only when a re-plan is needed. Tasks with a colour card still need reading.
            self.steps = [{"instruction": task, "done_when": f"The whole task is done: {task}", "arm": "both", "code": "-"}]
            self.goal_state = task
            self.i, self.chunks, self.since_check, self.attempt = 0, 0, 0, 0
            self._save(views, "plan")
            ap.log(event="plan", variant="super", steps=[task], reason="whole task first (calm)")
            return
        if self.card is None and "card" in task.lower() and views.get("camera_front"):
            try:
                self.card = read_card(self.llm, views["camera_front"], os.path.join(ap.STATE_DIR, "frames", "card_crop.jpg"))
            except Exception as exc:
                self.card = {"found": False, "error": repr(exc)}
            ap.log(event="card", **self.card)
        text = f"Task: {task}\n"
        if self.card and self.card.get("found") and self.card.get("bars"):
            text += (f"Colour card read from a zoomed crop (reliable): bars top to bottom = {self.card['bars']}. "
                     "Trust the task text / the scene if they disagree.\n")
        if remaining_for:
            done = [h["step"] for h in self.history if h.get("result") == "done"]
            text += (f"Commands already done: {json.dumps(done)}\nWhy we re-plan: {remaining_for}\n"
                     "Plan ONLY what is still missing in the scene as it is NOW (things may have moved).\n")
            which = ("camera_front", "camera_left", "camera_right")
        else:
            which = ("camera_front",)
        text += "Current images:"
        out = self.llm.ask_json(UNDERSTAND, [{"type": "text", "text": text}] + self._views(views, which), max_tokens=3000)
        steps = [{"instruction": s["instruction"].strip(), "done_when": s.get("done_when", ""), "arm": "both"}
                 for s in out.get("steps", []) if isinstance(s, dict) and str(s.get("instruction", "")).strip()]
        if not steps:
            steps = [{"instruction": task, "done_when": f"The task is done: {task}", "arm": "both"}]
        self.steps = steps
        self.do_not_touch = out.get("do_not_touch") or self.do_not_touch
        self.goal_state = out.get("goal_state") or self.goal_state or task
        self.i, self.chunks, self.since_check, self.attempt = 0, 0, 0, 0
        self._save(views, "plan" if not remaining_for else f"replan{self.replans}")
        ap.log(event="plan" if not remaining_for else "recover", variant="super", card_order=out.get("card_order"),
               scene=out.get("scene"), do_not_touch=self.do_not_touch, goal_state=self.goal_state,
               steps=[s["instruction"] for s in steps], reason=remaining_for)

    def monitor(self, views: dict, arms_idle: bool) -> dict:
        step = self.steps[self.i]
        pp = ap.proprio(self.state)
        text = (f"Task: {self.task}\nCommand being executed: {step['instruction']}\nIt is done when: {step['done_when']}\n"
                f"Must stay untouched: {json.dumps(self.do_not_touch)}\n"
                f"Chunks since the command started (1 chunk ~ 1 s): {self.chunks}; arms idle now: {arms_idle}\n"
                "Arm sensors (height of the gripper base above the table, forward offset from the start pose, opening "
                f"0 = closed .. 1 = open): {json.dumps(pp)}")
        content = [{"type": "text", "text": text}]
        if self.step_start_head:
            content += [{"type": "text", "text": "[head camera when this command started]"}, image_part(self.step_start_head)]
        content += [{"type": "text", "text": "Current images:"}] + self._views(views, ("camera_front", "camera_left", "camera_right"))
        out = self.llm.ask_json(MONITOR, content, max_tokens=1500)
        out["status"] = str(out.get("status", "progressing")).lower()
        self._save(views, f"s{self.i}_{out['status']}")
        ap.log(event="verify", step=self.i, instruction=step["instruction"], chunk=self.chunks, idle=arms_idle, proprio=pp, **out)
        return out

    def rephrase(self, views: dict, why: str):
        step = self.steps[self.i]
        text = (f"Task: {self.task}\nCommand that WALLX did not achieve ({step.get('_tries', 1)} attempts): "
                f"{step['instruction']}\nWhat the monitor saw: {why}\nCurrent images:")
        out = self.llm.ask_json(REPHRASE, [{"type": "text", "text": text}] + self._views(views, ("camera_front", "camera_left", "camera_right")), max_tokens=1500)
        new = str(out.get("instruction", "")).strip()
        if new:
            ap.log(event="recover", kind="rephrase", old=step["instruction"], new=new, why=out.get("why"))
            step["instruction"] = new
            step["done_when"] = out.get("done_when") or step["done_when"]

    def final(self, views: dict) -> dict:
        text = (f"Task: {self.task}\nGoal state: {self.goal_state}\nMust stay untouched: {json.dumps(self.do_not_touch)}\n"
                "Is the task complete? Current images:")
        out = self.llm.ask_json(FINAL, [{"type": "text", "text": text}] + self._views(views, ("camera_front", "camera_left", "camera_right")), max_tokens=1500)
        out["complete"] = bool(out.get("complete"))
        self._save(views, "final_" + ("ok" if out["complete"] else "missing"))
        ap.log(event="final_check", **out)
        return out

    # ---------------------------------------------------------------- decisions
    def _finish(self, views: dict) -> bool:
        f = self.final(views)
        if f["complete"] or self.recoveries >= ap.MAX_RECOVERIES:
            self.done = True
            if ap.DONE_FILE:
                with open(ap.DONE_FILE, "w") as fh:
                    fh.write(json.dumps({"complete": f["complete"], "t": time.time()}))
            ap.log(event="plan_complete", complete=f["complete"], llm_calls=self.llm.calls,
                   llm_seconds=round(self.llm.seconds, 1), wall=round(time.time() - self.t0, 1), recoveries=self.recoveries)
            return True
        self.recoveries += 1
        self.replans += 1
        self.understand(views, remaining_for="final check: " + str(f.get("missing") or f.get("seen")))
        return False

    def _trouble(self, views: dict, kind: str, why: str):
        """stuck / failed / disturbed -> tiered recovery."""
        step = self.steps[self.i]
        self.history.append({"step": step["instruction"], "result": kind, "reason": why})
        self.recoveries += 1
        if self.recoveries > ap.MAX_RECOVERIES:
            return
        if kind == "stuck" and step.get("_tries", 0) < 1:
            step["_tries"] = step.get("_tries", 0) + 1
            ap.log(event="local_retry", step=self.i, instruction=step["instruction"], attempt=step["_tries"], reason=why)
        elif kind == "stuck" and step.get("_tries", 0) < 2:
            step["_tries"] = step.get("_tries", 0) + 1
            self.rephrase(views, why)
        else:                     # failed / disturbed / still stuck: look at the scene again and re-plan the rest
            self.replans += 1
            self.understand(views, remaining_for=f"{kind}: {why}")
        self.chunks, self.since_check, self.idle_checks = 0, 0, 0
        self.sent = None          # forces a fresh "send" (new start image for the next checks)

    def instruction_for(self, req: dict, last_idle: bool) -> str:
        self.n_req += 1
        views = req.get("views") or {}
        self.state = req.get("state")
        if self.task is None:
            self.task = req.get("instruction") or ""
            self.warmup = ap.WARMUP_CHUNKS
            os.makedirs(os.path.join(ap.STATE_DIR, "frames"), exist_ok=True)
            ap.log(event="episode", task=self.task, variant="super")
        if self.warmup > 0:
            self.warmup -= 1
            if self.warmup > 0:
                return ap.HOME               # sim only: the head is still tilting down (bridge just holds)
            self.understand(views)
        if self.done:
            return ap.HOME
        self.chunks += 1
        self.since_check += 1
        budget = self.budget()
        due = self.chunks > ap.MIN_CHUNKS and (self.since_check >= ap.VERIFY_EVERY or
                                               (last_idle and self.since_check >= 2) or self.chunks >= budget)
        if due:
            self.since_check = 0
            v = self.monitor(views, last_idle)
            s = v["status"]
            # CALM: one bad look is not enough (WALLX pulls back between grasp attempts); act on CONFIRM in a row
            self.bad_run = self.bad_run + 1 if s in ("stuck", "failed", "disturbed") else 0
            self.done_run = self.done_run + 1 if s == "done" else 0
            if s == "done" and self.done_run < ap.CONFIRM:
                ap.log(event="done_unconfirmed", step=self.i, run=self.done_run)   # look again before stopping
                self.since_check = max(0, ap.VERIFY_EVERY - 3)
            elif s == "done":
                self.done_run = 0
                self.history.append({"step": self.steps[self.i]["instruction"], "result": "done"})
                self.i += 1
                self.chunks, self.idle_checks, self.bad_run = 0, 0, 0
                if self.i >= len(self.steps) and self._finish(views):
                    return ap.HOME
            elif s in ("failed", "disturbed") and self.bad_run >= ap.CONFIRM:
                self.bad_run = 0
                self._trouble(views, s, v.get("reason") or v.get("seen") or s)
            elif (s == "stuck" and self.bad_run >= ap.CONFIRM) or self.chunks >= budget:
                self.bad_run = 0
                self._trouble(views, "stuck", v.get("reason") or "no progress within the step budget")
            if self.recoveries > ap.MAX_RECOVERIES and not self.done:
                ap.log(event="give_up", recoveries=self.recoveries)
                self._finish(views)          # recoveries exhausted -> final check, then done either way
        if self.done:
            return ap.HOME
        if self.i >= len(self.steps):
            if self._finish(views):
                return ap.HOME
        instr = self.steps[self.i]["instruction"]
        if instr != self.sent:
            ap.log(event="send", step=self.i, instruction=instr, proprio=ap.proprio(self.state))
            self.step_start_head = views.get("camera_front")
        self.sent = instr
        return instr

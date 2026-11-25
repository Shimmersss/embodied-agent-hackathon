"""Structured agent (AGENT_VARIANT=struct), round 6 (2026-11-24), for D1 (tape rolls -> box) and D3 (cube tower).

Built on what rounds 1-5 showed:
* WALLX only does well with short, plain commands; GPT's long "precise" wording failed (round 5, d1c3 0/0).
  -> the LLM never writes text for WALLX: code renders every command from a few templates per Demo.
* Binary checks are what vision LLMs do best (benchmark: ~95 %), open descriptions mislead (a side-by-side pair
  read as a stack). -> every check is a fixed list of yes/no questions built by code.
* B-board case 5 disturbs finished work (rolls swapped, the top cube put back on the table) and case 6 adds
  look-alike objects (orange roll / cube, colours not on the card). -> a progress ledger re-checks every finished
  object at every check and reopens it when it is gone; excluded objects are watched and undone by a corrective
  command. Rolls are named by colour, so swapped positions need no special handling.
* Act only on two equal answers in a row (rounds 4-5), think in the background (agent_proxy.Background), no home
  motions (on site only WebUI may home).

The case structure is fixed by the rules (same case types on the B board), so the agent is specialised per Demo;
positions, colours, counts and orders are never assumed: they come from the card and the camera.
Other Demos fall back to the super agent.
"""
from __future__ import annotations

import json
import os
import re
import time

import agent_proxy as ap
from agent_super import SuperAgent
from card import read_card

ITEM_PATIENCE = int(os.environ.get("AGENT_ITEM_PATIENCE", "90"))   # chunks per wording before trying another way
# v1.1 (2026-11-25, after the first runs): the words the agent says for a colour. In super's good D1 runs DeepSeek
# said "ochre" / "earth yellow" / "light purple"; struct's plain "yellow" / "purple" never got a roll in (d1c3, d1b3).
# "earth-yellow" is the organiser's name (土黄) for that roll.
WORDS = {"d1": {"yellow": "earth-yellow", "purple": "light purple"}, "d3": {}}

CAUTION = ('A wrong "yes" makes the robot skip work, a wrong "no" only costs a few seconds: answer yes only when you '
           'are sure. The head camera looks down at an angle, so objects behind or beside each other can look stacked '
           'or "in" something: use the wrist views too. Held in a gripper or lying on the rim does not count as in / on.')

# What each colour word means for the real props (real-photo test 2026-11-25: DeepSeek called the pale beige
# earth-yellow roll "orange" -> the agent would have excluded it as the orange look-alike).
HINTS = {
    "d1": ("red = the magenta / rose-red roll; black; yellow = the PALE beige / cream / sand-coloured (earth-yellow) "
           "roll; purple = violet; orange = only a saturated, vivid orange roll (like a traffic cone). A pale beige or "
           "peach roll is yellow, not orange."),
    "d3": ("red; yellow; green = lime green; blue = light blue / cyan; orange = only a saturated orange cube that is "
           "clearly not red."),
}

DEMOS = {
    "d1": {"obj": "tape roll", "colours": ["red", "black", "yellow", "purple", "orange"], "target": "the brown box",
           "place": ["put the {c} tape roll into the brown box", "pick up the {c} tape roll and put it in the brown box",
                     "put the {c} tape roll in the box"],
           "done_q": "Is the {c} tape roll lying inside the brown box now (released, not held by a gripper)?",
           "wrong_in_q": "Is a {c} tape roll inside the brown box?",
           "undo_in": "take the {c} tape roll out of the brown box and put it on the table",
           "clear_top": "take the {top} tape roll off the {c} tape roll and put it on the table"},
    "d3": {"obj": "cube", "colours": ["red", "yellow", "green", "blue", "orange"], "target": "the pink plate",
           "place0": ["put the {c} cube onto the pink plate", "place the {c} cube on the pink plate"],
           "place": ["stack the {c} cube on top of the {p} cube", "put the {c} cube on top of the {p} cube"],
           "done_q0": "Is the {c} cube resting on the pink plate as the bottom cube of the tower?",
           "done_q": "Is the {c} cube resting directly on top of the {p} cube (stacked and touching, not beside it)?",
           "wrong_in_q": "Is a {c} cube on the pink plate or on the tower?",
           "undo_in": "take the {c} cube off the pink plate and put it on the table",
           "clear_top": "take the {top} cube off the {c} cube and put it on the table"},
}

# words a card reader / LLM may use -> the canonical colour of each Demo (order matters: orange before red/yellow)
SYNONYMS = {
    "d1": [("orange", "orange"), ("black", "black"), ("dark grey", "black"), ("purple", "purple"), ("violet", "purple"),
           ("lavender", "purple"), ("lilac", "purple"), ("ochre", "yellow"), ("earth", "yellow"), ("beige", "yellow"),
           ("tan", "yellow"), ("straw", "yellow"), ("khaki", "yellow"), ("mustard", "yellow"), ("cream", "yellow"),
           ("yellow", "yellow"), ("red", "red"), ("pink", "red"), ("crimson", "red"), ("magenta", "red")],
    "d3": [("orange", "orange"), ("yellow", "yellow"), ("green", "green"), ("lime", "green"), ("blue", "blue"),
           ("cyan", "blue"), ("sky", "blue"), ("azure", "blue"), ("red", "red"), ("crimson", "red"), ("pink", "red")],
}

PARSE = """You turn a table-top robot task into a checklist. Reply with JSON only.
You get the task, the colour card read from a zoomed crop (if the task has one) and the head camera image.
Use ONLY these colour words: {colours}.
What they look like: {hints}
- "items": the colours of the {obj}s to handle, in the order the task requires (card order if the task refers to the
  card; for a tower the first item is the bottom cube). Only {obj}s the task asks for.
- "exclude": colours of {obj}s on the table that must NOT be moved or used (e.g. "do not move the other rolls",
  colours not on the card, look-alikes).
- "present": colours of all {obj}s you see on the table now.
- "stacked": pairs [top, bottom] where one {obj} lies on another, else [].
Reply {{"items": [..], "exclude": [..], "present": [..], "stacked": [[top, bottom], ..], "notes": "<one sentence>"}}"""

CHECK = """You inspect a table-top robot scene and answer yes / no questions about it. Reply with JSON only.
You get the head camera image (looking down at the table from behind the arms; image left = robot's left) and the
left and right wrist camera images (each looking along its gripper).
""" + CAUTION + """
Reply {"answers": {"<question id>": true|false, ...}, "on_top": {"<colour>": "<colour of what lies on it>" or "none"},
"in_target": ["<colour of every object lying inside the target now, one entry per object>"], "seen": "<one sentence>"}"""


def demo_of(task: str) -> str | None:
    low = task.lower()
    if "tape" in low and "box" in low:
        return "d1"
    if "cube" in low and ("stack" in low or "plate" in low or "tower" in low):
        return "d3"
    return None


def norm(demo: str, word: str) -> str | None:
    w = str(word).lower()
    for k, c in SYNONYMS[demo]:
        if k in w:
            return c
    return None


class StructAgent(SuperAgent):
    """Falls back to SuperAgent (all its methods) when the task is not D1 / D3."""

    def __init__(self):
        super().__init__()
        self.demo = None
        self.items: list[dict] = []      # {"c": colour, "status": todo|done, "tries": n, "since": chunk, "alt": k}
        self.exclude: list[str] = []
        self.k = 0                       # index of the current item
        self.runs: dict[str, int] = {}   # consecutive equal answers per key
        self.fix = None                  # active corrective command
        self.fix_kind = None             # "exclude" (look-alike held / put in), "clear" (object covered), "order"
        self.fix_colour = None           # the roll a "put it back" correction is about
        self.ordered = True              # task requires an order (card / "order" in the text): never break it
        self.checked_demo = False
        self.checks = 0

    # ------------------------------------------------------------------ helpers
    def _d(self):
        return DEMOS[self.demo]

    def w(self, c: str | None) -> str | None:
        """The word said for a colour (commands and questions)."""
        return WORDS.get(self.demo, {}).get(c, c) if c else c

    def _streak(self, key: str, cond: bool) -> int:
        self.runs[key] = self.runs.get(key, 0) + 1 if cond else 0
        return self.runs[key]

    def _below(self, i: int) -> str | None:
        return self.items[i - 1]["c"] if i > 0 else None

    def command(self) -> str:
        if self.fix:
            return self.fix
        d, it = self._d(), self.items[self.k]
        if self.demo == "d3":
            tpl = d["place0"] if self.k == 0 else d["place"]
            return tpl[it["alt"] % len(tpl)].format(c=self.w(it["c"]), p=self.w(self._below(self.k)))
        return d["place"][it["alt"] % len(d["place"])].format(c=self.w(it["c"]))

    def _done_question(self, i: int) -> str:
        d, c = self._d(), self.w(self.items[i]["c"])
        if self.demo == "d3":
            return (d["done_q0"] if i == 0 else d["done_q"]).format(c=c, p=self.w(self._below(i)))
        return d["done_q"].format(c=c)

    # ------------------------------------------------------------------ LLM roles
    def parse(self, views: dict):
        d = self._d()
        card = None
        if "card" in self.task.lower() and views.get("camera_front"):
            try:
                card = read_card(self.llm, views["camera_front"], os.path.join(ap.STATE_DIR, "frames", "card_crop.jpg"))
            except Exception as exc:
                card = {"found": False, "error": repr(exc)}
            ap.log(event="card", **card)
        bars = [norm(self.demo, b) for b in (card or {}).get("bars", [])] if card and card.get("found") else []
        text = f"Task: {self.task}\n"
        if bars:
            text += f"Colour card, top to bottom (read from a zoomed crop, reliable): {bars}\n"
        text += "Head camera image:"
        out = self.llm.ask_json(PARSE.format(colours=", ".join(d["colours"]), obj=d["obj"], hints=HINTS[self.demo]),
                                [{"type": "text", "text": text}] + self._views(views, ("camera_front",)), max_tokens=3000)
        items = [c for c in (norm(self.demo, x) for x in out.get("items", [])) if c]
        present = [c for c in (norm(self.demo, x) for x in out.get("present", [])) if c]
        exclude = [c for c in (norm(self.demo, x) for x in out.get("exclude", [])) if c]
        if bars and "card" in self.task.lower():          # the card decides the order; code checks the LLM
            if items != [b for b in bars if b]:
                ap.log(event="parse_fix", llm_items=items, card=bars)
            items = [b for b in bars if b]
            exclude = sorted(set(exclude) | (set(present) - set(items)))
        seen, uniq = set(), []
        for c in items:
            if c not in seen:
                seen.add(c)
                uniq.append(c)
        self.items = [{"c": c, "status": "todo", "tries": 0, "since": 0, "alt": 0} for c in uniq]
        self.ordered = self.demo == "d3" or bool(bars) or "order" in self.task.lower()
        self.exclude = [c for c in dict.fromkeys(exclude) if c not in seen]
        self.k = 0
        self._save(views, "plan")
        ap.log(event="plan", variant="struct", demo=self.demo, items=uniq, exclude=self.exclude, present=present,
               stacked=out.get("stacked"), notes=out.get("notes"), card=bars)

    def check(self, views: dict, final: bool = False) -> dict:
        d = self._d()
        qs = {}
        if not final and self.k < len(self.items):
            qs["cur"] = self._done_question(self.k)
            qs["free"] = f"Is the {self.w(self.items[self.k]['c'])} {d['obj']} free to grasp (nothing lying on top of it)?"
            if self.demo == "d1":          # WALLX sometimes takes a roll that comes later: see _apply 3b
                for j in range(self.k + 1, len(self.items)):
                    if self.items[j]["status"] == "todo":
                        qs[f"holds{j}"] = f"Is a gripper holding the {self.w(self.items[j]['c'])} tape roll?"
        for i, it in enumerate(self.items):
            if it["status"] == "done":
                qs[f"keep{i}"] = self._done_question(i)
        for c in self.exclude:
            qs[f"held_{c}"] = f"Is a gripper holding a {self.w(c)} {d['obj']}?"
            qs[f"in_{c}"] = d["wrong_in_q"].format(c=self.w(c))
        text = (f"Task: {self.task}\nColour names: {HINTS[self.demo]}\nQuestions:\n" +
                "\n".join(f"- {k}: {q}" for k, q in qs.items()) +
                "\nAlso fill \"on_top\" for the current object if something lies on it, and \"in_target\": the colour "
                f"of every {d['obj']} lying inside {d['target']} now (an empty list if none).\nCurrent images:")
        t0 = self.llm.seconds
        out = self.llm.ask_json(CHECK, [{"type": "text", "text": text}] +
                                self._views(views, ("camera_front", "camera_left", "camera_right")), max_tokens=1500)
        ans = {k: bool((out.get("answers") or {}).get(k)) for k in qs}
        in_target = [c for c in (norm(self.demo, x) for x in (out.get("in_target") or []) if isinstance(x, str)) if c]
        self.checks += 1
        self._save(views, f"c{self.checks}_k{self.k}")
        ap.log(event="verify", kind="struct", item=self.k, chunk=self.chunks, answers=ans, on_top=out.get("on_top"),
               in_target=in_target, seen=out.get("seen"), questions=qs, llm_s=round(self.llm.seconds - t0, 1))
        return {"answers": ans, "on_top": out.get("on_top") or {}, "in_target": in_target, "seen": out.get("seen", "")}

    # ------------------------------------------------------------------ decisions
    def _apply(self, views: dict, r: dict):
        d, a = self._d(), r["answers"]
        # 1. a look-alike / excluded object is being handled or was put in: undo it first
        fix = None
        for c in self.exclude:
            s_in = self._streak(f"in_{c}", a.get(f"in_{c}", False))
            s_held = self._streak(f"held_{c}", a.get(f"held_{c}", False))
            if fix is None and s_in >= ap.CONFIRM:
                fix = d["undo_in"].format(c=self.w(c))
            elif fix is None and s_held >= ap.CONFIRM:
                fix = f"put the {self.w(c)} {d['obj']} back on the table"
        # 1b. D1: a roll in the box that the ledger does not expect (a look-alike the model calls by another colour,
        #     or a later roll put in out of order): take it out. The current roll may be on its way in, so it is
        #     never "extra". Robust to colour-naming slips: it only needs "one roll too many".
        if fix is None and self.demo == "d1":
            expected = {x["c"] for x in self.items if x["status"] == "done"}
            if self.k < len(self.items):
                expected.add(self.items[self.k]["c"])
            extra = [c for c in r.get("in_target", []) if c not in expected]
            if self._streak("extra", bool(extra)) >= ap.CONFIRM:
                fix = d["undo_in"].format(c=self.w(extra[0]))
        if fix:
            if fix != self.fix:
                ap.log(event="corrective", command=fix, previous=self.fix, reason="excluded / unexpected object in the target")
                self.fix, self.fix_kind = fix, "exclude"
                self.chunks = 0
            return
        # 2. finished work that is gone (referee took the top cube off, a roll was pulled out): reopen it
        for i, it in enumerate(self.items):
            if it["status"] == "done" and self._streak(f"keep{i}", not a.get(f"keep{i}", True)) >= ap.CONFIRM:
                reopen = range(i, len(self.items)) if self.demo == "d3" else [i]
                for j in reopen:
                    self.items[j]["status"] = "todo"
                    self.runs.pop(f"keep{j}", None)
                ap.log(event="reopen", item=i, colour=it["c"], reopened=[self.items[j]["c"] for j in reopen])
                self.k = min(self.k, i) if self.demo == "d3" else self.k
                self.history.append({"step": it["c"], "result": "disturbed"})
                self.chunks = 0
                break
        if self.fix or self.k >= len(self.items):
            return
        # 3. the current object is placed: next one
        it = self.items[self.k]
        if self._streak("cur", a.get("cur", False)) >= ap.CONFIRM:
            it["status"] = "done"
            self.runs.pop("cur", None)
            self.history.append({"step": it["c"], "result": "done"})
            ap.log(event="item_done", item=self.k, colour=it["c"], chunks=self.chunks)
            self._next()
            return
        # 3b. D1: WALLX picked up a roll that comes later. Ordered task (the card / the text sets the order): it must go
        #     back on the table first, the order is never broken. No order required: let WALLX finish that roll.
        for j in range(self.k + 1, len(self.items)):
            if self._streak(f"holds{j}", a.get(f"holds{j}", False)) >= ap.CONFIRM and self.items[j]["status"] == "todo":
                if self.ordered:
                    self.fix_colour = self.items[j]["c"]
                    self.fix, self.fix_kind = f"put the {self.w(self.fix_colour)} tape roll back on the table", "order"
                    ap.log(event="corrective", command=self.fix, reason="later roll taken out of order")
                    for key in [x for x in self.runs if x.startswith("holds")]:
                        self.runs.pop(key)
                    self.chunks = 0
                    return
                ap.log(event="follow_held", was=it["c"], now=self.items[j]["c"])
                self.items.insert(self.k, self.items.pop(j))
                for key in [x for x in self.runs if x.startswith("holds")]:
                    self.runs.pop(key)
                self.items[self.k]["since"] = 0
                self.chunks = 0
                return
        # 4. no progress for a while: clear what lies on it, then another wording, then (D1 only) come back later
        if self.chunks >= ITEM_PATIENCE * (1 + it["tries"]):
            it["tries"] += 1
            top = norm(self.demo, (r["on_top"] or {}).get(it["c"], "none") or "none")
            if not a.get("free", True) and top and top != it["c"]:
                self.fix, self.fix_kind = d["clear_top"].format(top=self.w(top), c=self.w(it["c"])), "clear"
                ap.log(event="corrective", command=self.fix, reason="covered")
            elif it["tries"] <= 2:
                it["alt"] += 1
                ap.log(event="rephrase", item=self.k, command=self.command())
            elif self.demo == "d1" and not self.ordered and any(x["status"] == "todo" for j, x in enumerate(self.items) if j != self.k):
                ap.log(event="skip", item=self.k, colour=it["c"])          # no order required: do the others first
                self.items.append(self.items.pop(self.k))
                self._next()
            else:
                it["alt"] += 1
                ap.log(event="rephrase", item=self.k, command=self.command())
            self.recoveries += 1

    def _next(self):
        self.k = next((i for i, x in enumerate(self.items) if x["status"] == "todo"), len(self.items))
        self.chunks, self.since_check = 0, 0
        if self.k < len(self.items):
            self.items[self.k]["since"] = 0

    def _clear_fix(self, r: dict):
        """A corrective command ends when its object is no longer held / in the target (or a covered item is free)."""
        a = r["answers"]
        if self.fix_kind == "clear":
            if a.get("free", False) or self.chunks >= ITEM_PATIENCE:
                ap.log(event="corrective_done", reason="free" if a.get("free") else "gave up clearing")
                self.fix = self.fix_kind = None
                self.chunks = 0
        elif self.fix_kind == "order":
            j = next((i for i, x in enumerate(self.items) if x["c"] == self.fix_colour), None)
            if j is None or not a.get(f"holds{j}", False) or self.chunks >= ITEM_PATIENCE:
                ap.log(event="corrective_done", reason="later roll put back" if j is not None and not a.get(f"holds{j}") else "gave up")
                self.fix = self.fix_kind = self.fix_colour = None
                self.chunks = 0
        elif self.fix_kind == "exclude":
            expected = {x["c"] for x in self.items if x["status"] == "done"}
            if self.k < len(self.items):
                expected.add(self.items[self.k]["c"])
            extra = [c for c in r.get("in_target", []) if c not in expected]
            if not extra and not any(a.get(f"in_{c}") or a.get(f"held_{c}") for c in self.exclude):
                ap.log(event="corrective_done", reason="excluded objects clear")
                self.fix = self.fix_kind = None
                self.chunks = 0

    def _finish_struct(self, views: dict) -> bool:
        r = self.check(views, final=True)
        a = r["answers"]
        ok = all(v for k, v in a.items() if k.startswith("keep")) and not any(
            v for k, v in a.items() if k.startswith(("in_", "held_")))
        if self._streak("final", ok) >= ap.CONFIRM:
            self.done = True
            if ap.DONE_FILE:
                with open(ap.DONE_FILE, "w") as fh:
                    fh.write(json.dumps({"complete": True, "t": time.time()}))
            ap.log(event="plan_complete", complete=True, llm_calls=self.llm.calls, llm_seconds=round(self.llm.seconds, 1),
                   wall=round(time.time() - self.t0, 1), recoveries=self.recoveries)
            return True
        if not ok:
            self._apply(views, r)              # reopens what the final look found missing
            self._next()
        return False

    # ------------------------------------------------------------------ control loop
    def instruction_for(self, req: dict, last_idle: bool) -> str:
        if not self.checked_demo:
            self.checked_demo = True
            self.demo = demo_of(req.get("instruction") or "")
            if self.demo is None:
                ap.log(event="struct_fallback", reason="not D1/D3: super agent")
        if self.demo is None:
            return super().instruction_for(req, last_idle)
        self.n_req += 1
        views = req.get("views") or {}
        self.state = req.get("state")
        if self.task is None:
            self.task = req.get("instruction") or ""
            self.warmup = ap.WARMUP_CHUNKS
            os.makedirs(os.path.join(ap.STATE_DIR, "frames"), exist_ok=True)
            ap.log(event="episode", task=self.task, variant="struct", demo=self.demo)
        if self.warmup > 0:
            self.warmup -= 1
            if self.warmup > 0:
                return ap.HOME                           # sim only: the head is still tilting down (bridge holds)
            self.parse(views)
            if not self.items:                           # nothing parsed: behave like direct (the task text)
                ap.log(event="struct_empty_plan")
        if self.done:
            return ap.HOME
        if not self.items:
            return self.task
        self.chunks += 1
        self.since_check += 1
        if self.chunks > ap.MIN_CHUNKS and (self.since_check >= ap.VERIFY_EVERY or (last_idle and self.since_check >= 2)):
            self.since_check = 0
            if self.k >= len(self.items):
                if self._finish_struct(views):
                    return ap.HOME
            else:
                r = self.check(views)
                self._clear_fix(r)
                self._apply(views, r)
        if self.k >= len(self.items) and not self.fix:
            self.since_check = max(self.since_check, ap.VERIFY_EVERY - 2)   # look again soon for the final check
            instr = self.sent or self.task
        else:
            instr = self.command() if self.k < len(self.items) or self.fix else self.task
        if instr != self.sent:
            ap.log(event="send", step=self.k, instruction=instr, proprio=ap.proprio(self.state))
            self.step_start_head = views.get("camera_front")
        self.sent = instr
        return instr

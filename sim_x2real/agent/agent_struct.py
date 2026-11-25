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

import base64
import io
import json
import os
import re
import time

from PIL import Image

import agent_proxy as ap
from agent_super import SuperAgent
import card as card_mod
from card import read_card
from deepseek import image_part

ITEM_PATIENCE = int(os.environ.get("AGENT_ITEM_PATIENCE", "90"))   # chunks per wording before trying another way
# Tasks without an order (D2, D4 items): round 8 d2c3 spent all 260 requests on the first object (the lying bottle) -
# 90 chunks per wording and a skip only on the 3rd try never fit. Easiest objects first, 40 chunks per wording, skip
# after one rewording, so every object gets a turn.
ITEM_PATIENCE_FREE = int(os.environ.get("AGENT_ITEM_PATIENCE_FREE", "40"))
EASY_FIRST = ["battery", "tissue pack", "red tape roll", "playing-card box", "drink bottle"]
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
    "d2": "battery = the small cylinder; drink bottle; playing-card box = the small flat box; tissue pack; marker pen.",
    "d4": "towel = the large cloth; battery; tissue pack; playing-card box; red tape roll; hand towel = a small folded towel.",
    "d5": ("towel = the cloth to fold. white towel = the off-white / cream cloth; pink towel = the peach / light "
           "salmon-pink cloth. The colour card has two halves: a white one with a thin black frame and a pink one."),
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
    "d2": {"obj": "item", "target": "the plates", "wrong_in_q": "Is the {c} lying on one of the plates?",
           "undo_in": "put the {c} back on the table", "held_q": "Is a gripper holding the {c}?"},
    "d4": {"obj": "item", "target": "the brown box", "wrong_in_q": "Is the {c} inside the brown box?",
           "undo_in": "take the {c} out of the brown box and put it on the table", "held_q": "Is a gripper holding the {c}?"},
    "d5": {"obj": "towel", "target": "the brown box", "wrong_in_q": "Is the {c} inside the brown box?",
           "undo_in": "put the {c} back on the table", "held_q": "Is a gripper holding the {c}?"},
}

# words a card reader / LLM may use -> the canonical colour of each Demo (order matters: orange before red/yellow)
SYNONYMS = {
    "d1": [("orange", "orange"), ("black", "black"), ("dark grey", "black"), ("purple", "purple"), ("violet", "purple"),
           ("lavender", "purple"), ("lilac", "purple"), ("ochre", "yellow"), ("earth", "yellow"), ("beige", "yellow"),
           ("tan", "yellow"), ("straw", "yellow"), ("khaki", "yellow"), ("mustard", "yellow"), ("cream", "yellow"),
           ("yellow", "yellow"), ("gold", "yellow"), ("amber", "yellow"), ("red", "red"), ("pink", "red"),
           ("crimson", "red"), ("magenta", "red"), ("maroon", "red"), ("burgundy", "red"), ("wine", "red"),
           ("brick", "red"), ("scarlet", "red"),
           # printed card photo (2026-11-25): the dark purple bar was read "dark blue / indigo" once and dropped;
           # D1 has no blue roll, so blue words mean the purple one
           ("indigo", "purple"), ("navy", "purple"), ("blue", "purple"), ("plum", "purple")],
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


# ---------------------------------------------------------------- D2 / D4 / D5 as steps (2026-11-25)
# Root cause of the D2/D4 failures in round 7: the super agent wrote long free-text commands (24-43 words, "the small
# black cylinder with the yellow cap", "the pink ring", several objects in one sentence). Here, as for D1/D3, code
# writes every command from short templates, one object or one towel action at a time; the LLM only parses the task
# into fixed vocabulary. Enabled per Demo with AGENT_STRUCT_DEMOS (default d1,d3; "all" = d1-d5).
STRUCT_DEMOS = {x.strip() for x in os.environ.get("AGENT_STRUCT_DEMOS", "d1,d3").split(",") if x.strip()}
if "all" in STRUCT_DEMOS:
    STRUCT_DEMOS = {"d1", "d2", "d3", "d4", "d5"}
OBJ_WORDS = {      # canonical name -> words the LLM may use
    "battery": ["battery"], "drink bottle": ["bottle", "drink", "can"], "playing-card box": ["card box", "playing", "cardbox"],
    "tissue pack": ["tissue", "napkin"], "red tape roll": ["tape", "roll", "ring"], "marker pen": ["marker", "pen"],
    "hand towel": ["hand towel", "small towel", "hand-towel"],
}
PLATES = ("red", "blue", "yellow", "pink")


def norm_obj(word: str) -> str | None:
    w = str(word).lower()
    if "hand towel" in w or "small towel" in w:
        return "hand towel"
    for name, keys in OBJ_WORDS.items():
        if any(k in w for k in keys):
            return name
    return None


PARSE_STEPS = """You turn a table-top robot task into a checklist. Reply with JSON only.
Name objects ONLY with these words: {vocab}.
- "move": the objects the task asks to move{move_detail}. Only objects the task asks for.
- "exclude": objects on the table that must NOT be moved (e.g. "do not move the other items", a marker pen, a small
  hand towel).
- "box_side": on which side of the table the brown box stands, as the robot sees it (image left = robot's left):
  "left" or "right" (or null if there is no box).
Reply {{"move": [..], "exclude": [..], "box_side": "left|right|null", "notes": "<one sentence>"}}"""


def item_steps(demo: str, move: list, box_side: str | None, task: str = "") -> list:
    """The checklist as steps; each step has its own commands (templates) and done question."""
    steps = []
    if demo == "d2":
        for m in move:
            n, p = m["object"], m["plate"]
            if n == "drink bottle":
                cmds = [f"put the drink bottle upright onto the {p} plate", f"stand the drink bottle upright on the {p} plate"]
                q = f"Is the drink bottle standing upright on the {p} plate (released, not held)?"
            else:
                cmds = [f"put the {n} onto the {p} plate", f"pick up the {n} and put it on the {p} plate"]
                q = f"Is the {n} lying on the {p} plate (released, not held)?"
            steps.append({"c": n, "kind": "item", "cmds": cmds, "q": q})
    elif demo == "d4":
        side = "right" if box_side == "left" else "left"          # leave the towel away from the box
        # round 8 d4c2: our "... put it on the right side of the table" moved the towel 10 cm; the organiser's own words
        # (super sent them in round 7) cleared it in all four runs -> the organiser's phrase first. The done question
        # follows the scoring (no towel part on any item), "on the right side" was judged done while it still covered.
        # round 8 d4c5: the clause alone got one towel grab (moved 7.6 cm); super's round-7 runs sent the organiser's
        # WHOLE task sentence and cleared the towel every time -> that sentence first, the clause as the rewording.
        full = " ".join(task.split())
        cmds = ([full] if "towel" in full.lower() else []) + [
            "lift the towel off and leave it on one side of the table",
            f"lift the towel off and put it on the {side} side of the table"]
        steps.append({"c": "towel", "kind": "towel", "first": True,
                      "cmds": cmds,
                      # round 8 d4c6: "off to one side" was judged "no" for a crumpled towel next to (not on) the
                      # items, which the scoring counts as clear -> the question follows the scoring.
                      "q": ("Is the towel lying on the table top (not on the floor), with every item (battery, tissue "
                            "pack, playing-card box, red tape roll) fully visible and no part of the towel on any of them?"),
                      # re-check after done: only what the referee's disturbance changes (round 8 d4c4 flip-flopped
                      # done <-> reopen four times on the strict done question)
                      # round 8 d4c6: asked as "still free?", a towel lying NEAR the items got two cautious "no"s
                      # and the done towel step reopened for the rest of the run (items never moved). Asked as the
                      # problem, the caution rule ("yes only when sure") now protects finished work.
                      "undo_q": ("Is part of the towel now lying ON TOP of one of the items (battery, tissue pack, "
                                 "playing-card box, red tape roll), covering it?")})
        for n in move:
            steps.append({"c": n, "kind": "item", "cmds": [f"put the {n} into the brown box", f"pick up the {n} and put it in the brown box"],
                          "q": f"Is the {n} inside the brown box (released, not held)?"})
    return steps


def d5_steps(task: str, order: list | None = None) -> list:
    """Single towel (order None): the steps of the task text. Two towels (the team's D5): for each towel in the card's
    order, spread -> fold -> fold again -> into the box, every command and question naming the towel's colour."""
    low = task.lower()
    steps = []
    for col in (order or [None]):
        t = f"{col} towel" if col else "towel"
        # questions only (WALLX gets the short name): d5t1 rerun, the pink towel alone on the table was judged "the
        # white towel lying flat" -- both are pale; say which one and how to tell them apart
        tq = {"white": "white towel (the paler cream / ivory one, NOT the peach-pink one)",
              "pink": "pink towel (the peach / salmon-pink one, NOT the paler cream-white one)"}.get(col, t)
        tag = f"{col} " if col else ""
        if col or "spread" in low or "flat" in low or "unfold" in low:
            steps.append({"c": tag + "spread", "kind": "towel", "towel": col, "tq": tq,
                          "cmds": [f"spread the {t} flat on the table", f"unfold the {t} and lay it flat"],
                          "q": (f"Is the {tq} lying flat and fully spread out on the table (no corner folded over)? Spread out, it is "
                                f"a large flat sheet about 30 x 40 cm, much bigger than the colour card; a small pile or "
                                f"lump of cloth is NOT spread."),
                          "undo_q": f"Has the {tq} clearly been crumpled up again (no longer spread out or folded)?"})
        steps.append({"c": tag + "fold1", "kind": "towel", "towel": col, "tq": tq,
                      "cmds": [f"fold the {t} in half", f"fold the {t} in half once"],
                      "q": f"Is the {tq} folded in half (two layers, about half its flat size), lying on the table or in the box?",
                      "undo_q": f"Has the {tq} clearly been opened out again (no longer folded in half)?"})
        steps.append({"c": tag + "fold2", "kind": "towel", "towel": col, "tq": tq,
                      "cmds": [f"fold the {t} in half again", f"fold the folded {t} in half once more"],
                      "q": f"Is the {tq} folded in half twice (about a quarter of its flat size), lying on the table or in the box?",
                      "undo_q": f"Has the {tq} clearly been opened out again (no longer folded in quarters)?"})
        if col or "box" in low:
            steps.append({"c": tag + "box", "kind": "towel", "towel": col, "tq": tq,
                          "cmds": [f"put the folded {t} into the brown box", f"pick up the folded {t} and put it in the brown box"],
                          "q": f"Is the folded {tq} inside the brown box (released, not held)?",
                          "undo_q": f"Is the {tq} now lying on the table or the floor, outside the brown box?"})
    return steps


D5_COLOURS = (("white", ("white", "cream", "ivory", "off-white", "beige", "blank")),
              ("pink", ("pink", "peach", "salmon", "rose", "light red", "coral")))


def d5_colour(word: str) -> str | None:
    w = str(word).lower()
    for c, keys in D5_COLOURS:
        if any(k in w for k in keys):
            return c
    return None


def demo_of(task: str) -> str | None:
    low = task.lower()
    d = None
    if "tape" in low and "box" in low and "towel" not in low:
        d = "d1"
    elif "cube" in low and ("stack" in low or "plate" in low or "tower" in low):
        d = "d3"
    elif "fold" in low and "towel" in low:
        d = "d5"
    elif "towel" in low and any(k in low for k in ("box", "lift", "uncover", "side of the table")):
        d = "d4"          # audit 2026-11-25: d4c1 ("Lift the towel off ...") has no box and fell back to super
    elif "plate" in low and any(k in low for k in ("battery", "bottle", "tissue", "card box", "waste", "recycl")):
        d = "d2"
    return d if d in STRUCT_DEMOS else None


def norm(demo: str, word: str) -> str | None:
    w = str(word).lower()
    if demo == "d1":
        # the colour named FIRST wins: "very dark purple (almost black)" is the purple bar, not a second black one
        # (the printed card's purple is very dark). Ties at one position keep the list order.
        hits = [(w.find(k), n, c) for n, (k, c) in enumerate(SYNONYMS["d1"]) if k in w]
        return min(hits)[2] if hits else None
    for k, c in SYNONYMS.get(demo, []):       # D2 / D4 / D5 steps are not colours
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
        """The object the i-th one goes on (D3): the last earlier one that is not lost."""
        for j in range(i - 1, -1, -1):
            if self.items[j]["status"] != "lost":
                return self.items[j]["c"]
        return None

    def command(self) -> str:
        if self.fix:
            return self.fix
        d, it = self._d(), self.items[self.k]
        if "cmds" in it:
            return it["cmds"][it["alt"] % len(it["cmds"])]
        if self.demo == "d3":
            tpl = d["place0"] if self.k == 0 else d["place"]
            return tpl[it["alt"] % len(tpl)].format(c=self.w(it["c"]), p=self.w(self._below(self.k)))
        return d["place"][it["alt"] % len(d["place"])].format(c=self.w(it["c"]))

    def _superseded(self, i: int) -> bool:
        """D5: a towel's spread / fold step stops being true once its next step is done (a folded towel is not
        spread flat); only the towel's most advanced finished step is re-checked."""
        it = self.items[i]
        return self.demo == "d5" and any(x["status"] == "done" and x.get("towel") == it.get("towel")
                                         for x in self.items[i + 1:])

    def _keep_question(self, i: int) -> str:
        """Re-check of a finished step (yes = still fine): its own keep question if it has one, else the done question.
        Steps with an "undo_q" are re-checked with that instead (yes = undone), see check()."""
        return self.items[i].get("keep_q") or self._done_question(i)

    def _done_question(self, i: int) -> str:
        if "q" in self.items[i]:
            return self.items[i]["q"]
        d, c = self._d(), self.w(self.items[i]["c"])
        if self.demo == "d3":
            return (d["done_q0"] if i == 0 else d["done_q"]).format(c=c, p=self.w(self._below(i)))
        return d["done_q"].format(c=c)

    # ------------------------------------------------------------------ LLM roles
    def parse(self, views: dict):
        if self.demo in ("d2", "d4", "d5"):
            return self.parse_steps(views)
        d = self._d()
        card = None
        card_words = d["colours"]
        if "card" in self.task.lower() and views.get("camera_front"):
            # two tries: without the card the head-image fallback dropped a colour on the dark mat (audit
            # 2026-11-25: d1c6 excluded purple, d3c6 green), so a failed read is retried before falling back
            for attempt in (1, 2):
                try:
                    os.makedirs(os.path.join(ap.STATE_DIR, "frames"), exist_ok=True)
                    card = read_card(self.llm, views["camera_front"], os.path.join(ap.STATE_DIR, "frames", "card_crop.jpg"), colours=card_words)
                except Exception as exc:
                    card = {"found": False, "error": repr(exc)}
                ap.log(event="card", attempt=attempt, **card)
                if card.get("found"):
                    break
        raw_bars = list((card or {}).get("bars", [])) if card and card.get("found") else []
        bars = [norm(self.demo, b) for b in raw_bars]
        text = f"Task: {self.task}\n"
        if bars:
            shown = [b or f"{r} (map it to one of the colour words)" for b, r in zip(bars, raw_bars)]
            text += f"Colour card, top to bottom (read from a zoomed crop, reliable): {shown}\n"
        text += "Head camera image:"
        out = self.llm.ask_json(PARSE.format(colours=", ".join(d["colours"]), obj=d["obj"], hints=HINTS[self.demo]),
                                [{"type": "text", "text": text}] + self._views(views, ("camera_front",)), max_tokens=3000)
        items = [c for c in (norm(self.demo, x) for x in out.get("items", [])) if c]
        present = [c for c in (norm(self.demo, x) for x in out.get("present", [])) if c]
        exclude = [c for c in (norm(self.demo, x) for x in out.get("exclude", [])) if c]
        if "card" in self.task.lower():          # a colour read twice: the later bar is unknown, not a duplicate roll
            bars = [b if b not in bars[:i] else None for i, b in enumerate(bars)]
        if None in bars and "card" in self.task.lower():
            # a bar whose colour word maps to none of ours must not be dropped: its roll would then be excluded as a
            # look-alike. Fill it from the rolls on the table no other bar claims, else from the LLM's own order.
            missing = [c for c in dict.fromkeys(present) if c not in bars]
            holes = [i for i, b in enumerate(bars) if b is None]
            before = list(bars)
            if len(holes) == len(missing):
                for i, c in zip(holes, missing):
                    bars[i] = c
            elif len(items) == len(bars) and all(b is None or b == it for b, it in zip(bars, items)):
                bars = list(items)
            ap.log(event="card_fill", raw=raw_bars, before=before, after=bars, present=present, llm_items=items)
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

    def parse_steps(self, views: dict):
        """D2 / D4: the LLM names what to move (fixed vocabulary), code checks it and builds the steps; D5 from text."""
        box_side, move, exclude, notes = None, [], [], None
        if self.demo in ("d2", "d4"):
            detail = (", each with its plate colour: [{\"object\": \"...\", \"plate\": \"red|blue|yellow|pink\"}] "
                      "(the plate the task assigns it to)") if self.demo == "d2" else " into the brown box"
            vocab = "battery, drink bottle, playing-card box, tissue pack, marker pen" if self.demo == "d2" else \
                "towel, battery, tissue pack, playing-card box, red tape roll, hand towel"
            out = self.llm.ask_json(PARSE_STEPS.format(vocab=vocab, move_detail=detail),
                                    [{"type": "text", "text": f"Task: {self.task}\nHead camera image:"}] +
                                    self._views(views, ("camera_front",)), max_tokens=3000)
            notes = out.get("notes")
            box_side = out.get("box_side") if out.get("box_side") in ("left", "right") else None
            for m in out.get("move", []):
                if self.demo == "d2" and isinstance(m, dict):
                    n, p = norm_obj(m.get("object", "")), str(m.get("plate", "")).lower()
                    if n and n != "marker pen" and p in PLATES and n not in [x["object"] for x in move]:
                        move.append({"object": n, "plate": p})
                elif self.demo == "d4":
                    n = norm_obj(m if isinstance(m, str) else m.get("object", ""))
                    if n and n not in ("hand towel",) and n not in move and "towel" != n:
                        move.append(n)
            exclude = [x for x in dict.fromkeys(norm_obj(e) for e in out.get("exclude", [])) if x]
            low = self.task.lower()
            if "only" in low or "other item" in low or "anything else" in low:     # every object not to move is watched
                names = ("battery", "drink bottle", "playing-card box", "tissue pack") if self.demo == "d2" else \
                    ("battery", "tissue pack", "playing-card box", "red tape roll")
                moved = {m["object"] if isinstance(m, dict) else m for m in move}
                exclude = list(dict.fromkeys(exclude + [n for n in names if n not in moved]))
            key = lambda m: EASY_FIRST.index(m["object"] if isinstance(m, dict) else m) if (m["object"] if isinstance(m, dict) else m) in EASY_FIRST else 9   # noqa: E731
            move = sorted(move, key=key)
            self.items = [dict(st, status="todo", tries=0, since=0, alt=0) for st in item_steps(self.demo, move, box_side, self.task or "")]
        else:
            order = self.d5_order(views) if "card" in self.task.lower() else None
            self.items = [dict(st, status="todo", tries=0, since=0, alt=0) for st in d5_steps(self.task, order)]
        moving = {x["c"] for x in self.items}
        self.exclude = [e for e in exclude if e not in moving]
        self.ordered = self.demo == "d5"            # D2 / D4 items in any order (D4: the towel step stays first)
        self.k = 0
        self._save(views, "plan")
        ap.log(event="plan", variant="struct", demo=self.demo, steps=[x["cmds"][0] for x in self.items],
               exclude=self.exclude, box_side=box_side, notes=notes)

    def d5_order(self, views: dict) -> list:
        """The two towels' order from the card (white bar = white on white paper). Reader first; when it does not
        give both colours, one direct question on the card crop / head image; last resort: the order of the photos
        in the team's design (white, pink)."""
        bars, card = [], {}
        card_words = ["white", "pink"]
        if views.get("camera_front"):
            for attempt in (1, 2):
                try:
                    os.makedirs(os.path.join(ap.STATE_DIR, "frames"), exist_ok=True)
                    card = read_card(self.llm, views["camera_front"], os.path.join(ap.STATE_DIR, "frames", "card_crop.jpg"), colours=card_words)
                except Exception as exc:
                    card = {"found": False, "error": repr(exc)}
                ap.log(event="card", attempt=attempt, **card)
                if card.get("found"):
                    break
            bars = [c for c in (d5_colour(b) for b in (card.get("bars") or [])) if c]
        order = list(dict.fromkeys(bars))
        if len(order) < 2:
            # d5t1: the reader found the card (box) but read no bars (small, a pale pink bar and a white one on white
            # paper). Ask the one thing that matters on a zoomed crop of where it found the card.
            parts = self._views(views, ("camera_front",))
            box = next((t.get("box") for t in (card.get("tries") or []) if t.get("box")), None)
            if box and views.get("camera_front"):
                try:
                    img = Image.open(io.BytesIO(base64.b64decode(views["camera_front"]))).convert("RGB")
                    crop = card_mod._zoom(img, card_mod._around(box, img.width, img.height, 1.6))
                    crop.save(os.path.join(ap.STATE_DIR, "frames", "card_crop_d5.jpg"))
                    parts = [image_part(card_mod._b64(crop))]
                except Exception as exc:
                    ap.log(event="card_d5_crop_error", error=repr(exc))
            out = self.llm.ask_json(
                "You read colour-order cards. Reply with JSON only.",
                [{"type": "text", "text": "The small paper card on the table has two equal horizontal halves: one pink, one "
                  "white with a thin black frame (it can look like blank paper). The top of the image is the far edge "
                  "of the table = the top of the card. Is the pink bar the TOP half or the BOTTOM half of the card? "
                  "Reply {\"pink\": \"top|bottom\", \"confidence\": \"high|medium|low\"}."}] + parts, max_tokens=800)
            order = ["pink", "white"] if str(out.get("pink", "")).lower().startswith("top") else ["white", "pink"]
            ap.log(event="card_d5_fallback", answer=out, order=order, read=bars, zoomed=bool(box))
        if sorted(order) != ["pink", "white"]:
            ap.log(event="card_d5_default", read=bars)
            order = ["white", "pink"]
        return order

    def check(self, views: dict, final: bool = False) -> dict:
        d = self._d()
        qs = {}
        if not final and self.k < len(self.items):
            qs["cur"] = self._done_question(self.k)
            if self.demo in ("d1", "d3"):
                qs["free"] = f"Is the {self.w(self.items[self.k]['c'])} {d['obj']} free to grasp (nothing lying on top of it)?"
                qs["here"] = (f"Is the {self.w(self.items[self.k]['c'])} {d['obj']} still on the table top (not fallen to the "
                              f"floor or out of sight)?")
            elif self.items[self.k].get("kind") == "item":
                qs["here"] = f"Is the {self.items[self.k]['c']} still on the table top (not fallen to the floor or out of sight)?"
            elif self.demo == "d5" and self.items[self.k].get("towel"):     # round 8 d5c1: the towel fell to the floor
                t = self.items[self.k].get("tq") or f"{self.items[self.k]['towel']} towel"
                qs["here"] = f"Is the {t} on the table top, in the brown box or held by a gripper (not on the floor)?"
            if self.demo == "d1":          # WALLX sometimes takes a roll that comes later: see _apply 3b
                for j in range(self.k + 1, len(self.items)):
                    if self.items[j]["status"] == "todo":
                        qs[f"holds{j}"] = f"Is a gripper holding the {self.w(self.items[j]['c'])} tape roll?"
        for i, it in enumerate(self.items):
            if it["status"] == "done" and not self._superseded(i):
                if it.get("undo_q"):
                    qs[f"undo{i}"] = it["undo_q"]
                else:
                    qs[f"keep{i}"] = self._keep_question(i)
            elif it["status"] == "lost":                 # maybe it was only hidden: watch for it coming back
                name = (it.get("tq") or f"{it['towel']} towel") if it.get("towel") else it["c"] if "cmds" in it else f"{self.w(it['c'])} {d['obj']}"
                q = f"Is the {name} on the table top now (visible)?"
                if q not in qs.values():                 # D5: one question per towel, not per step
                    qs[f"back{i}"] = q
        for c in self.exclude:
            qs[f"held_{c}"] = d["held_q"].format(c=c) if "held_q" in d else f"Is a gripper holding a {self.w(c)} {d['obj']}?"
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
                fix = f"put the {c} back on the table" if "held_q" in d else f"put the {self.w(c)} {d['obj']} back on the table"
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
            bad = self._streak(f"undo{i}", a.get(f"undo{i}", False)) if f"undo{i}" in a else \
                self._streak(f"keep{i}", not a.get(f"keep{i}", True))
            if it["status"] == "done" and bad >= ap.CONFIRM:
                reopen = range(i, len(self.items)) if self.demo == "d3" else \
                    [j for j in range(i, len(self.items)) if self.items[j].get("towel") == it.get("towel")] \
                    if self.demo == "d5" else [i]
                for j in reopen:
                    self.items[j]["status"] = "todo"
                    self.runs.pop(f"keep{j}", None)
                    self.runs.pop(f"undo{j}", None)
                ap.log(event="reopen", item=i, colour=it["c"], reopened=[self.items[j]["c"] for j in reopen])
                self.k = min(self.k, i) if (self.demo in ("d3", "d5") or it.get("first")) else self.k
                self.history.append({"step": it["c"], "result": "disturbed"})
                self.chunks = 0
                break
        # 2a. a "lost" object is seen on the table again (it was only hidden): take it up again
        for i, x in enumerate(self.items):
            if x["status"] == "lost" and self._streak(f"back{i}", a.get(f"back{i}", False)) >= ap.CONFIRM:
                for y in self.items:
                    if y is x or (x.get("towel") and y.get("towel") == x.get("towel") and y["status"] == "lost"):
                        y["status"], y["tries"] = "todo", 0
                self.runs.pop(f"back{i}", None)
                ap.log(event="item_back", item=i, colour=x["c"])
                self._next()
                return
        if self.fix or self.k >= len(self.items):
            return
        # 2b. the current object fell off the table / is gone (round 7 d1c3: the yellow roll was pushed to the floor and
        #     the agent kept asking for it until time ran out): give it up, carry on with the rest in order
        it = self.items[self.k]
        if self._streak("gone", "here" in a and not a["here"]) >= ap.CONFIRM:
            it["status"] = "lost"
            for y in self.items:                     # D5: the towel's remaining steps go with it
                if it.get("towel") and y.get("towel") == it.get("towel") and y["status"] == "todo":
                    y["status"] = "lost"
            self.runs.pop("gone", None)
            ap.log(event="item_lost", item=self.k, colour=it["c"])
            self.history.append({"step": it["c"], "result": "lost"})
            self._next()
            return
        # 3. the current object is placed: next one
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
        free = not self.ordered and not it.get("first")
        if self.chunks >= (ITEM_PATIENCE_FREE if free else ITEM_PATIENCE) * (1 + it["tries"]):
            it["tries"] += 1
            top = norm(self.demo, (r["on_top"] or {}).get(it["c"], "none") or "none")
            if not a.get("free", True) and top and top != it["c"]:
                self.fix, self.fix_kind = d["clear_top"].format(top=self.w(top), c=self.w(it["c"])), "clear"
                ap.log(event="corrective", command=self.fix, reason="covered")
            elif it["tries"] <= (1 if free else 2):
                it["alt"] += 1
                ap.log(event="rephrase", item=self.k, command=self.command())
            elif (self.demo in ("d1", "d2") or it.get("kind") == "item") and not self.ordered and not it.get("first") \
                    and any(x["status"] == "todo" for j, x in enumerate(self.items) if j != self.k):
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
        if any(x["status"] == "lost" for x in self.items):
            # never declare the task complete with an object missing (d2c1, round 8: the only object fell off, the
            # empty final check "passed" and the run ended at request 76; on site that closes the session). Keep
            # watching for the lost object instead.
            r = self.check(views)
            self._apply(views, r)
            return False
        r = self.check(views, final=True)
        a = r["answers"]
        ok = all(v for k, v in a.items() if k.startswith("keep")) and not any(v for k, v in a.items() if k.startswith("undo")) and not any(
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

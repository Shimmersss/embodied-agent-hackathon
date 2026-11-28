"""Structured agent (AGENT_VARIANT=struct), round 6 (2026-11-24), for colour-ordered and structured manipulation tasks.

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
from grasp_feedback import raised_tapes

ITEM_PATIENCE = int(os.environ.get("AGENT_ITEM_PATIENCE", "90"))   # chunks per wording before trying another way
# Tasks without an order (D2, D4 items): round 8 d2c3 spent all 260 requests on the first object (the lying bottle) -
# 90 chunks per wording and a skip only on the 3rd try never fit. Easiest objects first, 40 chunks per wording, skip
# after one rewording, so every object gets a turn.
ITEM_PATIENCE_FREE = int(os.environ.get("AGENT_ITEM_PATIENCE_FREE", "40"))
EASY_FIRST = ["battery", "tissue pack", "red tape roll", "playing-card box", "drink bottle"]
# v1.1 (2026-11-25, after the first runs): the words the agent says for a colour. In super's good D1 runs DeepSeek
# said "ochre" / "earth yellow" / "light purple"; struct's plain "yellow" / "purple" never got a roll in (d1c3, d1b3).
# "earth-yellow" is the organiser's name (土黄) for that roll.
WORDS = {"d1": {"yellow": "earth-yellow", "purple": "purple" if os.environ.get("AGENT_D1_PLAIN_COLOUR", "0") == "1" else "light purple"}, "d3": {}}
EXCLUDE_PATIENCE = int(os.environ.get("AGENT_EXCLUDE_PATIENCE", "35"))
D4_SHORT_TOWEL = os.environ.get("AGENT_D4_SHORT_TOWEL", "0") == "1"
COUNTS = {"two": 2, "three": 3, "four": 4, "five": 5}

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
# into fixed vocabulary. Enabled per Demo with AGENT_STRUCT_DEMOS (default d1,d3,d5; "all" = d1-d5).
STRUCT_DEMOS = {x.strip() for x in os.environ.get("AGENT_STRUCT_DEMOS", "d1,d3,d5").split(",") if x.strip()}
if "all" in STRUCT_DEMOS:
    STRUCT_DEMOS = {"d1", "d2", "d3", "d4", "d5"}
OBJ_WORDS = {      # canonical name -> words the LLM may use
    "battery": ["battery"], "drink bottle": ["bottle", "drink", "can"], "playing-card box": ["card box", "playing", "cardbox"],
    "tissue pack": ["tissue", "napkin"], "red tape roll": ["tape", "roll", "ring"], "marker pen": ["marker", "pen"],
    "hand towel": ["hand towel", "small towel", "hand-towel"],
}
PLATES = ("red", "blue", "yellow", "pink")
BLIND_WASTE_PLATES = {
    "battery": "red", "AA battery": "red", "drink bottle": "blue",
    "playing-card box": "blue", "aluminum can": "blue", "tissue pack": "yellow", "paper ball": "yellow",
}


class ScenePlanError(ValueError):
    """A blind demo cannot plan from the live scene; the on-site relay ends the run instead of carrying on."""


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

VISUAL_ORDER = (" When the task leaves the order free, order the requested items by the current image. Start with a "
                "clearly visible, separated item and an unobstructed route to its target. Leave ambiguous or "
                "occluded items later. Keep every requested item in the list.")


def item_steps(demo: str, move: list, box_side: str | None, task: str = "") -> list:
    """The checklist as steps; each step has its own commands (templates) and done question."""
    steps = []
    if demo == "d2":
        for m in move:
            n, p = m["object"], m["plate"]
            if n == "drink bottle":
                cmds = [f"put the drink bottle upright onto the {p} plate", f"stand the drink bottle upright on the {p} plate"]
                q = f"Does the released drink bottle stand upright with its base entirely inside the rim of the {p} plate?"
            else:
                cmds = [f"put the {n} onto the {p} plate", f"pick up the {n} and put it on the {p} plate"]
                q = f"Is the released {n} resting entirely inside the rim of the {p} plate?"
            steps.append({"c": n, "kind": "item", "cmds": cmds, "q": q})
    elif demo == "d4":
        side = "right" if box_side == "left" else "left"          # leave the towel away from the box
        # round 8 d4c2: our "... put it on the right side of the table" moved the towel 10 cm; the organiser's own words
        # (super sent them in round 7) cleared it in all four runs -> the organiser's phrase first. The done question
        # follows the scoring (no towel part on any item), "on the right side" was judged done while it still covered.
        # round 8 d4c5: the clause alone got one towel grab (moved 7.6 cm); super's round-7 runs sent the organiser's
        # WHOLE task sentence and cleared the towel every time -> that sentence first, the clause as the rewording.
        full = " ".join(task.split())
        short = "lift the towel off and leave it on one side of the table"
        cmds = ([short] if D4_SHORT_TOWEL else []) + ([full] if "towel" in full.lower() else []) + [
            short,
            f"lift the towel off and put it on the {side} side of the table"]
        cmds = list(dict.fromkeys(cmds))
        steps.append({"c": "towel", "kind": "towel", "first": True,
                      "cmds": cmds,
                      "q": ("Is the large towel resting entirely on one side of the tabletop, with everything it "
                            "covered now exposed? Base the answer on the items in this scene."),
                      "undo_q": ("Is the large towel now covering a previously exposed item or visibly falling "
                                 "off the tabletop?")})
        for n in move:
            steps.append({"c": n, "kind": "item", "cmds": [f"put the {n} into the brown box", f"pick up the {n} and put it in the brown box"],
                          "q": f"Has the gripper released the {n}, with the entire item inside the walls and below the rim of the brown box?"})
    return steps


def paired_cube_task(task: str) -> bool:
    low = task.lower()
    return ("cube" in low and ("in pairs" in low or "two cubes per stack" in low or "after two cubes" in low)
            or "方块" in task and any(x in task for x in ("两两", "两个", "两块", "2块")))


def single_fold_card_task(task: str) -> bool:
    low = task.lower()
    return ("towel" in low and "card" in low and "once" in low and "box" in low
            or "毛巾" in task and "一次" in task and any(x in task for x in ("色卡", "色条", "提示纸")) and "盒" in task)


def team_design_task(task: str) -> bool:
    return paired_cube_task(task) or single_fold_card_task(task)


def card_count(task: str) -> int | None:
    m = re.search(r"\bexactly ([1-5]) colou?r bars?\b", task.lower())
    return int(m[1]) if m else None


def d5_steps(task: str, order: list | None = None) -> list:
    """Render the requested fold and storage steps for each towel in card order."""
    low = task.lower()
    steps = []
    named = re.search(r"fold (?:only )?the (white|pink) towel", low)
    bag = "plastic bag" in low
    single = single_fold_card_task(task)
    check_corners = single and os.environ.get("AGENT_D5_CORNER_CHECK") == "1"
    for col in (order or [named[1] if named else None]):
        t = f"{col} towel" if col else "cloth towel" if bag else "towel"
        # questions only (WALLX gets the short name): d5t1 rerun, the pink towel alone on the table was judged "the
        # white towel lying flat" -- both are pale; say which one and how to tell them apart
        tq = {"white": "white towel (the paler cream / ivory one, NOT the peach-pink one)",
              "pink": "pink towel (the peach / salmon-pink one, NOT the paler cream-white one)"}.get(col, t)
        tag = f"{col} " if col else ""
        if bag:
            tq += " (matte woven cloth, distinct from the shiny plastic bag)"
        if ("spread it flat before" in low
                or not single and any(word in low for word in ("spread", "flat", "unfold"))):
            steps.append({"c": tag + "spread", "kind": "towel", "towel": col, "tq": tq,
                          "cmds": [f"spread the {t} flat on the table", f"unfold the {t} and lay it flat"],
                          "q": (f"Is the {tq} lying flat and fully spread out on the table (no corner folded over)? Spread out, it is "
                                f"a large flat sheet about 30 x 40 cm, much bigger than the colour card; a small pile or "
                                f"lump of cloth is NOT spread."),
                          "undo_q": f"Has the {tq} clearly been crumpled up again (no longer spread out or folded)?"})
        if check_corners:
            steps.append({"c": tag + "grip", "kind": "towel", "towel": col, "tq": tq,
                          "cmds": [f"grip the two near corners of the {t} and lift them together",
                                   f"with both arms, pinch the near corners of the {t} and raise that edge slightly"],
                          "q": (f"Is each gripper visibly pinching a different corner of the same near edge of the {tq}, "
                                "with both corners off the table? Check the head and wrist views."),
                          "undo_q": (f"Has the gripper grip on the {tq} been lost with the towel open on the tabletop "
                                     "and the near edge resting flat again?"),
                          "patience": 2 * ap.VERIFY_EVERY})
        steps.append({"c": tag + "fold1", "kind": "towel", "towel": col, "tq": tq,
                      "cmds": ([f"fold the held edge of the {t} over the opposite edge and release it on the table",
                                f"bring the lifted corners of the {t} over to the opposite corners and set them down"]
                               if check_corners else
                               [f"fold the {t} in half once on the table" if single else f"fold the {t} in half",
                                f"fold the {t} in half once"]),
                      "q": (f"Is the {tq} folded in half once on the table, with two overlapping halves and both grippers released?"
                            if single else f"Is the {tq} folded in half (two layers, about half its flat size), lying on the table or in the box?"),
                      "undo_q": (f"Are the two halves of the {tq} clearly separated on the tabletop again, with both grippers clear?"
                                 if single else f"Has the {tq} clearly been opened out again (no longer folded in half)?")})
        if not single and ("twice" in low or "two times" in low):
            steps.append({"c": tag + "fold2", "kind": "towel", "towel": col, "tq": tq,
                          "cmds": [f"fold the {t} in half again", f"fold the folded {t} in half once more"],
                          "q": f"Is the {tq} folded in half twice (about a quarter of its flat size), lying on the table or in the box?",
                          "undo_q": f"Has the {tq} clearly been opened out again (no longer folded in quarters)?"})
        if single or "box" in low:
            steps.append({"c": tag + "box", "kind": "towel", "towel": col, "tq": tq,
                          "cmds": ([f"put the folded {t} fully inside the brown box",
                                    f"pick up both layers of the folded {t} and put it inside the brown box"]
                                   if single else [f"put the folded {t} into the brown box",
                                                   f"pick up the folded {t} and put it in the brown box"]),
                          "q": (f"Is the entire {tq} inside the brown box, with both grippers released and no part hanging over "
                                "the rim? The towel may curve against the walls."),
                          **({} if single else {"undo_q": f"Is the {tq} now lying on the table or the floor, outside the brown box?"})})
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
    if paired_cube_task(task):
        d = "d3"
    elif single_fold_card_task(task):
        d = "d5"
    elif "tape" in low and "box" in low and "towel" not in low:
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
    """Falls back to SuperAgent for tasks without a structured implementation."""

    def __init__(self):
        super().__init__()
        self.demo = None
        self.paired = False
        self.single_fold = False
        self.items: list[dict] = []      # {"c": colour, "status": todo|done, "tries": n, "since": chunk, "alt": k}
        self.exclude: list[str] = []
        self.k = 0                       # index of the current item
        self.runs: dict[str, int] = {}   # consecutive equal answers per key
        self.fix = None                  # active corrective command
        self.fix_kind = None             # "exclude" (look-alike held / put in), "clear" (object covered), "order"
        self.fix_colour = None           # the roll a "put it back" correction is about
        self.exclude_given_up: set[str] = set()
        self.ordered = True              # task requires an order (card / "order" in the text): never break it
        self.checked_demo = False
        self.checks = 0
        self.confirm_hold = os.environ.get("AGENT_CONFIRM_HOLD") == "1"
        self.blind_demo = os.environ.get("AGENT_BLIND_DEMO") == "1"
        self.d4_before: str | None = None
        # AGENT_FAST_RECHECK (on site): a first verdict that would change the plan is re-checked on the next
        # observation, and hold_reason asks the relay to keep both arms still until it is confirmed or rejected.
        # Real run 2026-11-27 Demo1: one check took 99 s; WALL-X kept the finished "put the purple roll" command and
        # packed the red and black rolls out of order before the second "yes" arrived.
        self.fast_recheck = os.environ.get("AGENT_FAST_RECHECK") == "1"
        self.hold_reason: str | None = None
        self.external: list[tuple[str, str]] = []   # relay verdicts, e.g. ("wrong_roll", colour) after a pickup check

    # ------------------------------------------------------------------ helpers
    def _d(self):
        return DEMOS[self.demo]

    def w(self, c: str | None) -> str | None:
        """The word said for a colour (commands and questions)."""
        return WORDS.get(self.demo, {}).get(c, c) if c else c

    def _refresh_hold(self):
        """Recompute the hold the relay applies (AGENT_FAST_RECHECK). Real Demo1 run 4: a placement verdict that
        arrived after a pickup-check correction kept both arms still for 16 requests while the correction waited."""
        if not self.fast_recheck:
            return
        reason = self.pending()
        if reason != self.hold_reason:
            ap.log(event="recheck_hold" if reason else "recheck_release", reason=reason or self.hold_reason, step=self.k)
        self.hold_reason = reason
        if reason:
            self.since_check = ap.VERIFY_EVERY       # look again on the very next observation

    def pending(self) -> str | None:
        """A first verdict waiting for its confirmation on the next observation (AGENT_FAST_RECHECK)."""
        if not self.fast_recheck or self.done or not self.items:
            return None
        if self.k >= len(self.items):
            return "final" if not self.fix and 0 < self.runs.get("final", 0) < ap.CONFIRM else None
        if self.fix:
            return None
        if 0 < self.runs.get("cur", 0) < ap.CONFIRM:
            return "placement"
        if any(0 < v < ap.CONFIRM for key, v in list(self.runs.items()) if key.startswith("holds")):
            return "wrong_roll"
        if 0 < self.runs.get("extra", 0) < ap.CONFIRM:
            return "extra"
        return None

    def _streak(self, key: str, cond: bool) -> int:
        self.runs[key] = self.runs.get(key, 0) + 1 if cond else 0
        return self.runs[key]

    def _below(self, i: int) -> str | None:
        """Return the selected support cube for this placement."""
        if self.paired:
            return self.items[i - 1]["c"] if i % 2 else None
        for j in range(i - 1, -1, -1):
            if self.items[j]["status"] != "lost":
                return self.items[j]["c"]
        return None

    def _pair_location(self, i):
        locations = ("center",) if len(self.items) <= 2 else ("left side", "right side") if len(self.items) <= 4 else (
            "left side", "center", "right side")
        return f"the {locations[i // 2]} of the pink plate"

    def command(self) -> str:
        if self.fix:
            return self.fix
        d, it = self._d(), self.items[self.k]
        if "cmds" in it:
            return it["cmds"][it["alt"] % len(it["cmds"])]
        if self.demo == "d1" and "below the rim" in (self.task or "").lower():
            roll = f"the {self.w(it['c'])} tape roll"
            return (f"pick up {roll} and lay it flat below the rim of the brown box"
                    if it["alt"] % 2 else f"put {roll} flat inside the brown box, below the rim, and release it")
        if self.demo == "d3":
            below = self._below(self.k)
            if self.paired and below is None:
                verb = "place" if it["alt"] % 2 else "put"
                return f"{verb} the {self.w(it['c'])} cube on {self._pair_location(self.k)}"
            tpl = d["place0"] if below is None else d["place"]
            return tpl[it["alt"] % len(tpl)].format(c=self.w(it["c"]), p=self.w(below))
        if self.demo == "d1" and it["alt"] % len(d["place"]) == 1 and it["c"] in ("purple", "yellow"):
            return f"put the {it['c']} tape roll into the brown box"
        return d["place"][it["alt"] % len(d["place"])].format(c=self.w(it["c"]))

    def _superseded(self, i: int) -> bool:
        """D5: a towel's spread / fold step stops being true once its next step is done; also skip re-checking
        spread while that towel is actively being folded or boxed."""
        it = self.items[i]
        if self.demo != "d5":
            return False
        if it["c"].endswith("spread") and self.k < len(self.items) and self.k > i and self.items[self.k].get("towel") == it.get("towel"):
            return True
        return any(x["status"] == "done" and x.get("towel") == it.get("towel")
                   for x in self.items[i + 1:])

    def _keep_question(self, i: int) -> str:
        """Re-check of a finished step (yes = still fine): its own keep question if it has one, else the done question.
        Steps with an "undo_q" are re-checked with that instead (yes = undone), see check()."""
        return self.items[i].get("keep_q") or self._done_question(i)

    def _done_question(self, i: int) -> str:
        if "q" in self.items[i]:
            return self.items[i]["q"]
        d, c = self._d(), self.w(self.items[i]["c"])
        if self.demo == "d1" and "below the rim" in (self.task or "").lower():
            return f"Has the gripper released the {c} tape roll entirely below the rim and inside the walls of the brown box?"
        if self.demo == "d3":
            below = self._below(i)
            if self.paired and below is None:
                if len(self.items) <= 2 and os.environ.get("AGENT_D3_PLATE_CHECK") == "contained":
                    return (f"Is the {c} cube fully supported by the pink plate, anywhere inside its rim, "
                            "with no other cube underneath and no gripper touching it?")
                return f"Is the {c} cube resting directly on {self._pair_location(i)} as a base, with the gripper clear?"
            if self.paired:
                return f"Is the {c} cube resting directly on top of the {self.w(below)} cube, with the gripper clear?"
            return (d["done_q0"] if below is None else d["done_q"]).format(c=c, p=self.w(below))
        return d["done_q"].format(c=c)

    # ------------------------------------------------------------------ LLM roles
    def parse(self, views: dict):
        if self.demo in ("d2", "d4", "d5"):
            return self.parse_steps(views)
        d = self._d()
        task_lower = self.task.lower()
        explicit = re.search(r"follow this colour sequence: ([a-z, ]+)\.", task_lower) if self.paired else None
        selection = re.search(r"use only these cube colours: ([a-z, ]+)\.", task_lower) if self.paired else None
        refers_to_card = not explicit and (self.paired or "card" in task_lower)
        count = re.search(r"\ball (two|three|four|five) (?:tape rolls|cubes)\b", task_lower)
        expected = card_count(self.task) or (COUNTS[count.group(1)] if count else None)
        card = None
        card_words = d["colours"]
        if refers_to_card and views.get("camera_front"):
            # two tries: without the card the head-image fallback dropped a colour on the dark mat (audit
            # 2026-11-25: d1c6 excluded purple, d3c6 green), so a failed read is retried before falling back
            for attempt in (1, 2):
                try:
                    os.makedirs(os.path.join(ap.state_dir(), "frames"), exist_ok=True)
                    card = read_card(self.llm, views["camera_front"], os.path.join(ap.state_dir(), "frames", "card_crop.jpg"),
                                     colours=card_words, expected_bars=expected if self.paired else None)
                except Exception as exc:
                    card = {"found": False, "error": repr(exc)}
                ap.log(event="card", attempt=attempt, **card)
                known = [norm(self.demo, b) for b in card.get("bars", [])]
                if card.get("found") and (not self.paired or
                                          (len(known) == len(set(known)) and all(known) and (not expected or len(known) == expected))):
                    break
        raw_bars = list((card or {}).get("bars", [])) if card and card.get("found") else []
        bars = [norm(self.demo, b) for b in raw_bars]
        unread_card = self.blind_demo and refers_to_card and (not bars or not all(bars) or len(set(bars)) != len(bars))
        if unread_card and self.demo != "d1":
            ap.log(event="ordered_card_unresolved", demo=self.demo, card=bars)
            return
        text = f"Task: {self.task}\n"
        if bars:
            shown = [b or f"{r} (map it to one of the colour words)" for b, r in zip(bars, raw_bars)]
            if expected and len(set(b for b in bars if b)) < expected:
                text += f"Partial colour card, top to bottom: {shown}. The task asks for {expected} objects. Use the full image to recover the missing colours and their positions.\n"
            else:
                text += f"Colour card, top to bottom (read from a zoomed crop, reliable): {shown}\n"
        text += "Head camera image:"
        prompt = PARSE.format(colours=", ".join(d["colours"]), obj=d["obj"], hints=HINTS[self.demo])
        if unread_card:
            prompt += (' Add "card_absent": true only if the entire active tabletop is visible and you are certain '
                       'there is no colour card, and "tape_count": the number of distinct physical tape rolls. '
                       'A clipped or unreadable card is not absent. With no card, select a roll only if exactly '
                       'one eligible tape roll is visible.')
        out = self.llm.ask_json(prompt,
                                [{"type": "text", "text": text}] + self._views(views, ("camera_front",)), max_tokens=3000)
        items = [c for c in (norm(self.demo, x) for x in out.get("items", [])) if c]
        present = [c for c in (norm(self.demo, x) for x in out.get("present", [])) if c]
        exclude = [c for c in (norm(self.demo, x) for x in out.get("exclude", [])) if c]
        if unread_card and (bars or out.get("card_absent") is not True or out.get("tape_count") != 1
                            or len(items) != 1 or items != present):
            ap.log(event="ordered_card_unresolved", demo=self.demo, card=bars)
            return
        if refers_to_card:          # a colour read twice: the later bar is unknown, not a duplicate roll
            bars = [b if b not in bars[:i] else None for i, b in enumerate(bars)]
        if None in bars and refers_to_card:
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
        known_bars = [b for b in bars if b]
        if (known_bars and expected and len(known_bars) < expected == len(items) == len(set(items))
                and [c for c in items if c in known_bars] == known_bars):
            ap.log(event="card_complete_from_view", known=known_bars, completed=items)
            bars = items
        if bars and refers_to_card:          # the card decides the order; code checks the LLM
            if items != [b for b in bars if b]:
                ap.log(event="parse_fix", llm_items=items, card=bars)
            items = [b for b in bars if b]
            exclude = sorted(set(exclude) | (set(present) - set(items)))
        if explicit:
            items = [norm("d3", c.strip()) for c in explicit[1].split(",")]
        elif self.paired:
            if not bars or not all(bars) or (expected is not None and len(bars) != expected) or len(bars) > len(card_words):
                ap.log(event="ordered_card_unresolved", demo=self.demo, expected=expected, card=bars)
                return
            if selection:
                wanted = {norm("d3", c.strip()) for c in selection[1].split(",")}
                items = [c for c in bars if c in wanted]
                if set(items) != wanted:
                    ap.log(event="ordered_card_unresolved", demo=self.demo, selected=sorted(wanted - {None}), card=bars)
                    return
                exclude = sorted(set(exclude) | (set(bars) - wanted))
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

    def parse_steps(self, views: dict, *, after_uncover: bool = False):
        """D2 / D4: the LLM names what to move (fixed vocabulary), code checks it and builds the steps; D5 from text."""
        box_side, move, exclude, notes = None, [], [], None
        if self.blind_demo and self.demo == "d4" and not after_uncover:
            self.d4_before = views.get("camera_front")
            if not self.d4_before:
                raise ScenePlanError("The head camera is required to identify newly uncovered objects")
            self.items = [dict(item_steps("d4", [], None)[0], status="todo", tries=0, since=0, alt=0)]
            self._save(views, "before_uncover")
            return
        if self.demo in ("d2", "d4"):
            visual_order = os.environ.get("AGENT_VISUAL_ORDER") == "1"
            detail = (", each with its plate colour: [{\"object\": \"...\", \"plate\": \"red|blue|yellow|pink\"}] "
                      "(the plate the task assigns it to)") if self.demo == "d2" else " into the brown box"
            vocab = "battery, drink bottle, playing-card box, tissue pack, marker pen" if self.demo == "d2" else \
                "towel, battery, tissue pack, playing-card box, red tape roll, hand towel"
            if self.blind_demo and self.demo == "d2":
                vocab = ", ".join((*BLIND_WASTE_PLATES, "marker pen"))
            context = [{"type": "text", "text": f"Task: {self.task}\nHead camera image:"}]
            if self.blind_demo and self.demo == "d2":
                context[0]["text"] += ("\nName only objects actually visible in the image. Use 'battery' "
                                       "for the larger D-cell and 'AA battery' for a small AA cell. "
                                       "Leave objects out if their identity is uncertain.")
            if after_uncover:
                context = [{"type": "text", "text": f"Task: {self.task}\nHead camera before uncovering:"},
                           image_part(self.d4_before),
                           {"type": "text", "text": "Head camera after uncovering. Compare the two images. Put only "
                            "identifiable newly exposed objects into a visible open brown box. If there is no "
                            "visible brown box, return no move targets and null box_side. Never guess hidden objects."}]
            out = self.llm.ask_json(PARSE_STEPS.format(vocab=vocab, move_detail=detail) + (VISUAL_ORDER if visual_order else ""),
                                    context + self._views(views, ("camera_front",)), max_tokens=3000)
            notes = out.get("notes")
            box_side = out.get("box_side") if out.get("box_side") in ("left", "right") else None
            for m in out.get("move", []):
                if self.demo == "d2" and isinstance(m, dict):
                    n, p = norm_obj(m.get("object", "")), str(m.get("plate", "")).lower()
                    if self.blind_demo:
                        label = str(m.get("object", "")).lower().strip()
                        n = next((name for name in BLIND_WASTE_PLATES if name.lower() == label), None)
                        p = BLIND_WASTE_PLATES.get(n)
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
            if not visual_order:
                key = lambda m: EASY_FIRST.index(m["object"] if isinstance(m, dict) else m) if (m["object"] if isinstance(m, dict) else m) in EASY_FIRST else 9   # noqa: E731
                move = sorted(move, key=key)
            if after_uncover:
                if move and box_side is None:       # a box with nothing newly exposed simply has no packing steps
                    raise ScenePlanError("Uncovered targets were named but no open brown box was identified")
                steps = item_steps("d4", move, box_side)[1:]
                self.items.extend(dict(st, status="todo", tries=0, since=0, alt=0) for st in steps)
                self.d4_before = None
            else:
                self.items = [dict(st, status="todo", tries=0, since=0, alt=0) for st in item_steps(self.demo, move, box_side, self.task or "")]
        else:
            ordered_card = self.single_fold or "card" in self.task.lower()
            order = self.d5_order(views, count=card_count(self.task), strict=self.single_fold) if ordered_card else None
            selection = re.search(r"work only on the (white|pink) towel", self.task.lower())
            if selection and order:
                order = [colour for colour in order if colour == selection[1]]
            if self.single_fold and not order:
                ap.log(event="ordered_card_unresolved", demo=self.demo, expected=card_count(self.task))
                return
            self.items = [dict(st, status="todo", tries=0, since=0, alt=0) for st in d5_steps(self.task, order)]
        moving = {x["c"] for x in self.items}
        self.exclude = [e for e in exclude if e not in moving]
        self.ordered = self.demo == "d5"            # D2 / D4 items in any order (D4: the towel step stays first)
        self.k = 0
        self._save(views, "plan")
        ap.log(event="plan", variant="struct", demo=self.demo, steps=[x["cmds"][0] for x in self.items],
               exclude=self.exclude, box_side=box_side, notes=notes)

    def d5_order(self, views: dict, count=None, strict=False) -> list:
        """Read the towel colours from the actual card in top-to-bottom order."""
        bars, card = [], {}
        head = views.get("camera_front")
        allowed_counts = (count,) if count is not None else (1, 2) if strict else (2,)
        if strict and head:
            # For the two towel colours, use a tailored question on the head image before trying slower crops.
            out = self.llm.ask_json(
                "Read the printed colour-order card. Reply with JSON only.",
                [{"type": "text", "text": "Find the small rectangular paper card on the table. Ignore the large fabric "
                  "towels and the storage box. A white bar has a thin black outline. Read the paper's white and/or pink "
                  f"regions from far (top) to near (bottom). The valid number of regions is {allowed_counts}. "
                  'Reply {"bars": ["white", "pink"]} with only the observed paper regions, or {"bars": []} if unreadable.'}]
                + self._views(views, ("camera_front",)), max_tokens=800)
            answers = out.get("bars")
            order = [d5_colour(b) for b in answers] if isinstance(answers, list) else []
            ap.log(event="card_d5_head", order=order, expected=allowed_counts)
            if len(order) in allowed_counts and all(order) and len(order) == len(set(order)):
                return order
        if head:
            for attempt in range(1, 2 if strict else 3):
                try:
                    os.makedirs(os.path.join(ap.state_dir(), "frames"), exist_ok=True)
                    card = read_card(self.llm, head, os.path.join(ap.state_dir(), "frames", "card_crop.jpg"),
                                     colours=["white", "pink"], expected_bars=count)
                except Exception as exc:
                    card = {"found": False, "error": repr(exc)}
                ap.log(event="card", attempt=attempt, **card)
                bars = [d5_colour(b) for b in (card.get("bars") or [])] if card.get("found") else []
                if len(bars) in allowed_counts and all(bars) and len(bars) == len(set(bars)):
                    return bars
        if strict:
            return []

        # Compatibility path for the previous two-towel tasks with exact known card composition.
        parts = self._views(views, ("camera_front",))
        box = next((t.get("box") for t in (card.get("tries") or []) if t.get("box")), None)
        if box and head:
            try:
                img = Image.open(io.BytesIO(base64.b64decode(head))).convert("RGB")
                crop = card_mod._zoom(img, card_mod._around(box, img.width, img.height, 1.6))
                crop.save(os.path.join(ap.state_dir(), "frames", "card_crop_d5.jpg"))
                parts = [image_part(card_mod._b64(crop))]
            except Exception as exc:
                ap.log(event="card_d5_crop_error", error=repr(exc))
        out = self.llm.ask_json(
            "You read colour-order cards. Reply with JSON only.",
            [{"type": "text", "text": "The card has a white half with a thin black frame and a pink half. "
              "The far edge is the top of the card. Is the pink bar the TOP half or the BOTTOM half of the card? "
              'Reply {"pink": "top|bottom"}.'}] + parts, max_tokens=800)
        order = ["pink", "white"] if str(out.get("pink", "")).lower().startswith("top") else ["white", "pink"]
        ap.log(event="card_d5_fallback", answer=out, order=order, read=bars, zoomed=bool(box))
        return order

    def check(self, views: dict, final: bool = False) -> dict:
        d = self._d()
        qs = {}
        if not final and self.k < len(self.items):
            qs["cur"] = self._done_question(self.k)
            if self.demo in ("d1", "d3"):
                qs["free"] = f"Is the {self.w(self.items[self.k]['c'])} {d['obj']} free to grasp (nothing lying on top of it)?"
                name = f"{self.w(self.items[self.k]['c'])} {d['obj']}"
                qs["here"] = f"Is the {name} visible on the table, in a gripper, or in the target?"
                qs["fallen"] = f"Is the {name} visibly falling off or below the tabletop? Answer no if it is hidden."
            elif self.items[self.k].get("kind") == "item":
                qs["here"] = f"Is the {self.items[self.k]['c']} still on the table top (not fallen to the floor or out of sight)?"
            elif self.demo == "d5":
                t = self.items[self.k]["tq"]
                qs["here"] = f"Is the {t} on the table top, in the brown box or held by a gripper (not on the floor)?"
                qs["fallen"] = f"Is the {t} visibly on the floor or falling below the tabletop? Answer no if hidden."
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
                name = it.get("tq") or (it["c"] if "cmds" in it else f"{self.w(it['c'])} {d['obj']}")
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
        if not isinstance(out.get("answers"), dict) or not out["answers"]:
            # Real Demo1 2026-11-27: one reply came back without answers or "seen"; read as all "no" it would end
            # streaks and could start corrections. Treat it as a failed check instead.
            raise ValueError("check reply without answers")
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
        if fix and fix not in self.exclude_given_up:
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
                if self.paired:
                    reopen = range(i, min((i // 2 + 1) * 2, len(self.items)))
                elif self.demo == "d3":
                    reopen = range(i, len(self.items))
                elif self.demo == "d5":
                    reopen = [j for j in range(i, len(self.items)) if self.items[j].get("towel") == it.get("towel")]
                else:
                    reopen = [i]
                for j in reopen:
                    self.items[j]["status"] = "todo"
                    self.runs.pop(f"keep{j}", None)
                    self.runs.pop(f"undo{j}", None)
                ap.log(event="reopen", item=i, colour=it["c"], reopened=[self.items[j]["c"] for j in reopen])
                self.k = min(self.k, i) if (self.demo in ("d3", "d5") or it.get("first")) else self.k
                self.history.append({"step": it["c"], "result": "disturbed"})
                self.chunks = 0
                if self.paired or self.single_fold:
                    self.runs.pop("cur", None)
                    self.runs.pop("gone", None)
                    return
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
        gone = a.get("fallen", False) if self.demo in ("d1", "d3") or self.single_fold else "here" in a and not a["here"]
        if self._streak("gone", gone) >= ap.CONFIRM:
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
            if self.d4_before and it["kind"] == "towel":
                self.parse_steps(views, after_uncover=True)
            self._next()
            return
        if self.demo == "d1" and self.ordered:
            # A hidden lower roll can still be on the bench. Expose it before
            # issuing a grab, and preserve the order of placement in the box.
            top = norm(self.demo, (r["on_top"] or {}).get(it["c"], "none") or "none")
            later = [x["c"] for x in self.items[self.k + 1:] if x["status"] == "todo" and x["c"] not in self.exclude]
            blocker, by_depth = None, False
            if not a.get("free", True) and top in later:
                blocker = top
            elif not a.get("here", True) and not a.get("free", True) and later:
                raised = raised_tapes(views.get("camera_front"), self.state or {}, [self.w(c) for c in later])
                blocker = next((c for c in later if self.w(c) in raised), None)
                by_depth = blocker is not None
            streak = 0
            if blocker:
                streak = it.get("cover_streak", 0) + 1 if it.get("cover_top") == blocker else 1
            it["cover_top"], it["cover_streak"] = blocker, streak
            if blocker and streak >= ap.CONFIRM and blocker != it.get("cover_attempted"):
                self.fix = (f"put the {self.w(blocker)} tape roll on an empty part of the table" if by_depth else
                            d["clear_top"].format(top=self.w(blocker), c=self.w(it["c"])))
                self.fix_kind = "clear"
                it["cover_attempted"] = blocker
                self.chunks = 0
                self.recoveries += 1
                ap.log(event="corrective", command=self.fix, reason="raised roll over hidden target" if by_depth else "covered")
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
        patience = it.get("patience", ITEM_PATIENCE_FREE if free else ITEM_PATIENCE)
        if self.chunks >= patience * (1 + it["tries"]):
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
        self.k = next((i for i, x in enumerate(self.items) if x["status"] == "todo"
                       and (not self.paired or i % 2 == 0 or self.items[i - 1]["status"] == "done")), len(self.items))
        if self.single_fold and any(x["status"] != "done" for x in self.items[:self.k]):
            self.k = len(self.items)
        self.runs.pop("cur", None)
        self.chunks, self.since_check = 0, 0
        if self.k < len(self.items):
            self.items[self.k]["since"] = 0

    def _take_external(self):
        """A pickup check by the relay (a fresh look right after the lift) is decisive: a roll other than the current
        one goes straight back on the table, without waiting for a second regular check (real Demo1, 2026-11-27:
        the second check took 46.6 s while the right gripper carried the red roll)."""
        while self.external:
            kind, colour = self.external.pop(0)
            if kind == "dropped":                # the relay released that roll in place: nothing left to correct
                for key in [x for x in self.runs if x.startswith("holds")]:
                    self.runs.pop(key)
                ap.log(event="external_dropped", colour=colour)
                continue
            if kind != "wrong_roll" or self.fix or self.k >= len(self.items) or colour == self.items[self.k]["c"]:
                continue
            j = next((i for i, x in enumerate(self.items) if x["c"] == colour and x["status"] == "todo"), None)
            for key in [x for x in self.runs if x.startswith("holds")]:
                self.runs.pop(key)
            if j is None and colour not in self.exclude:
                continue                       # a roll already packed cannot be in the gripper: a misreading
            if j is None:
                self.fix, self.fix_kind = f"put the {self.w(colour)} tape roll back on the table", "exclude"
            elif self.ordered:
                self.fix_colour = colour
                self.fix, self.fix_kind = f"put the {self.w(colour)} tape roll back on the table", "order"
            else:
                ap.log(event="follow_held", was=self.items[self.k]["c"], now=colour, source="pickup check")
                self.items.insert(self.k, self.items.pop(j))
                self.items[self.k]["since"] = 0
                self.chunks = 0
                continue
            ap.log(event="corrective", command=self.fix, reason="pickup check: another roll held")
            self.chunks = 0
            self.recoveries += 1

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
            elif self.chunks >= EXCLUDE_PATIENCE:
                ap.log(event="corrective_done", reason="gave up undo", command=self.fix)
                if self.fix:
                    self.exclude_given_up.add(self.fix)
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
                ap.log(event="struct_fallback", reason="no structured template: super agent")
        if self.demo is None:
            return super().instruction_for(req, last_idle)
        self.n_req += 1
        views = req.get("views") or {}
        self.state = req.get("state")
        if self.task is None:
            self.task = req.get("instruction") or ""
            self.paired = self.demo == "d3" and paired_cube_task(self.task)
            self.single_fold = self.demo == "d5" and single_fold_card_task(self.task)
            self.warmup = ap.WARMUP_CHUNKS
            os.makedirs(os.path.join(ap.state_dir(), "frames"), exist_ok=True)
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
            if self.paired or self.single_fold:
                self.warmup = 1
                return ap.HOME if ap.NO_HOME else "conformance check"
            return self.task
        self.chunks += 1
        self.since_check += 1
        self._take_external()
        self._refresh_hold()       # a correction from a relay verdict ends any placement hold at once
        if self.chunks > ap.MIN_CHUNKS and (self.since_check >= ap.VERIFY_EVERY or (last_idle and self.since_check >= 2)):
            self.since_check = 0
            if self.k >= len(self.items):
                if self._finish_struct(views):
                    self.hold_reason = None
                    return ap.HOME
            else:
                r = self.check(views)
                self._clear_fix(r)
                self._apply(views, r)
            self._refresh_hold()
        if self.confirm_hold and not self.fix and self.k < len(self.items) and 0 < self.runs.get("cur", 0) < ap.CONFIRM:
            # The first view already shows this step complete. Pause the old
            # motion and confirm on the next camera observation.
            self.since_check = ap.VERIFY_EVERY
            if self.sent != "conformance check":
                ap.log(event="confirm_hold", step=self.k, item=self.items[self.k]["c"])
            self.sent = "conformance check"
            return self.sent
        if self.k >= len(self.items) and not self.fix:
            self.since_check = max(self.since_check, ap.VERIFY_EVERY - 2)   # look again soon for the final check
            if self.paired or self.single_fold:
                target = "pink plate" if self.paired else "brown box"
                instr = f"move both empty grippers clear of the {target}" if ap.NO_HOME else "conformance check"
            else:
                instr = self.sent or self.task
        else:
            instr = self.command() if self.k < len(self.items) or self.fix else self.task
        if instr != self.sent:
            ap.log(event="send", step=self.k, instruction=instr, proprio=ap.proprio(self.state))
            self.step_start_head = views.get("camera_front")
        self.sent = instr
        return instr

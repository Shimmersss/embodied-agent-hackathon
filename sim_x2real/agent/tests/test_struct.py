"""Offline checks of the struct agent (fake LLM and card reader, no sim).

Run: AGENT_SRC=<sim_x2real/agent> python test_struct.py      (default AGENT_SRC = the 4090 path)
"""
import importlib
import os
import sys
import tempfile
from unittest.mock import patch

import numpy as np

sys.path.insert(0, os.environ.get("AGENT_SRC", "/home/chase/LZX/shida/agent"))
D1 = "Put the tape rolls into the brown box in the colour order shown on the card, from top to bottom. Do not put in any roll whose colour is not on the card."
D3 = "Stack the cubes on the pink plate in the colour order shown on the card: the top bar of the card is the bottom of the tower."


class FakeLLM:
    calls, seconds = 0, 0.0

    def __init__(self, parse, answer):
        self.parse_out, self.answer = parse, answer      # answer(question_ids, n) -> answers dict (+ on_top)
        self.n = 0
        self.systems = []

    def ask_json(self, system, content, **kw):
        self.calls += 1
        text = content[0]["text"] if isinstance(content, list) else str(content)
        if "into a checklist" in system:
            self.systems.append("parse")
            return self.parse_out
        if "yes / no questions" in system:
            self.systems.append("check")
            ids = [ln.split(":")[0].strip("- ").strip() for ln in text.splitlines() if ln.startswith("- ")]
            self.n += 1
            a = self.answer(ids, self.n)
            if "here" in ids and not getattr(self.answer, "sets_here", False):
                a["here"] = True                       # objects stay on the table unless a test says otherwise
            return {"answers": {k: v for k, v in a.items() if k not in ("on_top", "in_target")}, "on_top": a.get("on_top", {}),
                    "in_target": a.get("in_target", []), "seen": "fake"}
        self.systems.append("other:" + system[:30])
        return {"steps": [{"instruction": "x", "done_when": "y"}], "complete": True, "status": "progressing"}


def state():
    z = np.r_[np.zeros(6), 0.0]
    return {"follow1_pos": z, "follow2_pos": z}


def load(parse, answer, card_bars):
    os.environ.update(AGENT_VARIANT="struct", AGENT_DIR=tempfile.mkdtemp(), AGENT_WARMUP_CHUNKS="1", AGENT_DONE_FILE="",
                      AGENT_VERIFY_EVERY="2", AGENT_MIN_CHUNKS="1", AGENT_NO_HOME="1", AGENT_CALM="1",
                      AGENT_ITEM_PATIENCE="12", AGENT_STRUCT_DEMOS="all")
    import agent_proxy
    importlib.reload(agent_proxy)
    import agent_super
    importlib.reload(agent_super)
    import agent_struct
    importlib.reload(agent_struct)
    agent_proxy.Agent._save = lambda self, views, tag: None
    agent_struct.read_card = lambda llm, img, path=None, **kw: {"found": bool(card_bars), "bars": card_bars}
    fake = FakeLLM(parse, answer)
    agent_proxy.DeepSeek = lambda *a, **k: fake
    return agent_proxy, agent_proxy.make_agent(), fake


def drive(a, task, n):
    sent = []
    for _ in range(n):
        inst = a.instruction_for({"instruction": task, "views": {"camera_front": "x"}, "state": state()}, False)
        if not sent or sent[-1] != inst:
            sent.append(inst)
    return sent


# 1. D1: the card decides the order (LLM item list is overruled), a look-alike seen on the table is excluded,
#    every roll needs two "yes" in a row, then the final check needs two clean looks -> done
done_after = {}


def ans1(ids, n):
    out = {}
    for k in ids:
        if k == "cur":
            out[k] = n % 3 != 1            # yes, yes after a no -> each roll takes ~3 checks
        elif k.startswith("keep"):
            out[k] = True
        elif k == "free":
            out[k] = True
        else:
            out[k] = False
    return out


ap, a, fake = load({"items": ["black", "red"], "exclude": [], "present": ["red", "black", "ochre", "purple", "orange"]},
                   ans1, ["vivid red", "deep black", "earth yellow / ochre", "lavender purple"])
sent = drive(a, D1, 80)
print("1 D1:", sent)
assert [x["c"] for x in a.items] == ["red", "black", "yellow", "purple"] and a.exclude == ["orange"]
assert sent[:4] == ["put the red tape roll into the brown box", "put the black tape roll into the brown box",
                    "put the earth-yellow tape roll into the brown box", "put the light purple tape roll into the brown box"], sent
assert a.done and sent[-1] == "Return both arms to the home position."

# 2. D3: referee takes the top cube off after three layers -> green (layer 3) reopened, tower resumes from green
state2 = {"layers": 0, "disturbed": False}


def ans2(ids, n):
    out = {}
    for k in ids:
        if k == "cur":
            out[k] = True
        elif k.startswith("keep"):
            i = int(k[4:])
            out[k] = not (state2["disturbed"] and i == 2 and n < 30)
        else:
            out[k] = k == "free"
    if sum(1 for k in ids if k.startswith("keep")) == 3 and not state2["disturbed"]:
        state2["disturbed"] = True
    return out


ap, a, fake = load({"items": ["red", "yellow", "green", "blue"], "exclude": [], "present": ["red", "yellow", "green", "blue"]},
                   ans2, ["red", "bright yellow", "green", "blue"])
sent = drive(a, D3, 60)
print("2 D3:", sent)
assert sent[0] == "put the red cube onto the pink plate" and "stack the yellow cube on top of the red cube" in sent
i_green = [i for i, s in enumerate(sent) if s == "stack the green cube on top of the yellow cube"]
assert len(i_green) == 2, "green must be sent again after the referee took it off"

# 3. a look-alike in the gripper twice -> corrective command, then back to the current roll when it is clear
state3 = {"n": 0}


def ans3(ids, n):
    held = 3 <= n <= 6
    return {k: (held if k == "held_orange" else (k == "free")) for k in ids}


ap, a, fake = load({"items": ["red"], "exclude": ["orange"], "present": ["red", "orange"]}, ans3, ["red"])
sent = drive(a, "Put the tape rolls into the brown box in the colour order shown on the card.", 30)
print("3 look-alike:", sent)
assert "put the orange tape roll back on the table" in sent
assert sent[2] == "put the red tape roll into the brown box"   # resumes the current roll

# 4. A covered roll stays in the plan while hidden. Clear the confirmed blocker and resume.
def ans4(ids, n):
    out = {k: False for k in ids}
    out["free"] = n > 12
    out["here"] = n > 12
    out["on_top"] = {"purple": "red"}
    return out


ans4.sets_here = True
ap, a, fake = load({"items": ["purple", "red"], "exclude": [], "present": ["purple", "red"]}, ans4, ["purple", "red"])
sent = drive(a, D1, 40)
print("4 covered:", sent)
assert "take the red tape roll off the light purple tape roll and put it on the table" in sent
assert sent[-1].startswith("put the light purple tape roll") or sent[-1].startswith("pick up the light purple")
assert a.items[0]["status"] == "todo"

# 5. a task struct does not know -> the super agent (its own prompts), no struct parse
ap, a, fake = load({}, lambda ids, n: {}, [])
sent = drive(a, "Pour the water into the glass.", 6)
print("5 fallback:", fake.systems[:3])
assert "parse" not in fake.systems and a.demo is None
# 6. D1: WALLX holds the black roll while the red one is asked for -> follow it (two looks), then back to red
def ans6(ids, n):
    out = {k: (k == "free" or k.startswith("keep")) for k in ids}
    if "holds1" in ids and n in (2, 3):
        out["holds1"] = True
    if n >= 4 and "cur" in ids and n in (4, 5):
        out["cur"] = True                     # the black roll goes in
    return out


ap, a, fake = load({"items": ["red", "black"], "exclude": [], "present": ["red", "black"]}, ans6, [])
sent = drive(a, "Put the red and the black tape rolls into the brown box.", 14)       # no order required
print("6 follow held:", sent, [(x["c"], x["status"]) for x in a.items])
assert sent[:3] == ["put the red tape roll into the brown box", "put the black tape roll into the brown box",
                    "put the red tape roll into the brown box"]
assert a.items[0]["c"] == "black" and a.items[0]["status"] == "done"
# 7. ordered task (card): a later roll in the gripper must go back on the table; the order is kept, no skipping
def ans7(ids, n):
    out = {k: (k == "free" or k.startswith("keep")) for k in ids}
    if "holds1" in ids and n in (2, 3, 4):
        out["holds1"] = True
    return out


ap, a, fake = load({"items": ["red", "black"], "exclude": [], "present": ["red", "black"]}, ans7, ["red", "black"])
sent = drive(a, D1, 40)
print("7 ordered:", sent)
assert sent[:3] == ["put the red tape roll into the brown box", "put the black tape roll back on the table",
                    "put the red tape roll into the brown box"]
assert [x["c"] for x in a.items] == ["red", "black"] and a.ordered
assert not any("black tape roll into" in x for x in sent), "never asks for black before red is in"
# 8. an unexpected roll in the box (the look-alike, called "yellow" by the model) -> take it out, then go on
def ans8(ids, n):
    out = {k: (k == "free" or k.startswith("keep")) for k in ids}
    out["cur"] = n in (1, 2)                       # black goes in first
    out["in_target"] = ["black"] + (["pale yellow"] if 4 <= n <= 6 else [])
    return out


ap, a, fake = load({"items": ["black", "purple", "yellow"], "exclude": ["orange"], "present": ["black", "purple", "yellow", "orange"]},
                   ans8, ["black", "purple", "yellow"])
sent = drive(a, D1, 24)
print("8 extra in box:", sent)
assert "take the earth-yellow tape roll out of the brown box and put it on the table" in sent
assert sent[-1].startswith("put the light purple tape roll") or sent[-1].startswith("pick up the light purple")
# 9. D2: short one-object commands from the parsed plate assignment; the marker pen is watched
D2T = ("Sort each item onto the plate of the matching colour: recyclables (drink bottle, playing-card box) on the blue plate, "
       "hazardous waste (battery) on the red plate, other waste (tissue pack) on the yellow plate. The bottle must stand "
       "upright. Do not move the marker pen.")


def ans9(ids, n):
    out = {k: k.startswith("keep") for k in ids}
    out["cur"] = n % 4 in (1, 2)                  # each object confirmed by two looks in a row
    out["held_marker pen"] = n in (3, 4)
    return out


ap, a, fake = load({"move": [{"object": "small black battery", "plate": "red"}, {"object": "drink bottle", "plate": "blue"},
                             {"object": "playing card box", "plate": "blue"}, {"object": "tissue", "plate": "yellow"}],
                    "exclude": ["marker pen"], "box_side": None}, ans9, [])
sent = drive(a, D2T, 40)
print("9 D2:", sent)
assert a.demo == "d2" and [x["c"] for x in a.items] == ["battery", "tissue pack", "playing-card box", "drink bottle"]   # easiest first
assert sent[0] == "put the battery onto the red plate"
assert "put the drink bottle upright onto the blue plate" in sent and "put the marker pen back on the table" in sent
assert all(len(x.split()) <= 12 for x in sent if x != ap.HOME)

# 10. D4: towel first (to the side away from the box), then items; the referee covering again reopens the towel step
D4T = "Lift the towel off and leave it on one side of the table, then put all four uncovered items into the brown box."
st10 = {"covered_again": False}


def ans10(ids, n):
    out = {k: k.startswith("keep") for k in ids}   # undo* -> False: nothing undone
    out["cur"] = n in (1, 2, 5, 6, 9, 10)
    if 7 <= n <= 8:
        out["undo0"] = True                        # referee put the towel back
    return out


ap, a, fake = load({"move": ["battery", "tissue pack", "playing-card box", "red tape roll"], "exclude": [], "box_side": "left"}, ans10, [])
sent = drive(a, D4T, 40)
print("10 D4:", sent)
assert sent[0] == D4T, sent[0]
assert sent[1] == "put the battery into the brown box"
assert sent.count(D4T) == 2, "towel step reopened after the referee"
# 10b. round 8 d4c6: one unsure look (a cautious "no" to a "still fine?" question used to count) must not reopen it;
#      the towel step is re-checked by asking for the problem, and one "yes" is not enough either
def ans10b(ids, n):
    out = {k: k.startswith("keep") for k in ids}
    out["cur"] = n in (1, 2, 5, 6, 9, 10)
    if n == 7:
        out["undo0"] = True
    return out


ap, a, fake = load({"move": ["battery", "tissue pack", "playing-card box", "red tape roll"], "exclude": [], "box_side": "left"}, ans10b, [])
sent = drive(a, D4T, 40)
print("10b D4 one unsure look:", sent)
assert sent.count(D4T) == 1

# 11. D5: spread -> fold -> fold again -> into the box, strictly in that order
D5T = "Spread the towel flat, fold it in half twice, then put the folded towel into the brown box."
ap, a, fake = load({}, lambda ids, n: {**{k: k.startswith("keep") for k in ids}, "cur": n % 4 in (1, 2)}, [])
sent = drive(a, D5T, 40)
print("11 D5:", sent)
assert sent[:4] == ["spread the towel flat on the table", "fold the towel in half", "fold the towel in half again",
                    "put the folded towel into the brown box"]
assert "parse" not in fake.systems                   # D5 steps come from the task text, no LLM parse
for task, expected in [
    ("Fold the towel in half once.", "fold the towel in half"),
    ("Fold only the pink towel in half once. Do not move the white towel.", "fold the pink towel in half"),
]:
    ap, a, _ = load({}, lambda ids, n: {"cur": False}, [])
    sent = drive(a, task, 6)
    assert [item["cmds"][0] for item in a.items] == [expected], sent

# 12. Two observations of a roll below the table allow advancing to the next roll.
def ans12(ids, n):
    out = {k: (k == "free" or k.startswith("keep")) for k in ids}
    out["here"] = n not in (2, 3)
    out["fallen"] = n in (2, 3)
    return out


ans12.sets_here = True
ap, a, fake = load({"items": ["red", "black"], "exclude": [], "present": ["red", "black"]}, ans12, ["red", "black"])
sent = drive(a, D1, 12)
print("12 lost roll:", sent, [(x["c"], x["status"]) for x in a.items])
assert a.items[0]["status"] == "lost" and sent[:2] == ["put the red tape roll into the brown box", "put the black tape roll into the brown box"]

# 12b. D3: a lost middle cube -> the next one goes on the last cube still in the tower
ap, a, fake = load({"items": ["red", "yellow", "green"], "exclude": [], "present": ["red", "yellow", "green"]}, ans12, ["red", "yellow", "green"])
a.demo = "d3"
a.items = [{"c": c, "status": st, "tries": 0, "since": 0, "alt": 0} for c, st in (("red", "done"), ("yellow", "lost"), ("green", "todo"))]
a.k = 2
print("12b tower:", a.command())
assert a.command() == "stack the green cube on top of the red cube"

def occluded_cube(ids, _n):
    return dict.fromkeys(ids, False)


occluded_cube.sets_here = True
ap, a, _ = load({"items": ["red", "yellow"], "exclude": [], "present": ["red", "yellow"]}, occluded_cube, ["red", "yellow"])
sent = drive(a, D3, 16)
assert a.k == 0 and a.items[0]["status"] == "todo", sent
a.items[0]["status"] = "lost"
a._next()
assert a.command() == "put the yellow cube onto the pink plate"
assert a._done_question(1) == "Is the yellow cube resting on the pink plate as the bottom cube of the tower?"

# 13. the only object is lost -> never "complete"; when it is seen on the table again it is taken up again
def ans13(ids, n):
    out = {k: (k == "free" or k.startswith("keep")) for k in ids}
    out["here"] = n not in (1, 2)
    out["fallen"] = n in (1, 2)
    for k in ids:
        if k.startswith("back"):
            out[k] = n >= 6
    return out


ans13.sets_here = True
ap, a, fake = load({"items": ["red"], "exclude": [], "present": ["red"]}, ans13, [])
sent = drive(a, "Put the red tape roll into the brown box.", 24)
print("13 lost then back:", sent, [(x["c"], x["status"]) for x in a.items], "done", a.done)
assert not a.done and "final" not in fake.systems
assert a.items[0]["status"] == "todo" and sent[-1].endswith("brown box")
# 14. D5, two towels in the card's order (the team's D5). The card reader gives the real shades; the white towel's
#     spread step is not re-checked once it is folded (a folded towel is not "spread flat"), so it never reopens.
D5TWO = ("Following the colour card from top to bottom, take the towels one at a time: spread the towel flat, fold "
         "it in half twice, then put it into the brown box.")
asked = []


def ans14(ids, n):
    asked.append(list(ids))
    return {**{k: k.startswith("keep") for k in ids}, "cur": n % 4 in (1, 2)}


ap, a, fake = load({}, ans14, ["cream white", "peach pink"])
sent = drive(a, D5TWO, 80)
print("14 D5 two towels:", sent)
assert sent[:8] == ["spread the white towel flat on the table", "fold the white towel in half", "fold the white towel in half again",
                    "put the folded white towel into the brown box", "spread the pink towel flat on the table",
                    "fold the pink towel in half", "fold the pink towel in half again", "put the folded pink towel into the brown box"], sent
later = [ids for ids in asked if "undo1" in ids]
assert later and all("undo0" not in ids for ids in later), "spread re-checked after the fold"
# 14b. the reader sees only the pink bar (white on white paper): one direct question decides; pink on top -> pink first
ap, a, fake = load({}, ans14, ["pink"])
orig = fake.ask_json
fake.ask_json = lambda system, content, **kw: {"pink": "top", "confidence": "high"} \
    if "Is the pink bar the TOP half" in (content[0]["text"] if isinstance(content, list) else "") else orig(system, content, **kw)
sent = drive(a, D5TWO, 6)
print("14b D5 pink bar only:", sent)
assert sent[0] == "spread the pink towel flat on the table"
# 14b2. d5t1: the reader read no bar at all -> the same question decides (no silent default)
ap, a, fake = load({}, ans14, [])
orig = fake.ask_json
fake.ask_json = lambda system, content, **kw: {"pink": "top", "confidence": "medium"} \
    if "Is the pink bar the TOP half" in (content[0]["text"] if isinstance(content, list) else "") else orig(system, content, **kw)
sent = drive(a, D5TWO, 6)
print("14b2 D5 no bar read:", sent)
assert sent[0] == "spread the pink towel flat on the table"
# 14c. the white towel falls to the floor during its fold: its remaining steps are given up, the pink towel follows
def ans14c(ids, n):
    out = {**{k: k.startswith("keep") for k in ids}, "cur": n in (1, 2)}
    out["here"] = n not in (3, 4)
    return out


ans14c.sets_here = True
ap, a, fake = load({}, ans14c, ["white", "pink"])
sent = drive(a, D5TWO, 16)
print("14c D5 towel lost:", sent, [(x["c"], x["status"]) for x in a.items])
assert [x["status"] for x in a.items[:4]] == ["done", "lost", "lost", "lost"] and sent[2] == "spread the pink towel flat on the table"
# 15. printed tape card (photo test 2026-11-25): a bar whose word maps to none of our colours, or that repeats a
#     colour, is filled from the roll on the table no other bar claims -- never dropped (its roll would be excluded)
P15 = {"items": ["red", "black", "yellow", "purple"], "exclude": [], "present": ["red", "black", "yellow", "purple"]}
ans15 = lambda ids, n: {k: k.startswith("keep") or k == "free" for k in ids}   # noqa: E731
for bars in (["dark red", "black", "ochre", "aubergine"], ["deep red", "black", "earth yellow", "black-ish purple"]):
    ap, a, fake = load(P15, ans15, bars)
    sent = drive(a, D1, 3)
    print("15 card", bars, "->", [x["c"] for x in a.items], "exclude", a.exclude)
    assert [x["c"] for x in a.items] == ["red", "black", "yellow", "purple"] and "purple" not in a.exclude
# 16. d4c1: towel only, no box in the task -> still D4 (struct), one towel step with the organiser's sentence
D4C1 = "Lift the towel off and leave it on one side of the table."
ap, a, fake = load({"move": [], "exclude": [], "box_side": "left"}, lambda ids, n: {k: k.startswith("keep") for k in ids}, [])
sent = drive(a, D4C1, 4)
print("16 d4c1:", a.demo, [x["c"] for x in a.items], sent[:1])
assert a.demo == "d4" and [x["c"] for x in a.items] == ["towel"] and sent[0] == D4C1
assert "everything it covered" in a._done_question(0) and "battery" not in a._done_question(0)
# A cropped card must not exclude a fourth colour when the task explicitly
# requires four and the full-image order agrees with the visible bars.
explicit_four = D1.replace("the tape rolls", "all four tape rolls")
ap, a, fake = load(P15, ans15, ["red", "black", "yellow"])
drive(a, explicit_four, 3)
assert [x["c"] for x in a.items] == ["red", "black", "yellow", "purple"] and "purple" not in a.exclude
ap, a, fake = load(P15, ans15, ["black", "red", "yellow"])
drive(a, explicit_four, 3)
assert [x["c"] for x in a.items] == ["black", "red", "yellow"] and "purple" in a.exclude
# Current D3: an odd final cube gets its own base and the first pair alone reopens.
D3_PAIRS = "Read the colour card. Stack the cubes in pairs on the pink plate. Read exactly 3 colour bars."
ap, a, fake = load({"present": ["red", "green", "blue"]}, lambda ids, n: {}, ["red", "green", "blue"])
assert drive(a, D3_PAIRS, 1)[0] == "put the red cube on the left side of the pink plate"
a.k = 1
assert a.command() == "stack the green cube on top of the red cube"
a.k = 2
assert a.command() == "put the blue cube on the right side of the pink plate"
for item in a.items:
    item["status"] = "done"
for _ in range(ap.CONFIRM):
    a._apply({}, {"answers": {"keep1": False, "cur": True}})
assert a.k == 1 and [item["status"] for item in a.items] == ["done", "todo", "done"]

# Current D5: one fold per colour, a released-box confirmation and no colour guess for an unreadable card.
D5_ONCE = "The towels start flat. Read the colour card. Fold each towel in half once, then put it in the brown box."
ap, a, fake = load({}, lambda ids, n: {}, ["pink", "white"])
assert drive(a, D5_ONCE, 1) == ["fold the pink towel in half once on the table"]
assert [item["c"] for item in a.items] == ["pink fold1", "pink box", "white fold1", "white box"]
a.items[0]["status"] = "done"
a._next()
assert a.command() == "put the folded pink towel fully inside the brown box"
assert "no part hanging" in a._done_question(a.k)
for _ in range(ap.CONFIRM):
    a._apply({}, {"answers": {"undo0": True, "cur": True}})
assert a.k == 0 and all(item["status"] == "todo" for item in a.items)
ap, a, fake = load({}, lambda ids, n: {}, ["pink"])
assert drive(a, D5_ONCE + " Read exactly 1 colour bar.", 1) == ["fold the pink towel in half once on the table"]
assert len(a.items) == 2
ap, a, fake = load({}, lambda ids, n: {}, [])
assert drive(a, D5_ONCE, 2) == [ap.HOME] and not a.items

# Original rigs: D3 C1 has no card, D3 C2 selects two colours on a four-bar card,
# and D5 C3 has one towel with a visual preparation step.
ap, a, fake = load({"present": ["red", "yellow"]}, lambda ids, n: {}, [])
assert drive(a, "Stack the cubes in pairs on the pink plate. Follow this colour sequence: red, yellow.", 1) == [
    "put the red cube on the center of the pink plate"]
ap, a, fake = load({"present": ["red", "yellow", "green", "blue"]}, lambda ids, n: {},
                   ["red", "yellow", "green", "blue"])
intro = "Stack the cubes in pairs on the pink plate. Read exactly 4 colour bars."
assert drive(a, intro + " Use only these cube colours: green, blue.", 1) == [
    "put the green cube on the center of the pink plate"]
assert a.exclude == ["red", "yellow"]
with patch.dict(os.environ, {"AGENT_D3_PLATE_CHECK": "contained"}):
    assert "anywhere inside its rim" in a._done_question(0)
    assert a.command() == "put the green cube on the center of the pink plate"
ap, a, fake = load({}, lambda ids, n: {}, ["white", "pink"])
instructions = D5_ONCE + " Work only on the white towel. If the selected towel starts crumpled, spread it flat before the single fold."
assert drive(a, instructions, 1) == ["spread the white towel flat on the table"]
assert [item["c"] for item in a.items] == ["white spread", "white fold1", "white box"]

with patch.dict(os.environ, {"AGENT_D5_CORNER_CHECK": "1"}):
    ap, a, fake = load({}, lambda ids, n: {}, ["white", "pink"])
    assert drive(a, D5_ONCE + " Work only on the white towel.", 1) == [
        "grip the two near corners of the white towel and lift them together"]
    assert [item["c"] for item in a.items] == ["white grip", "white fold1", "white box"]
    assert "both corners off the table" in a._done_question(0)
    a.items[0]["status"] = "done"
    a._next()
    assert a.command() == "fold the held edge of the white towel over the opposite edge and release it on the table"
    for _ in range(ap.CONFIRM):
        a._apply({}, {"answers": {"undo0": True}})
    assert a.k == 0 and a.items[0]["status"] == "todo"

with patch.dict(os.environ, {"AGENT_CONFIRM_HOLD": "1"}):
    two_rolls = {"items": ["red", "black"], "present": ["red", "black"]}
    def confirm_or_resume(ids, n):
        return {k: k.startswith("keep") or (k == "cur" and n in (1, 3, 4)) for k in ids}

    ap, a, fake = load(two_rolls, confirm_or_resume, ["red", "black"])
    sent = drive(a, D1, 12)
    assert sent[:5] == ["put the red tape roll into the brown box", "conformance check",
                        "put the red tape roll into the brown box", "conformance check",
                        "put the black tape roll into the brown box"], sent

with patch.dict(os.environ, {"AGENT_VISUAL_ORDER": "1"}):
    moves = [{"object": "playing-card box", "plate": "blue"}, {"object": "battery", "plate": "red"}]
    ap, a, fake = load({"move": moves}, lambda ids, n: {}, [])
    sent = drive(a, "Sort the playing-card box and the battery onto their matching plates.", 1)
    assert sent == ["put the playing-card box onto the blue plate"], sent
    assert [item["c"] for item in a.items] == ["playing-card box", "battery"]

with patch.dict(os.environ, {"AGENT_BLIND_DEMO": "1"}):
    d4 = "Lift the large towel off. Pack the newly uncovered objects into the brown box."
    ap, a, fake = load({"move": ["battery"], "box_side": "left"}, lambda ids, n: {}, [])
    assert a.instruction_for({"instruction": d4, "views": {"camera_front": "YQ=="}}, False).startswith("lift the towel")
    assert [item["c"] for item in a.items] == ["towel"] and not fake.systems
    ask = fake.ask_json

    def compare_frames(system, content, **kwargs):
        images = [item["image_url"]["url"] for item in content if item["type"] == "image_url"]
        assert images == ["data:image/jpeg;base64,YQ==", "data:image/jpeg;base64,Yg=="], images
        return ask(system, content, **kwargs)

    fake.ask_json = compare_frames
    for _ in range(ap.CONFIRM):
        a._apply({"camera_front": "Yg=="}, {"answers": {"cur": True}})
    assert a.items[0]["status"] == "done" and a.command() == "put the battery into the brown box"

    moves = [{"object": "AA battery", "plate": "blue"}, {"object": "aluminum can"},
             {"object": "paper ball"}, {"object": "marker pen", "plate": "red"}]
    ap, a, fake = load({"move": moves}, lambda ids, n: {}, [])
    drive(a, "Sort the visible waste onto the matching plates.", 1)
    assert {item["cmds"][0] for item in a.items} == {
        "put the AA battery onto the red plate", "put the aluminum can onto the blue plate",
        "put the paper ball onto the yellow plate",
    }

    for box_side, raises in (("left", False), (None, True)):       # a visible box with nothing exposed is a finish
        ap, a, fake = load({"move": [] if box_side else ["battery"], "box_side": box_side}, lambda ids, n: {}, [])
        a.instruction_for({"instruction": d4, "views": {"camera_front": "YQ=="}}, False)
        try:
            for _ in range(ap.CONFIRM):
                a._apply({"camera_front": "Yg=="}, {"answers": {"cur": True}})
        except ValueError as exc:
            assert raises and type(exc).__name__ == "ScenePlanError", exc
        else:
            assert not raises and [item["c"] for item in a.items] == ["towel"] and a.d4_before is None

    for absent in (True, False):
        ap, a, fake = load({"items": ["red"], "present": ["red"], "card_absent": absent, "tape_count": 1},
                           lambda ids, n: {}, [])
        a.instruction_for({"instruction": D1, "views": {"camera_front": "Yg=="}}, False)
        assert bool(a.items) == absent

# AGENT_FAST_RECHECK (real Demo1, 2026-11-27): a first "placed" or "holding a later roll" verdict asks the relay to
# hold still and is re-checked on the very next request; a confirmed pickup also gets a check of which roll is held.
with patch.dict(os.environ, {"AGENT_FAST_RECHECK": "1"}):
    req = {"instruction": D1, "views": {"camera_front": "x"}, "state": state()}

    def first_yes(ids, n):
        return {"cur": n >= 2, "free": True, "fallen": False}

    def until(a, fake, cond, limit=20):
        for _ in range(limit):
            if cond():
                return
            a.instruction_for(req, False)
        raise AssertionError("condition not reached")

    ap, a, fake = load({"items": ["red", "black"]}, first_yes, ["red", "black"])
    ap.VERIFY_EVERY = 6
    checks = lambda: fake.systems.count("check")                     # noqa: E731
    a.instruction_for(req, False)                                    # plan
    until(a, fake, lambda: checks() == 2)                            # the second regular look says "placed"
    assert a.hold_reason == "placement", a.hold_reason
    a.instruction_for(req, False)                                    # confirmed on the next request, not 6 later
    assert checks() == 3 and a.hold_reason is None and a.items[0]["status"] == "done", (checks(), a.hold_reason)

    def wrong_roll(ids, n):
        return {"cur": False, "free": True, "fallen": False, "holds1": n == 1}

    ap, a, fake = load({"items": ["red", "black"]}, wrong_roll, ["red", "black"])
    ap.VERIFY_EVERY = 6
    a.instruction_for(req, False)
    until(a, fake, lambda: fake.systems.count("check") == 1)        # a regular look sees black held once
    assert a.hold_reason == "wrong_roll", a.hold_reason
    sent = a.instruction_for(req, False)                             # the next request looks again: no longer held
    assert a.hold_reason is None and not sent.startswith("put the black tape roll back"), sent

    # The relay's pickup check is decisive: one verdict puts a later roll back at once, no second regular check.
    ap, a, fake = load({"items": ["red", "black"]}, lambda ids, n: {"cur": False, "free": True}, ["red", "black"])
    ap.VERIFY_EVERY = 6
    a.instruction_for(req, False)
    a.external.append(("wrong_roll", "black"))
    sent = a.instruction_for(req, False)
    assert sent == "put the black tape roll back on the table" and a.fix_kind == "order", (sent, a.fix_kind)
    assert fake.systems.count("check") == 0 and not a.external
    a.fix = a.fix_kind = a.fix_colour = None
    a.external += [("wrong_roll", "red"), ("wrong_roll", "green")]  # the current roll / an unknown colour: no change
    assert a.instruction_for(req, False) == a.command() and a.fix is None and not a.external

    # Run 4: a placement verdict pending when a pickup-check correction arrives must not keep the arms still.
    ap, a, fake = load({"items": ["red", "black"]}, first_yes, ["red", "black"])
    ap.VERIFY_EVERY = 6
    a.instruction_for(req, False)
    until(a, fake, lambda: fake.systems.count("check") == 2)
    assert a.hold_reason == "placement", a.hold_reason
    a.since_check = -99                                              # the confirming look has not come back yet
    a.external.append(("wrong_roll", "black"))
    sent = a.instruction_for(req, False)
    assert sent == "put the black tape roll back on the table" and a.hold_reason is None, (sent, a.hold_reason)

    # "dropped": the relay released the roll in place; held-roll streaks are forgotten, no correction follows.
    ap, a, fake = load({"items": ["red", "black"]}, lambda ids, n: {"cur": False, "free": True}, ["red", "black"])
    a.instruction_for(req, False)
    a.runs["holds1"] = 1
    a.external.append(("dropped", "black"))
    sent = a.instruction_for(req, False)
    assert not a.runs.get("holds1") and a.fix is None and sent == a.command(), (a.runs, a.fix, sent)

    # A check reply without answers is a failed check, not "no" to every question.
    ap, a, fake = load({"items": ["red"]}, lambda ids, n: {}, ["red"])
    fake.ask_json = lambda system, content, **kw: {"seen": None} if "yes / no questions" in system else {}
    a.items = [dict(c="red", status="todo", tries=0, since=0, alt=0, cmds=["put the red tape roll into the brown box"],
                    q="?")]
    a.task, a.demo, a.checked_demo, a.warmup = D1, "d1", True, 0
    try:
        a.check({"camera_front": "x"})
    except ValueError as exc:
        assert "without answers" in str(exc)
    else:
        raise AssertionError("an empty check reply was accepted")

with patch.dict(os.environ, {"AGENT_FAST_RECHECK": ""}):
    ap, a, fake = load({"items": ["red", "black"]}, first_yes, ["red", "black"])
    ap.VERIFY_EVERY = 6
    a.instruction_for(req, False)
    for _ in range(13):
        a.instruction_for(req, False)
    assert a.hold_reason is None and fake.systems.count("check") == 2, fake.systems.count("check")   # default unchanged

print("STRUCT OK")

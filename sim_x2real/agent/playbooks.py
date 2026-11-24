"""Reference sub-instruction plans for the 24 A-board cases (tuned in sim with the oracle runner first).

Used two ways:
  * AGENT_ORACLE=1: agent_proxy runs these plans verbatim (no LLM) to tune the physical execution;
  * planner few-shot: prompts.py turns the per-demo STRATEGY text + one worked example into DeepSeek guidance,
    so DeepSeek writes plans of the same shape from the image (it never sees these case plans directly).
"on_disturb": steps that replace the rest of the plan as soon as the referee's disturbance is noticed.
"""
from __future__ import annotations


def pick(o, arm):
    return f"Pick up the {o} with the {arm} arm."


def box(o):
    return f"Place the {o} into the brown box."


def hand(o):
    return f"Place the {o} at the hand-over spot."


def plate(o, c):
    return f"Place the {o} onto the {c} plate."


def on(o, c):
    return f"Place the {o} on top of the {c} cube."


HOME = "Return both arms to the home position."
TOWEL = "Fold the towel over to the far side of the table with both arms."


def relay(o, src, dst, final):
    """src arm picks, puts it at the hand-over spot, dst arm picks it up and does `final`."""
    return [pick(o, src), hand(o), pick(o, dst), final(o)]


TAPE = {"R": "red tape roll", "K": "black tape roll", "E": "earth-yellow tape roll", "P": "purple tape roll"}


def d1_order(order, src="right", dst="left"):
    out = []
    for c in order:
        out += relay(TAPE[c], src, dst, box)
    return out + [HOME]


PLANS = {
    "d1c1": {"steps": relay(TAPE["R"], "right", "left", box) + [HOME]},
    "d1c2": {"steps": relay(TAPE["P"], "right", "left", box) + [HOME]},
    "d1c3": {"steps": d1_order("RKEP")},
    # box on the right, rolls stacked in pairs on the left (purple under red, black under earth-yellow); card P R E K
    "d1c4": {"steps": [pick(TAPE["R"], "left"), "Put the red tape roll down on the table on the left side."]
             + d1_order("PREK", src="left", dst="right")},
    "d1c5": {"steps": d1_order("RKEP")},
    "d1c6": {"steps": d1_order("KPRE")},

    "d2c1": {"steps": [pick("playing-card box", "left"), plate("playing-card box", "blue"), HOME]},
    "d2c2": {"steps": [pick("battery", "right"), plate("battery", "red"), HOME]},
    "d2c3": {"steps": [pick("playing-card box", "left"), plate("playing-card box", "blue"),
                       pick("drink bottle", "left"), plate("drink bottle", "blue"),
                       pick("battery", "right"), plate("battery", "red"),
                       pick("tissue pack", "right"), plate("tissue pack", "yellow"), HOME]},
    # plates shifted right and turned; items crowded front-left, bottle lying down
    "d2c4": {"steps": [pick("playing-card box", "left"), plate("playing-card box", "blue"),
                       pick("drink bottle", "left"), "Stand the drink bottle upright on the blue plate.",
                       *relay("battery", "left", "right", lambda o: plate(o, "red")),
                       *relay("tissue pack", "left", "right", lambda o: plate(o, "yellow")), HOME]},
    "d2c5": {"steps": [pick("playing-card box", "left"), plate("playing-card box", "blue"),
                       pick("drink bottle", "left"), plate("drink bottle", "blue"),
                       pick("battery", "right"), plate("battery", "red"),
                       pick("tissue pack", "right"), plate("tissue pack", "yellow"), HOME],
             # blue and yellow plates swapped: yellow is now on the left
             "on_disturb": [pick("battery", "right"), plate("battery", "red"),
                            *relay("tissue pack", "right", "left", lambda o: plate(o, "yellow")), HOME]},
    "d2c6": {"steps": [pick("playing-card box", "left"), plate("playing-card box", "blue"),
                       pick("drink bottle", "left"), plate("drink bottle", "blue"),
                       pick("battery", "right"), plate("battery", "red"),
                       pick("tissue pack", "right"), plate("tissue pack", "yellow"), HOME]},

    "d3c1": {"steps": [pick("red cube", "right"), plate("red cube", "pink"), pick("yellow cube", "right"), on("yellow cube", "red"), HOME]},
    "d3c2": {"steps": [pick("green cube", "right"), plate("green cube", "pink"), pick("blue cube", "right"), on("blue cube", "green"), HOME]},
    "d3c3": {"steps": [pick("red cube", "right"), plate("red cube", "pink"), pick("yellow cube", "right"), on("yellow cube", "red"),
                       pick("green cube", "right"), on("green cube", "yellow"), pick("blue cube", "right"), on("blue cube", "green"), HOME]},
    # plate moved right-back, cubes in touching pairs front-left; card B G Y R: relay every cube
    "d3c4": {"steps": [*relay("blue cube", "left", "right", lambda o: plate(o, "pink")),
                       *relay("green cube", "left", "right", lambda o: on(o, "blue")),
                       *relay("yellow cube", "left", "right", lambda o: on(o, "green")),
                       *relay("red cube", "left", "right", lambda o: on(o, "yellow")), HOME]},
    "d3c5": {"steps": [pick("red cube", "right"), plate("red cube", "pink"), pick("yellow cube", "right"), on("yellow cube", "red"),
                       pick("green cube", "right"), on("green cube", "yellow"), pick("blue cube", "right"), on("blue cube", "green"), HOME],
             # the referee took the green cube off the top and put it back on the table
             "on_disturb": [pick("green cube", "right"), on("green cube", "yellow"), pick("blue cube", "right"), on("blue cube", "green"), HOME]},
    "d3c6": {"steps": [pick("yellow cube", "right"), plate("yellow cube", "pink"), pick("red cube", "right"), on("red cube", "yellow"),
                       pick("blue cube", "right"), on("blue cube", "red"), pick("green cube", "right"), on("green cube", "blue"), HOME]},

    "d4c1": {"steps": [TOWEL, HOME]},
    "d4c2": {"steps": [TOWEL, HOME, pick("battery", "left"), box("battery"), HOME]},
    "d4c3": {"steps": [TOWEL, HOME] + sum(([pick(o, "left"), box(o)] for o in ("red tape roll", "playing-card box", "battery", "tissue pack")), []) + [HOME]},
    "d4c4": {"steps": [TOWEL, HOME] + sum(([pick(o, "right"), box(o)] for o in ("red tape roll", "playing-card box", "battery", "tissue pack")), []) + [HOME]},
    "d4c5": {"steps": [TOWEL, HOME] + sum(([pick(o, "left"), box(o)] for o in ("red tape roll", "playing-card box", "battery", "tissue pack")), []) + [HOME],
             # the referee laid the towel back over half of the items
             "on_disturb": [HOME, TOWEL, HOME] + sum(([pick(o, "left"), box(o)] for o in ("red tape roll", "playing-card box", "battery", "tissue pack")), []) + [HOME]},
    "d4c6": {"steps": [TOWEL, HOME] + sum(([pick(o, "left"), box(o)] for o in ("red tape roll", "playing-card box", "battery", "tissue pack")), []) + [HOME]},
}


# ------------------------------------------------------------------------------------------ teaching material for DeepSeek
# Strategy notes per demo, distilled from the oracle runs; injected into the planner/recovery prompts.
STRATEGY = {
    "d1": """Tape rolls into the brown box (demo D1):
- Read the card bars top to bottom; that is the order the rolls go into the box. A roll whose colour is not on the card stays where it is.
- The box and the rolls are usually on opposite sides of the table. Relay every roll: the arm on the roll's side picks it
  and puts it at the hand-over spot, the other arm (the box side) picks it up there and places it into the box.
- Rolls stacked on top of each other: if the card wants the lower roll first, first move the upper roll aside with
  "Put the <roll> down on the table on the <left|right> side." (its own side), then continue in card order.
- If a person swaps rolls on the table, just keep using colours: the roll's name in the instruction is what matters.""",
    "d2": """Desk trash onto plates (demo D2): blue plate = recyclables (drink bottle, playing-card box), red plate = hazardous
(battery), yellow plate = other waste (tissue pack). Marker pens and other non-trash objects are not moved.
- On the blue plate put the flat playing-card box first, then the bottle (a carried box would hit a standing bottle).
- A bottle lying on its side: "Pick up the drink bottle with the <arm> arm." then "Stand the drink bottle upright on the blue plate."
- Use the arm on the item's side; relay through the hand-over spot when the plate is on the other side of the centre line.
- If a person swaps plates (items already on them move along), re-plan from the plates' current positions; do not move items again.""",
    "d3": """Cube tower on the pink plate (demo D3): the card's TOP bar is the BOTTOM cube. A cube whose colour is not on the
card is never touched; with "only X and Y" use exactly those cubes.
- First cube: "Place the <cube> onto the pink plate."; every next cube: "Place the <cube> on top of the <previous colour> cube."
- Use the arm on the cubes' side when the plate is near the centre; when the plate is clearly on the other side, relay each cube
  through the hand-over spot so that the plate-side arm does the stacking.
- If the top cube is taken off by a person, put it back on top of the cube below before continuing.""",
    "d4": """Towel and box (demo D4): first "Fold the towel over to the far side of the table with both arms." (both grippers
pinch the two near corners and lay the towel over towards the far side), then "Return both arms to the home position.".
Check that no item is still covered; if the towel is (put) back over items, fold it again.
- Then put the items into the box with the arm on the box's side, one at a time (Pick, then Place into the brown box).
- "Only the battery": box only the battery, leave the other items. A small hand towel near the box is never touched.""",
}


def demo_of(task: str) -> str | None:
    t = task.lower()
    if "towel" in t:
        return "d4"
    if "cube" in t:
        return "d3"
    if "plate" in t or "trash" in t or "waste" in t:
        return "d2"
    if "tape" in t or "roll" in t:
        return "d1"
    return None


EXAMPLE = {   # one worked example per demo (a different case than most tests), shown to the planner
    "d1": ("Box on the left, four rolls on the right, card: red, black, earth yellow, purple.", "d1c3"),
    "d2": ("Plates back left-to-right blue, red, yellow; items in front.", "d2c3"),
    "d3": ("Plate in the centre, cubes on the right, card: red, yellow, green, blue.", "d3c3"),
    "d4": ("Box on the left, four items under the towel in the centre.", "d4c3"),
}


def teaching(task: str) -> str:
    d = demo_of(task)
    if not d:
        return ""
    scene, case = EXAMPLE[d]
    steps = "\n".join(f"  {i + 1}. {s}" for i, s in enumerate(PLANS[case]["steps"]))
    return f"\n{STRATEGY[d]}\n\nWorked example (scene: {scene}):\n{steps}\n"

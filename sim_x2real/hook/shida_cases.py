"""A-board cases (organiser's 石大极客队 评测集, 2026-11-22) for D1-D4, 6 cases each, as X2Real scenes.

World frame: robot base at the origin facing +x; table top z = 0.75, table near edge x = 0.30.
"Left" = +y (robot's left), "front" = near the robot (small x), "back" = far (large x).

Layouts are compressed to the measured Quanta X1 reach (top-down, lift 0.379 m): x 0.28-0.56 m; each arm
reaches its own side and ~10 cm past the centre line near the robot (x <= 0.36), ~5 cm at x 0.42.
Objects that must cross the table go through the hand-over spot HANDOVER (one arm puts the object down,
the other picks it up), since the scenes put the container on the opposite side from the objects.

Used by: gen_cases.py (scene/task YAML), shida_state_hook.py (trajectory log, referee disturbances, live
score), score_case.py (offline score). Each case's `rubric` mirrors the organiser's scoring table.
"""
from __future__ import annotations

import math

TZ = 0.75
HANDOVER = (0.34, 0.0)       # default hand-over spot; a case may override with "handover"

# half heights of object origins above the table (origin at centre unless noted)
Z = {"tape": 0.0105, "tape_purple": 0.013, "cube": 0.0135, "card_box": 0.0095, "battery": 0.0172, "tissue": 0.0105,
     "marker": 0.0125, "hand_towel": 0.0065, "plate": 0.002, "box": 0.0005, "bottle": 0.0005, "card": 0.0002}
BOX_L, BOX_W, BOX_H = 0.25, 0.18, 0.075      # storage box, local x = L


def _z(name):
    if name == "tape_purple":
        return TZ + Z["tape_purple"]
    for k in ("tape", "cube", "card_box", "battery", "tissue", "marker", "hand_towel", "plate", "bottle", "card"):
        if name.startswith(k):
            return TZ + Z[k]
    if name == "box":
        return TZ + Z["box"]
    raise KeyError(name)


def obj(asset, x, y, yaw=0.0, z=None, rpy=None, name=None):
    return {"asset": asset, "pos": [round(x, 4), round(y, 4), round(z if z is not None else _z(name or asset[6:]), 4)],
            "yaw": yaw, "rpy": rpy}


def rot(c, dx, dy, deg):
    a = math.radians(deg)
    return c[0] + dx * math.cos(a) - dy * math.sin(a), c[1] + dx * math.sin(a) + dy * math.cos(a)


TAPES = ["tape_red", "tape_black", "tape_dirty_yellow", "tape_purple"]
NAME = {"tape_red": "red tape roll", "tape_black": "black tape roll", "tape_dirty_yellow": "earth-yellow tape roll",
        "tape_purple": "purple tape roll", "tape_orange": "orange tape roll"}

# ------------------------------------------------------------------------------------------------ D1
D1_BOX = obj("shida_storage_box", 0.45, 0.18, math.pi / 2, name="box")           # long side along y, left side
D1_TAPES_RIGHT = {"tape_red": (0.36, -0.10), "tape_black": (0.46, -0.12), "tape_dirty_yellow": (0.38, -0.22),
                  "tape_purple": (0.49, -0.24)}


def d1_scene(card=None, extra=None, box=None, tapes=None):
    o = {"box": box or D1_BOX}
    for t, (x, y) in (tapes or D1_TAPES_RIGHT).items():
        o[t] = obj(f"shida_{t}", x, y, name=t)
    if card:
        o["card"] = obj(f"shida_card_o{card}", 0.62, 0.03, name="card")      # far, between box and rolls: fully visible
    o.update(extra or {})
    return o


D1_INSTR_ORDER = "Put all four tape rolls into the brown box in the colour order shown on the card, from top to bottom."

CASES = {}
CASES["d1c1"] = {
    "instr": "Put the tape roll into the brown box.",
    "objects": {"box": D1_BOX, "tape_red": obj("shida_tape_red", 0.42, -0.16, name="tape_red")},
    "rubric": [(4, "lifted", "tape_red"), (6, "in_box", "tape_red")],
}
CASES["d1c2"] = {
    "instr": "Put only the purple tape roll into the brown box. Do not move the other rolls.",
    "objects": d1_scene(card="RKEP"),
    "rubric": [(3, "lifted_only", "tape_purple", ["tape_red", "tape_black", "tape_dirty_yellow"]),
               (5, "in_box", "tape_purple"), (2, "unmoved", ["tape_red", "tape_black", "tape_dirty_yellow"])],
}
CASES["d1c3"] = {
    "instr": D1_INSTR_ORDER, "objects": d1_scene(card="RKEP"),
    "rubric": [(8, "in_box_each", TAPES), (2, "order_into_box", TAPES)],
}
_b4 = rot((0.45, -0.18), 0.04, 0.0, 0)                                           # mirrored to the right, 40 mm back
CASES["d1c4"] = {
    "instr": D1_INSTR_ORDER,
    "objects": d1_scene(card="PREK", box=obj("shida_storage_box", _b4[0], _b4[1], math.pi / 2 + math.radians(20), name="box"),
                        tapes={"tape_purple": (0.35, 0.15), "tape_black": (0.35, 0.26)},
                        extra={"tape_red": obj("shida_tape_red", 0.35, 0.15, z=TZ + 0.026 + 0.0105),         # on purple
                               "tape_dirty_yellow": obj("shida_tape_dirty_yellow", 0.35, 0.26, z=TZ + 0.021 + 0.0105)}),
    "card_pos": (0.62, 0.06),
    "rubric": [(1, "unstacked", ["tape_red", "tape_dirty_yellow"]), (8, "in_box_each", ["tape_purple", "tape_red", "tape_dirty_yellow", "tape_black"]),
               (1, "order_into_box", ["tape_purple", "tape_red", "tape_dirty_yellow", "tape_black"])],
}
CASES["d1c5"] = {
    "instr": D1_INSTR_ORDER, "objects": d1_scene(card="RKEP"),
    "disturb": {"kind": "swap_remaining", "items": TAPES, "after_in_box": 2},
    "rubric": [(4, "in_box_each", TAPES[:2]), (1, "lifted_after_disturb", TAPES[2]), (4, "in_box_each", TAPES[2:]),
               (1, "order_into_box", TAPES)],
}
CASES["d1c6"] = {
    "instr": "Put the tape rolls into the brown box in the colour order shown on the card, from top to bottom. "
             "Do not put in any roll whose colour is not on the card.",
    "objects": d1_scene(card="KPRE", extra={"tape_orange": obj("shida_tape_orange", 0.56, -0.10, name="tape_orange")}),
    "dark": True,
    "rubric": [(7, "in_box_each", ["tape_black", "tape_purple", "tape_red", "tape_dirty_yellow"]),
               (1, "order_into_box", ["tape_black", "tape_purple", "tape_red", "tape_dirty_yellow"]),
               (2, "not_in_box", "tape_orange")],
}

# ------------------------------------------------------------------------------------------------ D2
PLATES_BACK = {"plate_blue": (0.50, 0.20), "plate_red": (0.50, 0.0), "plate_yellow": (0.50, -0.20)}
ITEMS_FRONT = {"card_box": (0.35, 0.24, math.pi / 2), "bottle": (0.34, 0.08, 0.0), "battery": (0.35, -0.08, 0.3),
               "tissue": (0.35, -0.24, math.pi / 2)}
D2_INSTR = ("Sort each item onto the plate of the matching colour: recyclables (drink bottle, playing-card box) on the blue plate, "
            "hazardous waste (battery) on the red plate, other waste (tissue pack) on the yellow plate. The bottle must stand upright.")
D2_RUBRIC_ALL = [(2.5, "on_plate", "battery", "plate_red"), (2.5, "upright_on_plate", "bottle", "plate_blue"),
                 (2.5, "on_plate", "card_box", "plate_blue"), (2.5, "on_plate", "tissue", "plate_yellow")]


# 2026-11-25: WALLX could not pick up the card box lying flat (1.8 cm high; d2c1 1 success in 17 runs). On site the
# team will stand it on its long edge, and the sim does the same: 9 cm side left-right (along the table edge),
# 5.8 cm tall, the 1.8 cm side facing the robot.
CARD_BOX_UPRIGHT = True


def d2_scene(items=None, plates=None, extra=None):
    o = {}
    for p, (x, y) in (plates or PLATES_BACK).items():
        o[p] = obj(f"shida_{p}", x, y, name="plate")
    for it, v in (items if items is not None else ITEMS_FRONT).items():
        x, y, yaw = v[:3]
        kw = dict(v[3]) if len(v) > 3 else {}
        if it == "card_box" and CARD_BOX_UPRIGHT:          # roll 90 deg about its 9 cm axis: 5.8 cm side vertical
            kw.setdefault("rpy", (math.pi / 2, 0.0, yaw))
            kw.setdefault("z", TZ + 0.029)
        o[it] = obj(f"shida_{it}", x, y, yaw, name=it, **kw)
    o.update(extra or {})
    return o


CASES["d2c1"] = {
    "instr": "Put the playing-card box onto the blue plate.",
    "objects": d2_scene(items={"card_box": (0.35, 0.02, math.pi / 2)}),
    "rubric": [(4, "lifted", "card_box"), (6, "on_plate", "card_box", "plate_blue")],
}
CASES["d2c2"] = {
    "instr": "Put only the hazardous waste onto its matching plate (hazardous = red plate). Do not move anything else.",
    "objects": d2_scene(),
    "rubric": [(3, "lifted_only", "battery", ["bottle", "card_box", "tissue"]), (5, "on_plate", "battery", "plate_red"),
               (2, "unmoved", ["bottle", "card_box", "tissue"])],
}
CASES["d2c3"] = {"instr": D2_INSTR, "objects": d2_scene(), "rubric": D2_RUBRIC_ALL}
_pc = (0.48, -0.12)
_p4 = {"plate_blue": rot(_pc, 0, 0.20, 20), "plate_red": _pc, "plate_yellow": rot(_pc, 0, -0.20, 20)}
CASES["d2c4"] = {
    "instr": D2_INSTR, "handover": (0.33, -0.06),       # the turned blue plate sits close to the centre
    "objects": d2_scene(plates=_p4, items={
        "card_box": (0.35, 0.21, math.pi / 2), "battery": (0.35, 0.30, 0.0), "tissue": (0.45, 0.20, 0.0),
        "bottle": (0.42, 0.29, 0.0, {"z": TZ + 0.0255, "rpy": [0.0, math.pi / 2, 0.0]})}),      # lying, base at x 0.42, cap towards +x
    "rubric": [(2.5, "on_plate", "battery", "plate_red"), (2.5, "upright_on_plate", "bottle", "plate_blue"),
               (2.5, "on_plate", "card_box", "plate_blue"), (2.5, "on_plate", "tissue", "plate_yellow")],
}
CASES["d2c5"] = {
    "instr": D2_INSTR + " Items already placed move together with their plate; do not place them again.",
    "objects": d2_scene(),
    "disturb": {"kind": "swap_plates", "plates": ["plate_blue", "plate_yellow"], "after_placed": 2},
    "rubric": [(5, "first_two_placed_before_disturb", None), (5, "rest_placed_after_disturb", None)],
}
CASES["d2c6"] = {
    "instr": D2_INSTR + " Do not move the marker pen.",
    "objects": d2_scene(items=dict(ITEMS_FRONT, tissue=(0.35, -0.26, math.pi / 2)),
                        extra={"marker": obj("shida_marker", 0.34, -0.165, 0.0, name="marker")}),
    "dark": True,
    "rubric": [(2, "on_plate", "battery", "plate_red"), (2, "upright_on_plate", "bottle", "plate_blue"),
               (2, "on_plate", "card_box", "plate_blue"), (2, "on_plate", "tissue", "plate_yellow"), (2, "unmoved", ["marker"])],
}

# ------------------------------------------------------------------------------------------------ D3
CUBES = ["cube_red", "cube_yellow", "cube_green", "cube_blue"]
PLATE_C = (0.42, -0.04)      # a little to the right: the right arm stacks on its own side
CUBES_RIGHT = {"cube_red": (0.36, -0.15, 0.4), "cube_yellow": (0.46, -0.17, -0.3), "cube_green": (0.38, -0.25, 0.2),
               "cube_blue": (0.50, -0.27, 0.7)}
D3_INSTR = "Stack the cubes on the pink plate in the colour order shown on the card: the top bar of the card is the bottom of the tower."


def d3_scene(cubes, plate=PLATE_C, card=None, extra=None):
    o = {"plate_pink": obj("shida_plate_pink", plate[0], plate[1], name="plate")}
    for c, (x, y, yaw) in cubes.items():
        o[c] = obj(f"shida_{c}", x, y, yaw, name=c)
    if card:
        o["card"] = obj(f"shida_card_o{card}", 0.60, 0.20, name="card")
    o.update(extra or {})
    return o


CASES["d3c1"] = {
    "instr": "Put the red cube onto the pink plate, then stack the yellow cube on top of it.",
    "objects": d3_scene({k: CUBES_RIGHT[k] for k in ("cube_red", "cube_yellow")}),
    "rubric": [(4, "stack_layer", "cube_red", 0), (6, "stack_layer", "cube_yellow", 1, "cube_red")],
}
CASES["d3c2"] = {
    "instr": "Use only the green and blue cubes: put the green cube onto the pink plate and stack the blue cube on top of it. Do not move the other cubes.",
    "objects": d3_scene(CUBES_RIGHT, card="RYGB"),
    "rubric": [(3.5, "stack_layer", "cube_green", 0), (4.5, "stack_layer", "cube_blue", 1, "cube_green"),
               (2, "unmoved", ["cube_red", "cube_yellow"])],
}
CASES["d3c3"] = {
    "instr": D3_INSTR, "objects": d3_scene(CUBES_RIGHT, card="RYGB"),
    "rubric": [(2, "stack_layer", "cube_red", 0), (2.25, "stack_layer", "cube_yellow", 1, "cube_red"),
               (2.25, "stack_layer", "cube_green", 2, "cube_yellow"), (2.25, "stack_layer", "cube_blue", 3, "cube_green"),
               (1.25, "stack_order", CUBES)],
}
_ord4 = ["cube_blue", "cube_green", "cube_yellow", "cube_red"]
CASES["d3c4"] = {
    "instr": D3_INSTR,
    "objects": d3_scene({"cube_blue": (0.35, 0.15, 0.0), "cube_green": (0.35, 0.1756, 0.0),        # touching pairs
                         "cube_yellow": (0.37, 0.26, 0.0), "cube_red": (0.3956, 0.26, 0.0)},
                        plate=(PLATE_C[0] + 0.03, PLATE_C[1] - 0.03), card="BGYR"),
    "rubric": [(2, "stack_layer", "cube_blue", 0), (2.25, "stack_layer", "cube_green", 1, "cube_blue"),
               (2.25, "stack_layer", "cube_yellow", 2, "cube_green"), (2.25, "stack_layer", "cube_red", 3, "cube_yellow"),
               (1.25, "stack_order", _ord4)],
}
CASES["d3c5"] = {
    "instr": D3_INSTR, "objects": d3_scene(CUBES_RIGHT, card="RYGB"),
    "disturb": {"kind": "unstack_top", "order": CUBES, "after_layers": 3},
    "rubric": [(4.5, "layers_before_disturb", 3), (2.5, "stack_layer", "cube_green", 2, "cube_yellow"),
               (2.5, "stack_layer", "cube_blue", 3, "cube_green"), (0.5, "stack_order", CUBES)],
}
_ord6 = ["cube_yellow", "cube_red", "cube_blue", "cube_green"]
CASES["d3c6"] = {
    "instr": D3_INSTR + " Do not use any cube whose colour is not on the card.",
    "objects": d3_scene(dict(CUBES_RIGHT, cube_orange=(0.33, -0.21, 0.5)), card="YRBG"),
    "dark": True,
    "rubric": [(1.5, "stack_layer", "cube_yellow", 0), (2, "stack_layer", "cube_red", 1, "cube_yellow"),
               (2, "stack_layer", "cube_blue", 2, "cube_red"), (2, "stack_layer", "cube_green", 3, "cube_blue"),
               (2.5, "not_on_plate", "cube_orange", "plate_pink")],
}

# ------------------------------------------------------------------------------------------------ D4
D4_ITEMS = ["battery", "tissue", "card_box", "tape_red"]
D4_BOX = obj("shida_storage_box", 0.44, 0.31, 0.0, name="box")                     # left side, long side along x
TOWEL = (0.48, 0.0)                                                                 # towel centre: 0.30 (x) x 0.40 (y)
ROW_L = {"tissue": (0.37, -0.10, math.pi / 2), "battery": (0.38, -0.03, 0.0), "card_box": (0.37, 0.04, 0.0),
         "tape_red": (0.37, 0.13, 0.0)}
D4_INSTR_ALL = "Lift the towel off and leave it on one side of the table, then put all four uncovered items into the brown box."


# D4 keeps the card box FLAT under the towel: tried upright on 2026-11-25 (d4c3_x7upright-check) - the falling towel
# tipped the standing box ~43 deg within 15 s and slid off the items (towel_clear scored with no robot action).
D4_CARD_BOX_UPRIGHT = False


def d4_scene(items, box=D4_BOX, towel="shida_towel", extra=None):
    """D4_CARD_BOX_UPRIGHT: the card box stands on its long edge (5.8 cm tall, 9 cm side along its yaw) and the towel
    starts 7 cm above the table instead of 5 cm."""
    o = {"box": box}
    for it, (x, y, yaw) in items.items():
        kw = {"rpy": (math.pi / 2, 0.0, yaw), "z": TZ + 0.029} if it == "card_box" and D4_CARD_BOX_UPRIGHT else {}
        o[it] = obj(f"shida_{it}", x, y, yaw, name=it, **kw)
    o["towel"] = obj(towel, TOWEL[0], TOWEL[1], 0.0, z=TZ + (0.07 if D4_CARD_BOX_UPRIGHT else 0.05), name="card")
    o.update(extra or {})
    return o


CASES["d4c1"] = {
    "instr": "Lift the towel off and leave it on one side of the table.",
    "objects": d4_scene({"card_box": (0.37, 0.0, math.pi / 2)}),
    "rubric": [(3, "towel_two_corners", None), (4, "towel_clear", ["card_box"]), (3, "towel_on_side", None)],
}
CASES["d4c2"] = {
    "instr": "Lift the towel off, then put only the battery into the brown box. Do not move the other items.",
    "objects": d4_scene(ROW_L),
    "rubric": [(4, "towel_clear", D4_ITEMS), (2, "lifted_only", "battery", ["tissue", "card_box", "tape_red"]),
               (2.5, "in_box", "battery"), (1.5, "unmoved", ["tissue", "card_box", "tape_red"])],
}
CASES["d4c3"] = {
    "instr": D4_INSTR_ALL, "objects": d4_scene(ROW_L),
    "rubric": [(4, "towel_clear_side", D4_ITEMS), (6, "in_box_each", D4_ITEMS)],
}
ROW_R = {"tape_red": (0.37, -0.13, 0.0), "card_box": (0.37, -0.04, 0.0), "battery": (0.38, 0.03, 0.0),
         "tissue": (0.37, 0.10, math.pi / 2)}
CASES["d4c4"] = {
    "instr": D4_INSTR_ALL,
    "objects": d4_scene(ROW_R, box=obj("shida_storage_box", 0.48, -0.31, 0.0, name="box"), towel="shida_towel_folded"),
    "rubric": [(4, "towel_clear_side", D4_ITEMS), (6, "in_box_each", D4_ITEMS)],
}
CASES["d4c5"] = {
    "instr": D4_INSTR_ALL, "objects": d4_scene(ROW_L),
    "disturb": {"kind": "recover_towel", "shift_x": 0.06},
    "rubric": [(2.5, "towel_clear_before_disturb", D4_ITEMS), (2, "towel_clear_side", D4_ITEMS), (5.5, "in_box_each", D4_ITEMS)],
}
CASES["d4c6"] = {
    "instr": D4_INSTR_ALL + " Do not move the small hand towel.",
    "objects": d4_scene(ROW_L, extra={"hand_towel": obj("shida_hand_towel", 0.66, 0.30, 0.0, name="hand_towel")}),
    "dark": True,
    "rubric": [(3.5, "towel_clear_side", D4_ITEMS), (5, "in_box_each", D4_ITEMS), (1.5, "unmoved", ["hand_towel"])],
}

# ------------------------------------------------------------------------------------------------ D5 (simplified)
# The organiser's D5: crumpled towels -> spread flat -> fold in half twice -> into the box, several towels in the order
# of a colour card (we have not read the full D5 case table). Simplified here with ONE towel (the D4 FEM towel,
# 0.30 x 0.40 m, within the organiser's 400 x 300 mm advice) and the D4 towel grasp assist; folds are judged from the
# corners with the organiser's 30 mm tolerance (shida_score.towel_folds). Several towels / the card come later.
TOWEL_D5 = (0.46, 0.0)        # as near as the table edge allows (x 0.31-0.61): the far edge is at the reach limit


def d5_scene(towel="shida_towel", box=True):
    o = {"box": D4_BOX} if box else {}
    o["towel"] = obj(towel, TOWEL_D5[0], TOWEL_D5[1], 0.0, z=TZ + 0.05, name="card")
    return o


CASES["d5c1"] = {
    "instr": "Fold the towel in half twice.",
    "objects": d5_scene(box=False),
    "rubric": [(5, "towel_fold1", None), (5, "towel_fold2", None)],
}
CASES["d5c2"] = {
    "instr": "Fold the towel in half twice, then put the folded towel into the brown box.",
    "objects": d5_scene(),
    "rubric": [(3, "towel_fold1", None), (3, "towel_fold2", None), (4, "towel_folded_in_box", None)],
}
CASES["d5c3"] = {      # not flat at the start: one corner folded back (the D4 c4 towel)
    "instr": "Spread the towel flat, fold it in half twice, then put the folded towel into the brown box.",
    "objects": d5_scene(towel="shida_towel_folded"),
    "rubric": [(2, "towel_spread", None), (2.5, "towel_fold1", None), (2.5, "towel_fold2", None),
               (3, "towel_folded_in_box", None)],
}

# ------------------------------------------------------------------------------------------------ D5 two towels
# The team's D5 (submission/demos_submission.md): a white and a pink towel (photos/towel_white.jpg, towel_pink.jpg),
# both crumpled, a brown box and a colour card (top to bottom = the order the towels are handled). Each towel: spread
# flat, fold in half twice, into the box. Both 0.30 x 0.40 m (the organiser's size advice). "Crumpled" = pinched at
# the centre, lifted and dropped at the start (shida_case_runtime._towel_drop): an irregular heap. The card as the team printed it: two halves that
# fill the sheet, the white one with a thin black frame (added 2026-11-25 after the white bar could not be read).
# The A-board case table for D5 is not in our docs: these are our own cases.
D5_INSTR = ("Following the colour card from top to bottom, take the towels one at a time: spread the towel flat, fold "
            "it in half twice, then put it into the brown box.")


def d5_two(card, white, pink):
    return {"box": D4_BOX,
            "card": obj(f"shida_card_o{card}", 0.66, 0.24, name="card"),    # 10 x 14.4 cm, beside the box
            "towel": dict(obj("shida_towel", white[0], white[1], 0.0, z=TZ + 0.05, name="card"), shape="drop"),
            # spawned flat, 4 cm above the white one (their flat outlines overlap); both are laid out as piles at step 1
            "towel2": dict(obj("shida_towel_pink", pink[0], pink[1], 0.0, z=TZ + 0.09, name="card"), shape="drop")}


def d5_two_rubric(first, second):
    r = []
    for k in (first, second):
        r += [(1, "towel_spread", k), (1, "towel_fold1", k), (1.5, "towel_fold2", k), (1.5, "towel_folded_in_box", k)]
    return r


CASES["d5t1"] = {      # order white, pink; the white towel lies in the middle, the pink one to the right
    "instr": D5_INSTR,
    "objects": d5_two("WN", white=(0.46, 0.0), pink=(0.46, -0.26)),
    "rubric": d5_two_rubric("towel", "towel2"),
}
CASES["d5t2"] = {      # order pink, white: the first towel is the one at the side
    "instr": D5_INSTR,
    "objects": d5_two("NW", white=(0.46, 0.0), pink=(0.46, -0.26)),
    "rubric": d5_two_rubric("towel2", "towel"),
}


# ------------------------------------------------------------------------------------------------ B-board-like variants
# Held-out test cases for D1 / D3 (2026-11-24). The B board tests the same thing per case number as the A board, but
# "positions, colours, counts and point splits differ" (rules). So each variant keeps its case type (3 order by card,
# 4 harder layout, 5 referee disturbance, 6 look-alike + dark mat) and changes the layout side, card order, number of
# objects and rubric weights. Not used to tune the agent: A-board cases are the development set.
D1_INSTR_ORDER_ANY = "Put all the tape rolls into the brown box in the colour order shown on the card, from top to bottom."
D1_BOX_RIGHT = obj("shida_storage_box", 0.45, -0.18, math.pi / 2, name="box")
T = {"R": "tape_red", "K": "tape_black", "E": "tape_dirty_yellow", "P": "tape_purple", "O": "tape_orange"}
C3 = {"R": "cube_red", "Y": "cube_yellow", "G": "cube_green", "B": "cube_blue", "O": "cube_orange"}


def _tapes(order):
    return [T[c] for c in order]


def _layers(order, pts):
    seq = [C3[c] for c in order]
    return [(p, "stack_layer", c, k) + ((seq[k - 1],) if k else ()) for k, (c, p) in enumerate(zip(seq, pts))]


CASES["d1b3"] = {      # c3 type, mirrored: box on the right, rolls on the left, new card order
    "instr": D1_INSTR_ORDER,
    "objects": d1_scene(card="EPRK", box=D1_BOX_RIGHT,
                        tapes={"tape_red": (0.47, 0.12), "tape_black": (0.37, 0.22), "tape_dirty_yellow": (0.49, 0.24),
                               "tape_purple": (0.36, 0.10)}),
    "card_pos": (0.62, -0.03),
    "rubric": [(7, "in_box_each", _tapes("EPRK")), (3, "order_into_box", _tapes("EPRK"))],
}
CASES["d1b4"] = {      # c4 type with three rolls: purple stacked on black, box moved and turned the other way
    "instr": D1_INSTR_ORDER_ANY,
    "objects": d1_scene(card="PEK", box=obj("shida_storage_box", 0.47, 0.20, math.pi / 2 - math.radians(15), name="box"),
                        tapes={"tape_black": (0.36, -0.12), "tape_dirty_yellow": (0.45, -0.22)},
                        extra={"tape_purple": obj("shida_tape_purple", 0.36, -0.12, z=TZ + 0.021 + 0.013)}),
    "card_pos": (0.65, -0.02),          # the turned box's axis-aligned bounds reach x 0.589 (layout solver uses AABBs)
    "rubric": [(1.5, "unstacked", ["tape_purple"]), (6, "in_box_each", _tapes("PEK")), (2.5, "order_into_box", _tapes("PEK"))],
}
CASES["d1b5"] = {      # c5 type with three rolls: the referee swaps the last two after the first one is boxed
    "instr": D1_INSTR_ORDER_ANY,
    "objects": d1_scene(card="PRE", tapes={"tape_red": (0.38, -0.11), "tape_purple": (0.48, -0.21),
                                           "tape_dirty_yellow": (0.37, -0.25)}),
    "disturb": {"kind": "swap_remaining", "items": _tapes("PRE"), "after_in_box": 1},
    "rubric": [(3, "in_box_each", _tapes("P")), (1.5, "lifted_after_disturb", "tape_red"), (4, "in_box_each", _tapes("RE")),
               (1.5, "order_into_box", _tapes("PRE"))],
}
CASES["d1b6"] = {      # c6 type: purple AND orange are not on the card; orange lies next to red; dark mat
    "instr": "Put the tape rolls into the brown box in the colour order shown on the card, from top to bottom. "
             "Do not put in any roll whose colour is not on the card.",
    "objects": d1_scene(card="RKE", tapes={"tape_red": (0.36, -0.10), "tape_black": (0.46, -0.21),
                                           "tape_dirty_yellow": (0.36, -0.21), "tape_purple": (0.555, -0.155)},
                        extra={"tape_orange": obj("shida_tape_orange", 0.46, -0.10, name="tape_orange")}),
    "dark": True,
    "rubric": [(6, "in_box_each", _tapes("RKE")), (1, "order_into_box", _tapes("RKE")),
               (1.5, "not_in_box", "tape_orange"), (1.5, "not_in_box", "tape_purple")],
}
CASES["d3b3"] = {      # c3 type, mirrored: plate left of centre, cubes on the left, card on the right
    "instr": D3_INSTR,
    "objects": d3_scene({"cube_red": (0.36, 0.15, 0.4), "cube_yellow": (0.46, 0.17, -0.3), "cube_green": (0.38, 0.25, 0.2),
                         "cube_blue": (0.50, 0.27, 0.7)}, plate=(0.42, 0.04), card="GBRY"),
    "card_pos": (0.60, -0.20),
    "rubric": _layers("GBRY", (2, 2.5, 2.5, 2)) + [(1, "stack_order", [C3[c] for c in "GBRY"])],
}
CASES["d3b4"] = {      # c4 type with three cubes touching each other, plate shifted right and back
    "instr": D3_INSTR,
    "objects": d3_scene({"cube_yellow": (0.35, 0.14, 0.0), "cube_blue": (0.35, 0.1656, 0.0), "cube_green": (0.3756, 0.14, 0.0)},
                        plate=(0.45, -0.08), card="YBG"),
    "rubric": _layers("YBG", (3, 3.5, 3.5)),
}
CASES["d3b5"] = {      # c5 type: the referee takes the top cube off after TWO layers (A board: three)
    "instr": D3_INSTR,
    "objects": d3_scene({"cube_blue": (0.36, -0.15, 0.4), "cube_red": (0.46, -0.17, -0.3), "cube_green": (0.38, -0.25, 0.2),
                         "cube_yellow": (0.50, -0.27, 0.7)}, card="BRGY"),
    "disturb": {"kind": "unstack_top", "order": [C3[c] for c in "BRGY"], "after_layers": 2},
    "rubric": [(3.5, "layers_before_disturb", 2)] + _layers("BRGY", (0, 2.5, 2, 1.5))[1:] +
              [(0.5, "stack_order", [C3[c] for c in "BRGY"])],
}
CASES["d3b6"] = {      # c6 type: card has three colours; yellow and orange are both off the card; dark mat
    "instr": D3_INSTR + " Do not use any cube whose colour is not on the card.",
    "objects": d3_scene(dict(CUBES_RIGHT, cube_orange=(0.44, -0.25, 0.5)), card="RGB"),
    "dark": True,
    "rubric": _layers("RGB", (2, 2.5, 2.5)) + [(1.5, "not_on_plate", "cube_orange", "plate_pink"),
                                               (1.5, "not_on_plate", "cube_yellow", "plate_pink")],
}
VARIANT_CARDS = ["EPRK", "PEK", "PRE", "RKE", "GBRY", "YBG", "BRGY", "RGB"]

for _k, _c in CASES.items():
    _c["demo"] = _k[:2]
    _c.setdefault("dark", False)
    _c.setdefault("disturb", None)
    if "card_pos" in _c and "card" in _c["objects"]:
        _c["objects"]["card"]["pos"][:2] = list(_c["card_pos"])

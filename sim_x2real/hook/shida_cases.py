"""X2Real case catalog for team development and public A-board practice.

World frame: robot base at the origin facing +x; table top z = 0.75, table near edge x = 0.30.
"Left" = +y (robot's left), "front" = near the robot (small x), "back" = far (large x).

Layouts are compressed to the measured Quanta X1 reach (top-down, lift 0.379 m): x 0.28-0.56 m; each arm
reaches its own side and ~10 cm past the centre line near the robot (x <= 0.36), ~5 cm at x 0.42.
Objects that must cross the table go through the hand-over spot HANDOVER (one arm puts the object down,
the other picks it up), since the scenes put the container on the opposite side from the objects.

Used by: gen_cases.py (scene/task YAML), shida_state_hook.py (trajectory log, referee disturbances, live
score), score_case.py (offline score). Practice profiles use internal point weights where the public summary
does not publish per-case points.
"""
from __future__ import annotations

import math
from copy import deepcopy

TZ = 0.75
HANDOVER = (0.34, 0.0)       # default hand-over spot; a case may override with "handover"

# half heights of object origins above the table (origin at centre unless noted)
Z = {"tape": 0.0105, "tape_purple": 0.013, "cube": 0.0135, "card_box": 0.0095, "battery": 0.0172, "tissue": 0.0105,
     "marker": 0.0125, "hand_towel": 0.0065, "plate": 0.002, "box": 0.0005, "bottle": 0.0005, "card": 0.0002}
BOX_L, BOX_W, BOX_H = 0.25, 0.18, 0.075      # storage box, local x = L
BOX_WALL = 0.004
D5_SIZE, D5_GRID = (0.34, 0.72), (13, 27)   # short edge along x, long edge along y
TEAM_DESIGN = "team_design_v2_original_scene"
PUBLIC_A_D1_RETEST = "public_a_2026_11_26_d1_retest"
PUBLIC_A_D5_RETEST = "public_a_2026_11_26_d5_retest"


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
CASES["d1a"] = dict(CASES["d1c1"], ruleset=PUBLIC_A_D1_RETEST,
                   instr="Put the tape roll entirely inside the brown box and release it below the rim.",
                   rubric=[(4, "lifted", "tape_red"), (6, "tape_inside_box", "tape_red")])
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
C3 = dict(zip("RYGBO", CUBES + ["cube_orange"]))
D3_INSTR = ("Stack the cubes in pairs on the pink plate from left to right "
            "as seen by the robot. The first cube of each pair is the base and the second goes on top. Start a new "
            "stack after two cubes. If one cube remains, place it at the next stack position. Leave each stack stable "
            "for three seconds.")


def d3_scene(cubes, plate=PLATE_C, card=None, extra=None):
    o = {"plate_pink": obj("shida_plate_pink", plate[0], plate[1], name="plate")}
    for c, (x, y, yaw) in cubes.items():
        o[c] = obj(f"shida_{c}", x, y, yaw, name=c)
    if card:
        o["card"] = obj(f"shida_card_o{card}", 0.60, 0.20, name="card")
    o.update(extra or {})
    return o


def d3_case(card, cubes, *, plate=PLATE_C, dark=False, exclude="", recover=False, selected=None):
    order = [C3[c] for c in (selected or card)]
    if card:
        instr = f"{D3_INSTR} Read the colour card from top to bottom. Read exactly {len(card)} colour bars."
        if selected:
            colours = ", ".join(cube.removeprefix("cube_") for cube in order)
            instr += f" Use only these cube colours: {colours}."
        elif exclude:
            instr += " Do not move any cube whose colour is not on the card."
    else:
        colours = ", ".join(cube.removeprefix("cube_") for cube in order)
        instr = f"{D3_INSTR} Follow this colour sequence: {colours}."
    if recover:
        instr += " If the top cube is removed from the first stack, restore that stack before continuing."
    other = [C3[c] for c in exclude]
    completion = (2, "cube_pair_recovered") if recover else (2, "cube_pair_order") if len(order) > 2 else None
    reserved = (completion[0] if completion else 0) + (2 if other else 0)
    points = round((10 - reserved) / len(order), 3)
    weights = [points] * (len(order) - 1) + [round(10 - reserved - points * (len(order) - 1), 3)]
    rubric = [(weight, "cube_pair_slot", cube) for weight, cube in zip(weights, order)]
    if completion:
        rubric.append(completion)
    if other:
        rubric.append((2, "unmoved", other))
    return {"ruleset": TEAM_DESIGN, "instr": instr, "objects": d3_scene(cubes, plate=plate, card=card),
            "cube_order": order, "dark": dark, "disturb": {"kind": "unstack_pair_top"} if recover else None,
            "rubric": rubric}


CASES["d3c1"] = d3_case(None, {C3[c]: CUBES_RIGHT[C3[c]] for c in "RY"}, selected="RY")
CASES["d3c2"] = d3_case("RYGB", CUBES_RIGHT, exclude="RY", selected="GB")
CASES["d3c3"] = d3_case("RYGB", CUBES_RIGHT)
CASES["d3c4"] = d3_case(
    "BGYR", {"cube_blue": (0.35, 0.15, 0.0), "cube_green": (0.35, 0.1756, 0.0),
             "cube_yellow": (0.37, 0.26, 0.0), "cube_red": (0.3956, 0.26, 0.0)}, plate=(0.45, -0.07))
CASES["d3c5"] = d3_case("RYGB", CUBES_RIGHT, recover=True)
CASES["d3c6"] = d3_case("YRBG", dict(CUBES_RIGHT, cube_orange=(0.33, -0.21, 0.5)), dark=True, exclude="O")
CASES["d3"] = deepcopy(CASES["d3c3"])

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
    "disturb": {"kind": "recover_towel", "shift_x": 0.06, "shift_y": -0.22},
    "rubric": [(2.5, "towel_clear_before_disturb", D4_ITEMS), (2, "towel_recovered", D4_ITEMS), (5.5, "in_box_each", D4_ITEMS)],
}
CASES["d4c6"] = {
    "instr": D4_INSTR_ALL + " Do not move the small hand towel.",
    "objects": d4_scene(ROW_L, extra={"hand_towel": obj("shida_hand_towel", 0.66, 0.30, 0.0, name="hand_towel")}),
    "dark": True,
    "rubric": [(3.5, "towel_clear_side", D4_ITEMS), (5, "in_box_each", D4_ITEMS), (1.5, "unmoved", ["hand_towel"])],
}

# D5 preserves the previously prepared simulator geometry and initialization.
TOWEL_D5 = (0.46, 0.0)
D5_INSTR = ("Read the colour card from top to bottom. Fold each selected towel in half once on the table, then put it "
            "entirely into the brown box and release it before touching the next towel. The cloth may bend naturally "
            "against the box walls. Read exactly 2 colour bars.")
D5_COLOURS = {"towel": "white", "towel2": "pink"}


def d5_scene(crumpled=False):
    towel = obj("shida_towel", *TOWEL_D5, z=TZ + 0.05)
    if crumpled:
        towel["shape"] = "drop"
    return {"box": D4_BOX, "card": obj("shida_card_oWN", 0.66, 0.24, name="card"), "towel": towel}


def d5_two(card):
    return {"box": D4_BOX, "card": obj(f"shida_card_o{card}", 0.66, 0.24, name="card"),
            "towel": dict(obj("shida_towel", *TOWEL_D5, z=TZ + 0.05), shape="drop"),
            "towel2": dict(obj("shida_towel_pink", 0.46, -0.26, z=TZ + 0.09), shape="drop")}


def d5_case(objects, order, *, dark=False, recover=False, keep_towel=None, bag=False):
    instr = D5_INSTR
    if len(order) == 1:
        instr += f" Work only on the {D5_COLOURS[order[0]]} towel."
    if any(objects[key].get("shape") == "drop" for key in order):
        instr += " If the selected towel starts crumpled, spread it flat before the single fold."
    disturb = {"kind": "open_towel_fold", "key": order[0]} if recover else None
    if recover:
        instr += " If the folded towel is opened before placement, restore its single fold before putting it in the box."
    bonus = []
    if len(order) > 1:
        bonus.append((2, "towel_release_order"))
    if recover:
        bonus.append((2, "towel_single_refold", order[0]))
    if keep_towel:
        instr += f" Leave the {D5_COLOURS[keep_towel]} towel untouched."
        bonus.append((2, "towel_unmoved", keep_towel))
    if bag:
        instr += " Do not move the plastic bag."
        bonus.append((2, "unmoved", ["plastic_bag"]))
    share = (10 - sum(r[0] for r in bonus)) / len(order)
    rubric = [(share * fraction, kind, key) for key in order
              for fraction, kind in ((0.4, "towel_single_fold"), (0.6, "towel_single_stored"))]
    return {"ruleset": TEAM_DESIGN, "instr": instr, "objects": objects, "towel_order": order,
            "dark": dark, "disturb": disturb, "rubric": rubric + bonus}


CASES["d5c1"] = d5_case(d5_scene(), ["towel"])
CASES["d5c2"] = d5_case({**d5_scene(), "towel2": obj("shida_towel_pink", 0.46, -0.43, z=TZ + 0.05)},
                       ["towel2"], keep_towel="towel")
CASES["d5c3"] = d5_case(d5_scene(crumpled=True), ["towel"])
_d5_four = d5_two("WN")
# Spawn the towels separately, then move the crumpled pink towel into the original near position.
_d5_four["towel2"] = dict(obj("shida_towel_pink", 0.46, -0.43, z=TZ + 0.05),
                        shape="drop", shape_center=(0.46, -0.26))
CASES["d5c4"] = d5_case(_d5_four, ["towel", "towel2"])
CASES["d5c5"] = d5_case(d5_scene(crumpled=True), ["towel"], recover=True)
CASES["d5c6"] = d5_case({**d5_scene(crumpled=True),
                       "plastic_bag": obj("shida_plastic_bag", 0.46, -0.285, z=TZ + 0.024)},
                       ["towel"], dark=True, bag=True)
CASES["d5t1"] = d5_case(d5_two("WN"), ["towel", "towel2"])
CASES["d5t2"] = d5_case(d5_two("NW"), ["towel2", "towel"])
CASES["d5"] = deepcopy(CASES["d5c4"])

# The public A-board note specifies two flat 400 × 300 mm towels and the existing
# box, without publishing a case layout. These placements keep both flat sheets
# on the table and their front edges accessible without overlapping the box.
CASES["d5a"] = d5_case({
    "box": obj("shida_storage_box", 0.44, 0.425, name="box"),
    "card": obj("shida_card_oWN", 0.80, 0.0, name="card"),
    "towel": obj("shida_towel", 0.53, 0.168, math.pi / 2, z=TZ + 0.035),
    "towel2": obj("shida_towel_pink", 0.53, -0.168, math.pi / 2, z=TZ + 0.035),
}, ["towel", "towel2"])
CASES["d5a"]["ruleset"] = PUBLIC_A_D5_RETEST


# ------------------------------------------------------------------------------------------------ B-board-like variants
# Held-out test cases for D1 / D3 (2026-11-24). The B board tests the same thing per case number as the A board, but
# "positions, colours, counts and point splits differ" (rules). So each variant keeps its case type (3 order by card,
# 4 harder layout, 5 referee disturbance, 6 look-alike + dark mat) and changes the layout side, card order, number of
# objects and rubric weights. Not used to tune the agent: A-board cases are the development set.
D1_INSTR_ORDER_ANY = "Put all the tape rolls into the brown box in the colour order shown on the card, from top to bottom."
D1_BOX_RIGHT = obj("shida_storage_box", 0.45, -0.18, math.pi / 2, name="box")
T = {"R": "tape_red", "K": "tape_black", "E": "tape_dirty_yellow", "P": "tape_purple", "O": "tape_orange"}
def _tapes(order):
    return [T[c] for c in order]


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
CASES["d3b3"] = d3_case("GBRY", {k: (x, -y, yaw) for k, (x, y, yaw) in CUBES_RIGHT.items()}, plate=(0.42, 0.04))
CASES["d3b3"]["card_pos"] = (0.60, -0.20)
CASES["d3b4"] = d3_case("YBG", {"cube_yellow": (0.35, 0.14, 0.0), "cube_blue": (0.35, 0.1656, 0.0),
                               "cube_green": (0.3756, 0.14, 0.0)}, plate=(0.45, -0.08))
CASES["d3b5"] = d3_case(
    "BRGY", {"cube_blue": (0.36, -0.15, 0.4), "cube_red": (0.46, -0.17, -0.3),
             "cube_green": (0.38, -0.25, 0.2), "cube_yellow": (0.50, -0.27, 0.7)}, recover=True)
CASES["d3b6"] = d3_case("RGB", dict(CUBES_RIGHT, cube_orange=(0.44, -0.25, 0.5)), dark=True, exclude="OY")
VARIANT_CARDS = ["EPRK", "PEK", "PRE", "RKE", "GBRY", "YBG", "BRGY", "RGB"]

# ------------------------------------------------------------------------------------------------ Optimised layouts (d*o*, d1u*)
# Designed so every prop starts unoccluded by the resting arms (HOME ~(0.349, +-0.266)), inside the sweet spot
# x in [0.36, 0.50], well spaced (>= 8-10 cm), and aligned with its target container when rules permit.
OPT_D1_BOX = obj("shida_storage_box", 0.44, 0.11, math.pi / 2, name="box")
OPT_D1_TAPES = {"tape_red": (0.37, -0.08), "tape_black": (0.48, -0.09), "tape_dirty_yellow": (0.38, -0.20),
                "tape_purple": (0.49, -0.21)}


def _upright_tapes(tapes_dict, yaw=0.0):
    return {k: obj(f"shida_{k}", x, y, z=TZ + 0.046, rpy=(0.0, math.pi / 2, yaw), name=k)
            for k, (x, y) in tapes_dict.items()}


for _i in range(1, 7):
    _base = CASES[f"d1c{_i}"]
    if _i == 1:
        _objs = {"box": OPT_D1_BOX, "tape_red": obj("shida_tape_red", 0.40, -0.10, name="tape_red")}
        _uobjs = {"box": OPT_D1_BOX, **_upright_tapes({"tape_red": (0.40, -0.10)})}
    elif _i == 4:
        _b4o = rot((0.45, -0.13), 0.04, 0.0, 0)
        _objs = d1_scene(card="PREK", box=obj("shida_storage_box", _b4o[0], _b4o[1], math.pi / 2 + math.radians(20), name="box"),
                         tapes={"tape_purple": (0.37, 0.11), "tape_black": (0.47, 0.16)},
                         extra={"tape_red": obj("shida_tape_red", 0.37, 0.11, z=TZ + 0.026 + 0.0105),
                                "tape_dirty_yellow": obj("shida_tape_dirty_yellow", 0.47, 0.16, z=TZ + 0.021 + 0.0105)})
        _uobjs = dict(_objs)  # stacked pairs remain flat
    else:
        _card = "KPRE" if _i == 6 else "RKEP"
        _extra = {"tape_orange": obj("shida_tape_orange", 0.55, -0.14, name="tape_orange")} if _i == 6 else None
        _objs = d1_scene(card=_card, box=OPT_D1_BOX, tapes=OPT_D1_TAPES, extra=_extra)
        _uextra = _upright_tapes({"tape_orange": (0.55, -0.14)}) if _i == 6 else None
        _uobjs = {"box": OPT_D1_BOX, **_upright_tapes(OPT_D1_TAPES),
                  "card": obj(f"shida_card_o{_card}", 0.58, -0.04, name="card"), **(_uextra or {})}
    CASES[f"d1o{_i}"] = {**_base, "objects": _objs, **({"card_pos": (0.58, -0.04)} if _i != 4 and _i != 1 else {"card_pos": (0.58, 0.05)} if _i == 4 else {})}
    CASES[f"d1u{_i}"] = {**_base, "objects": _uobjs, **({"card_pos": (0.58, -0.04)} if _i != 4 and _i != 1 else {"card_pos": (0.58, 0.05)} if _i == 4 else {})}

OPT_PLATES = {"plate_blue": (0.49, 0.18), "plate_red": (0.49, 0.00), "plate_yellow": (0.49, -0.18)}
OPT_D2_ITEMS = {"card_box": (0.36, 0.14, math.pi / 2), "bottle": (0.40, 0.24, 0.0),
                "battery": (0.37, -0.02, 0.0), "tissue": (0.37, -0.17, math.pi / 2)}
for _i in range(1, 7):
    _base = CASES[f"d2c{_i}"]
    if _i == 1:
        _objs = d2_scene(items={"card_box": (0.36, 0.16, math.pi / 2)}, plates=OPT_PLATES)
    elif _i == 4:
        _objs = dict(_base["objects"])
    elif _i == 6:
        _objs = d2_scene(items=dict(OPT_D2_ITEMS, tissue=(0.37, -0.16, math.pi / 2)), plates=OPT_PLATES,
                         extra={"marker": obj("shida_marker", 0.34, -0.25, 0.0, name="marker")})
    else:
        _objs = d2_scene(items=OPT_D2_ITEMS, plates=OPT_PLATES)
    CASES[f"d2o{_i}"] = {**_base, "objects": _objs}

OPT_D3_PLATE = (0.43, 0.02)
OPT_D3_CUBES = {"cube_red": (0.37, -0.11, 0.0), "cube_yellow": (0.45, -0.12, 0.0),
                "cube_green": (0.38, -0.20, 0.0), "cube_blue": (0.46, -0.21, 0.0)}
for _i in range(1, 7):
    _base = CASES[f"d3c{_i}"]
    if _i == 1:
        _objs = d3_scene({k: OPT_D3_CUBES[k] for k in ("cube_red", "cube_yellow")}, plate=OPT_D3_PLATE)
    elif _i == 4:
        _objs = d3_scene({"cube_blue": (0.36, 0.13, 0.0), "cube_green": (0.36, 0.1556, 0.0),
                          "cube_yellow": (0.42, 0.20, 0.0), "cube_red": (0.4456, 0.20, 0.0)},
                         plate=(0.45, -0.05), card="BGYR")
    else:
        _card = "YRBG" if _i == 6 else "RYGB"
        _extra = {"cube_orange": obj("shida_cube_orange", 0.53, -0.16, 0.0, name="cube_orange")} if _i == 6 else None
        _objs = d3_scene(OPT_D3_CUBES, plate=OPT_D3_PLATE, card=_card, extra=_extra)
    CASES[f"d3o{_i}"] = {**_base, "objects": _objs, **({"card_pos": (0.58, 0.16)} if _i != 1 else {})}

OPT_D4_BOX = obj("shida_storage_box", 0.44, 0.30, 0.0, name="box")
OPT_D4_ROW = {"tissue": (0.39, -0.09, math.pi / 2), "battery": (0.40, -0.03, 0.0),
              "card_box": (0.39, 0.04, 0.0), "tape_red": (0.40, 0.11, 0.0)}
for _i in range(1, 7):
    _base = CASES[f"d4c{_i}"]
    if _i == 1:
        _objs = d4_scene({"card_box": (0.40, 0.0, math.pi / 2)}, box=OPT_D4_BOX)
    elif _i == 4:
        _objs = dict(_base["objects"])
    elif _i == 6:
        _objs = d4_scene(OPT_D4_ROW, box=OPT_D4_BOX, extra={"hand_towel": obj("shida_hand_towel", 0.65, 0.28, 0.0, name="hand_towel")})
    else:
        _objs = d4_scene(OPT_D4_ROW, box=OPT_D4_BOX)
    CASES[f"d4o{_i}"] = {**_base, "objects": _objs}

CASES["d5o1"] = d5_case(
    {"box": OPT_D4_BOX, "card": obj("shida_card_oWN", 0.63, 0.24, name="card"),
     "towel": dict(obj("shida_towel", 0.44, 0.03, z=TZ + 0.05), shape="drop"),
     "towel2": dict(obj("shida_towel_pink", 0.44, -0.21, z=TZ + 0.09), shape="drop")},
    ["towel", "towel2"])

for _k, _c in CASES.items():
    _c["demo"] = _k[:2]
    _c.setdefault("dark", False)
    _c.setdefault("disturb", None)
    if "card_pos" in _c and "card" in _c["objects"]:
        _c["objects"]["card"]["pos"][:2] = list(_c["card_pos"])

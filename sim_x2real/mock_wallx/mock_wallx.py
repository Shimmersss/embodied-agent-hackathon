"""Scripted stand-in for the WALLX native service (方案A), speaking the same protocol as the
PolicySpace gateway `wallx_quanta_x1_whole_body` expects on ws://127.0.0.1:8002.

Request : {"views": {camera_front/left/right: JPEG b64}, "state": {follow1_pos[7], follow2_pos[7],
           velocity_decomposed_odom[3], lift[1], head_pos[2]}, "instruction": str}
Response: {"follow1_pos"(left) / "follow2_pos"(right): [32,7] xyz + euler_xyz delta from the
           reset-home EE pose in lift_link frame + gripper (0 closed, 1 open),
           "velocity_decomposed_odom": [32,3], "lift": [32,1], "head_pos": [32,2]}

Unlike real WALLX it does NOT look at the images: it plans from privileged object poses that the
sim-side hook (shida_state_hook) writes to SHIDA_STATE_FILE right before every request.  It exists
to exercise scenes, protocol, chunk timing, IK reach and scoring until the WALLX key arrives.
"""
from __future__ import annotations

import json
import re
import math
import os
import sys
import time

import msgpack
import msgpack_numpy
import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp
from websockets.sync.server import serve

H = 32                       # rows per chunk (1 row = 1 env step = 1/30 s)
DT = 1.0 / 30.0
STATE_FILE = os.environ.get("SHIDA_STATE_FILE", "/home/chase/LZX/shida/state/world.json")
LOG_FILE = os.environ.get("SHIDA_MOCK_LOG", "/home/chase/LZX/shida/state/mock_log.jsonl")
MOCK_STATUS = os.environ.get("SHIDA_MOCK_STATUS", "/home/chase/LZX/shida/state/mock_status")
LIFT = 0.379
HEAD = np.array([0.0, float(os.environ.get("SHIDA_HEAD_PITCH", "0.24"))])  # yaw, pitch (rad); +pitch looks down in this model
TCP = np.array([float(os.environ.get("SHIDA_TCP_X", "0.20")), 0.0, -0.011])    # grasp centre in gripper_base_link frame
VMAX, WMAX = 0.30, 1.6                 # m/s, rad/s command speed limits
DOWN = R.from_euler("y", 90, degrees=True)
TABLE_Z = 0.75
_c = [float(v) for v in os.environ.get("SHIDA_CLAMP", "0.29,0.56,0.32,0.755,0.88").split(",")]
CLAMP_LO, CLAMP_HI = np.array([_c[0], -_c[2], _c[3]]), np.array([_c[1], _c[2], _c[4]])   # TCP workspace limits (world)
HOME_GRIP = 0.0                        # closed at home: open fingertips would sweep tall objects (e.g. the D2 bottle)


def log(**kw):
    kw["t"] = round(time.time(), 3)
    with open(LOG_FILE, "a") as f:
        f.write(json.dumps(kw) + "\n")
    print(json.dumps(kw, ensure_ascii=False), flush=True)


def yaw_of(q_xyzw):
    return float(R.from_quat(q_xyzw).as_euler("xyz")[2])


def wrap(a, period):
    """Wrap angle a into (-period/2, period/2]."""
    return (a + period / 2) % period - period / 2


class World:
    def __init__(self, d):
        self.d = d
        self.lift_p = np.array(d["lift_link"]["pos"])
        self.lift_R = R.from_quat(d["lift_link"]["quat_xyzw"])
        self.home = {a: (np.array(d[f"_{a}_ee_ref"]["pos"]), R.from_quat(d[f"_{a}_ee_ref"]["quat_xyzw"]))
                     for a in ("left", "right")}

    def obj(self, name):
        o = self.d["objects"][name]
        return np.array(o["pos"]), R.from_quat(o["quat_xyzw"])

    def to_lift(self, p_w, R_w=None):
        p = self.lift_R.inv().apply(np.asarray(p_w) - self.lift_p)
        return p, (self.lift_R.inv() * R_w if R_w is not None else None)

    def ee_lift(self, arm):
        b = self.d[f"{arm}_arm_gripper_base_link"]
        return self.to_lift(b["pos"], R.from_quat(b["quat_xyzw"]))

    def grip(self, arm):
        return float(self.d.get("joints", {}).get(f"{arm}_arm_gripper", 0.0)) / 1.89


def up(g, dz):
    """Point above g by dz, capped at 0.875 m but at least 2.5 cm above g."""
    z = max(g[2] + 0.025, min(g[2] + dz, 0.875))
    return np.array([g[0], g[1], z])


def topdown(yaw):
    return R.from_euler("z", yaw) * DOWN


def base_for_tcp(tcp_w, R_w):
    return np.asarray(tcp_w) - R_w.apply(TCP)


class Step:
    """One waypoint: per-arm (tcp world pos, world rot, gripper) targets; None = hold arm at home."""

    def __init__(self, label, targets, tol=0.012, dwell=0, timeout=10, settle=0, vmax=None, lift=None):
        self.label, self.targets, self.tol, self.dwell, self.timeout, self.settle = label, targets, tol, dwell, timeout, settle
        self.vmax = vmax
        self.lift = lift
        self.last_err = {}
        self.chunks = 0
        self.reached_chunks = 0


class Script:
    """Generator-based task script: yields Steps; can read the world between steps."""

    def __init__(self, gen_fn):
        self.gen_fn = gen_fn
        self.gen = None
        self.step = None
        self.done = False

    def current(self, world):
        if self.gen is None:
            self.gen = self.gen_fn(world)
        if self.step is None and not self.done:
            try:
                self.step = next(self.gen)
                log(event="step_start", label=self.step.label)
            except StopIteration:
                self.done = True
        return self.step

    def advance(self):
        log(event="step_done", label=self.step.label, chunks=self.step.chunks)
        self.step = None


# ----------------------------------------------------------------------------- skills
def home_targets():
    return {"left": "home", "right": "home"}


def pick(world, arm, obj, grasp_dz=0.006, yaw=None, period=math.pi / 2, open_w=0.55, lift_h=0.08, approach=0.08,
         tcp_offset=None, retries=2, min_rise=0.02, open_after_approach=False):
    """Top-down pick with a lift check; returns True when the object rose >= min_rise."""
    other = "right" if arm == "left" else "left"
    for attempt in range(retries + 1):
        w = yield_world() or world
        p, Ro = w.obj(obj)
        z0 = p[2]
        y = wrap(yaw_of(Ro.as_quat()), period) if yaw is None else yaw
        Rg = topdown(y)
        g = p + np.array([0, 0, grasp_dz]) + (np.zeros(3) if tcp_offset is None else np.asarray(tcp_offset))
        tag = f" (retry {attempt})" if attempt else ""
        above = up(g, approach)
        approach_grip = 0.0 if open_after_approach else open_w
        yield Step(f"{arm}: above {obj}{tag}", {arm: (above, Rg, approach_grip), other: "home"}, tol=0.02)
        if open_after_approach:
            yield Step(f"{arm}: open above {obj}{tag}", {arm: (above, Rg, open_w), other: "home"}, tol=0.02, dwell=1)
        yield Step(f"{arm}: descend to {obj}{tag}", {arm: (g, Rg, open_w), other: "home"}, tol=0.008, dwell=1, vmax=0.15)
        yield Step(f"{arm}: close on {obj}{tag}", {arm: (g, Rg, 0.0), other: "home"}, tol=0.02, dwell=2)
        yield Step(f"{arm}: lift {obj}{tag}", {arm: (up(g, lift_h), Rg, 0.0), other: "home"}, tol=0.02, vmax=0.12)
        w = yield_world()
        rise = w.obj(obj)[0][2] - z0
        log(event="grasp_check", obj=obj, arm=arm, attempt=attempt, rise=round(float(rise), 4))
        if rise >= min_rise:
            return True
        yield Step(f"{arm}: open after miss", {arm: (up(g, lift_h), Rg, open_w), other: "home"}, tol=0.03, dwell=1)
    return False


def place(world, arm, tcp_goal, yaw, label, approach=0.06, release_open=0.45, lower=True, stage_out=False, slide_back=0.0,
          retreat_vmax=None, close_above_box=False):
    Rg = topdown(yaw)
    g = np.asarray(tcp_goal)
    other = "right" if arm == "left" else "left"
    yield Step(f"{arm}: above {label}", {arm: (up(g, approach), Rg, 0.0), other: "home"}, tol=0.012, vmax=0.15)
    if lower:
        yield Step(f"{arm}: lower onto {label}", {arm: (g, Rg, 0.0), other: "home"}, tol=0.006, dwell=1, vmax=0.08)
    else:
        g = up(g, approach)
    yield Step(f"{arm}: release on {label}", {arm: (g, Rg, release_open), other: "home"}, tol=0.02, dwell=1, settle=1)
    if slide_back:   # tall object: fingers cannot rise above it, so slide out along -x through the open finger gap
        yield Step(f"{arm}: slide back from {label}", {arm: (g - np.array([slide_back, 0, 0]), Rg, release_open), other: "home"}, tol=0.015, vmax=0.08)
    else:
        if retreat_vmax:   # tall stack: lift a little straight up first, slowly, so open fingers do not drag the top
            yield Step(f"{arm}: ease up from {label}", {arm: (up(g, 0.02), Rg, release_open), other: "home"}, tol=0.01,
                       vmax=retreat_vmax, dwell=1)
        yield Step(f"{arm}: retreat from {label}", {arm: (up(g, approach), Rg, release_open), other: "home"}, tol=0.02,
                   **({"vmax": retreat_vmax} if retreat_vmax else {}))
    if close_above_box:
        # Turning toward home with open fingers swept the rim even after the roll was safely in the box.
        clear = up(g, approach + 0.025)
        yield Step(f"{arm}: clear the box rim", {arm: (clear, Rg, release_open), other: "home"}, tol=0.02)
        yield Step(f"{arm}: close above the box", {arm: (clear, Rg, 0.0), other: "home"}, tol=0.02, dwell=1)
    if stage_out:   # rotate back towards home only from an outer staging point, away from tall objects just placed
        sy = 0.30 if arm == "left" else -0.30
        yield Step(f"{arm}: stage out after {label}", {arm: ([0.38, sy, 0.86], Rg, HOME_GRIP), other: "home"}, tol=0.02)


# ----------------------------------------------------------------------------- task scripts
def case_plan():
    """What the case's rubric asks for (the oracle follows the case, not one fixed demo routine): objects in order,
    objects that must stay put, D2 plates. Read from shida_cases (SHIDA_CASE), None when unknown."""
    cid = os.environ.get("SHIDA_CASE")
    if not cid:
        return None
    try:
        sys.path.insert(0, "/home/chase/LZX/shida/hook")
        import shida_cases
        c = shida_cases.CASES[cid]
    except Exception as exc:
        log(event="case_plan_error", error=repr(exc))
        return None
    order, keep, plates, stack = [], set(), {}, {}
    for r in c["rubric"]:
        kind, args = r[1], r[2:]
        if kind in ("order_into_box", "stack_order") and args and isinstance(args[0], list):
            order = list(args[0])
        elif kind == "in_box_each" and args and isinstance(args[0], list):
            order += [o for o in args[0] if o not in order]
        elif kind in ("in_box", "lifted", "lifted_after_disturb") and args and isinstance(args[0], str):
            order += [args[0]] if args[0] not in order else []
        elif kind in ("on_plate", "upright_on_plate") and len(args) >= 2:
            order += [args[0]] if args[0] not in order else []
            plates[args[0]] = args[1]
        elif kind == "stack_layer":
            stack[args[1]] = args[0]
        elif kind in ("unmoved",) and args:
            keep |= set(args[0])
        elif kind in ("not_in_box", "not_on_plate") and args:
            keep.add(args[0])
        elif kind == "lifted_only" and len(args) >= 2:
            order += [args[0]] if args[0] not in order else []
            keep |= set(args[1])
    if stack and len(stack) >= len(order):              # d3c5 lists layers 3-4 only next to the full stack_order
        order = [stack[k] for k in sorted(stack)]
    order = c.get("cube_order") or c.get("towel_order") or order
    plan = {"order": [o for o in order if o not in keep], "keep": sorted(keep), "plates": plates,
            "disturb": (c.get("disturb") or {}).get("kind")}
    log(event="case_plan", case=cid, **plan)
    return plan


def script_d3(world):
    plan = case_plan()
    order = plan["order"] if plan and plan["order"] else ["cube_red", "cube_yellow", "cube_green", "cube_blue"]

    def put_cube(index):
        cube = order[index]
        below = order[index - 1] if index % 2 else None
        w = yield_world()
        p, _ = w.obj(cube)
        arm = side(p)
        if not (yield from pick(w, arm, cube, open_w=1.0)):
            log(event="give_up", obj=cube)
            return False
        w = yield_world()
        if below is None:
            p, _ = w.obj("plate_pink")
            slots = (0.0,) if len(order) <= 2 else (0.037, -0.037) if len(order) <= 4 else (0.05, 0.0, -0.05)
            p = p + [0, slots[index // 2], 0.003 + 0.0125]
            yaw = 0.0
        else:
            p, rotation = w.obj(below)
            p = p + [0, 0, 0.025]
            yaw = wrap(yaw_of(rotation.as_quat()), math.pi / 2)
        yield from place(w, arm, p + [0, 0, 0.012], yaw, f"pair {index // 2 + 1} layer {index % 2 + 1}",
                         release_open=0.6)
        return True

    for k in range(len(order)):
        if not (yield from put_cube(k)):
            break
        if k % 2:
            yield Step("observe stable pair", home_targets(), tol=0.03, dwell=4)
        if k == 1 and plan and plan.get("disturb") == "unstack_pair_top":
            w = yield_world()
            if w.obj(order[1])[0][2] - w.obj(order[0])[0][2] < 0.016 and not (yield from put_cube(k)):
                break
    yield Step("both arms home", home_targets(), tol=0.02, dwell=4)


def side(p):
    return "left" if p[1] > 0 else "right"


def script_d1(world):
    """Tape rolls into the box in card order; grasp across the outer diameter, release just above the rim."""
    plan = case_plan()
    order = plan["order"] if plan and plan["order"] else ["tape_red", "tape_black", "tape_dirty_yellow", "tape_purple"]
    box_p, _ = world.obj("box")
    # Box interior is 17.2 x 24.2 cm: two columns (y = +-0.055) of two layers. Rolls are lowered into place rather
    # than dropped (dropped rolls bounced out), and released with a 0.55 opening so the fingers clear the side walls.
    slots = {"tape_red": (0.055, 0), "tape_black": (-0.055, 0), "tape_dirty_yellow": (-0.055, 1), "tape_purple": (0.055, 1)}
    floor = TABLE_Z + 0.0045                     # box bottom plate top
    for tape in order:
        w = yield_world()
        if tape not in w.d.get("objects", {}):        # d1c1 has only the red roll (crashed the mock after it)
            continue
        p, _ = w.obj(tape)
        # the arm on the box's side does pick and place: the right arm reaching to the left box only got to
        # z 0.75-0.79 (below the 7.5 cm wall top) and pushed / lifted the box (d1c3 oracle, or13); picking across
        # the body at table height is reachable
        arm = side(box_p) if os.environ.get("SHIDA_ORACLE_BOX_ARM", "1") == "1" else side(p)
        # yaw pi/2: fingers close/open along x, where the box interior leaves ~4 cm per side (along y the fingers hit
        # the side wall on release, and the kinematic box then shoves the free-standing robot base)
        ok = yield from pick(w, arm, tape, grasp_dz=0.004, yaw=math.pi / 2, lift_h=0.08, open_w=1.0)
        if not ok:
            log(event="give_up", obj=tape)
            continue
        dy, layer = slots.get(tape) or list(slots.values())[order.index(tape) % 4]
        centre_z = floor + 0.01 + 0.02 * layer + (0.0025 if tape == "tape_purple" else 0.0)
        goal = [box_p[0], box_p[1] + dy, centre_z + 0.004 + 0.008]
        yield from place(yield_world(), arm, goal, math.pi / 2, f"box slot for {tape}", approach=0.08, release_open=0.6)
    yield Step("both arms home", home_targets(), tol=0.02, dwell=2)


def script_d2(world):
    """Sort: card box + bottle -> blue (card box first: a carried box cannot clear a standing 14 cm bottle), battery -> red, tissue -> yellow."""
    plate_top = lambda w, n: w.obj(n)[0] + np.array([0, 0, 0.003])
    # card box: long side along y on the far half of the blue plate
    w = yield_world()
    plan = case_plan()
    want = set(plan["order"]) if plan and plan["order"] else {"card_box", "bottle", "battery", "tissue"}
    have = lambda w, n: n in w.d.get("objects", {}) and n in want   # noqa: E731  (A-board cases: one to four items)
    ok = False
    if have(w, "card_box"):
        p, _ = w.obj("card_box")
        half_h = float(p[2]) - TABLE_Z                 # 0.009 lying flat, 0.029 standing on its long edge (D2 now)
        ok = yield from pick(w, side(p), "card_box", grasp_dz=0.004, period=math.pi)
    if ok:
        t = plate_top(yield_world(), "plate_blue")
        yield from place(yield_world(), side(p), [t[0] + 0.01, t[1] + 0.04, t[2] + half_h + 0.004 + 0.006], 0.0, "blue plate (card box)")
    # bottle: grasp the shoulder (10 cm above its base), set it upright on the near half of the blue plate
    w = yield_world()
    ok = False
    if have(w, "bottle"):
        p, _ = w.obj("bottle")
        ok = yield from pick(w, side(p), "bottle", grasp_dz=0.085, yaw=0.0, lift_h=0.05, approach=0.03)
    if ok:
        t = plate_top(yield_world(), "plate_blue")
        yield from place(yield_world(), side(p), [t[0] - 0.03, t[1] - 0.04, t[2] + 0.085 + 0.004], 0.0, "blue plate (bottle)", approach=0.03, stage_out=True, slide_back=0.09, release_open=0.6)
    for obj, plate, half in (("battery", "plate_red", 0.016), ("tissue", "plate_yellow", 0.010)):
        w = yield_world()
        if not have(w, obj):
            continue
        p, _ = w.obj(obj)
        ok = yield from pick(w, side(p), obj, grasp_dz=0.004, period=math.pi)
        if ok:
            t = plate_top(yield_world(), plate)
            yield from place(yield_world(), side(p), [t[0], t[1], t[2] + half + 0.004 + 0.006], 0.0, plate)
    yield Step("both arms home", home_targets(), tol=0.02, dwell=2)


TOWEL_NX = 21


def towel_nodes(w):
    return np.asarray(w.d.get("deformables", {}).get("towel", {}).get("nodes") or [], dtype=float).reshape(-1, 3)


def towel_covering(w, items, radius=0.05, z_above=0.04):
    n = towel_nodes(w)
    out = []
    for it in items:
        if it not in w.d.get("objects", {}):          # d4c1 has only the card box (KeyError crashed the mock)
            continue
        p, _ = w.obj(it)
        over = (np.linalg.norm(n[:, :2] - p[:2], axis=1) < radius) & (n[:, 2] < p[2] + z_above)
        if over.any():
            out.append(it)
    return out


def pinch_and_drag(w, arm, node_xy_z, inward, to_xy, label):
    """Pinch the towel at an edge point (fingers closing across the edge), lift, carry, lay down, release."""
    other = "right" if arm == "left" else "left"
    e = np.asarray(node_xy_z, dtype=float)
    g = np.array([e[0] + inward[0], e[1] + inward[1], max(e[2], TABLE_Z) + 0.004])
    Rg = topdown(0.0)
    yield Step(f"{arm}: above towel {label}", {arm: (up(g, 0.07), Rg, 1.0), other: "home"}, tol=0.02)
    yield Step(f"{arm}: down to towel {label}", {arm: (g, Rg, 1.0), other: "home"}, tol=0.008, dwell=1, vmax=0.10)
    yield Step(f"{arm}: pinch towel {label}", {arm: (g, Rg, 0.0), other: "home"}, tol=0.02, dwell=2)
    lift = np.array([g[0], g[1], 0.86])
    yield Step(f"{arm}: lift towel {label}", {arm: (lift, Rg, 0.0), other: "home"}, tol=0.02, vmax=0.10)
    carry = np.array([to_xy[0], to_xy[1], 0.86])
    yield Step(f"{arm}: carry towel {label}", {arm: (carry, Rg, 0.0), other: "home"}, tol=0.02, vmax=0.10)
    lay = np.array([to_xy[0], to_xy[1], 0.79])
    yield Step(f"{arm}: lay towel {label}", {arm: (lay, Rg, 0.0), other: "home"}, tol=0.02, vmax=0.08)
    yield Step(f"{arm}: release towel {label}", {arm: (lay, Rg, 1.0), other: "home"}, tol=0.03, dwell=1)
    yield Step(f"{arm}: clear of towel {label}", {arm: (up(lay, 0.07), Rg, 1.0), other: "home"}, tol=0.03)


def script_d4(world):
    """Drag the towel to the left side in two pinches (left arm), then box the four items (right arm)."""
    items = ["tape_red", "card_box", "battery", "tissue"]
    plan = case_plan()
    order = os.environ.get("SHIDA_D4_ORDER", ",".join(items)).split(",")
    if plan is not None:                                  # only what the case asks (d4c1: none, d4c2: the battery)
        order = [o for o in plan["order"] if o in items]
    yield Step("let towel settle", home_targets(), tol=0.05, dwell=2)
    w = yield_world()
    n = towel_nodes(w)
    if os.environ.get("SHIDA_D4_SKIP_TOWEL"):
        log(event="towel_skipped")
    elif len(n) == 0:
        log(event="no_towel_state")
    else:
        # edge midpoints by position (the towel grid changed from 21 x 21 to 16 x 21 nodes; indices crashed the mock)
        def edge_mid(sign):
            band = n[sign * n[:, 1] > sign * (n[:, 1].max() if sign > 0 else n[:, 1].min()) - 0.02] if sign > 0 else \
                n[n[:, 1] < n[:, 1].min() + 0.02]
            return band[np.argsort(band[:, 0])[len(band) // 2]]
        left_edge = edge_mid(+1)                                 # max-y edge
        log(event="towel_left_edge", p=[round(v, 3) for v in left_edge])
        yield from pinch_and_drag(w, "left", left_edge, (0.0, -0.015), (left_edge[0], 0.30), "left edge")
        for attempt in range(2):
            w = yield_world()
            cov = towel_covering(w, items)
            log(event="towel_check", attempt=attempt, covering=cov)
            if not cov:
                break
            n = towel_nodes(w)
            right_edge = edge_mid(-1)                            # min-y edge
            log(event="towel_right_edge", p=[round(v, 3) for v in right_edge])
            yield from pinch_and_drag(w, "left", right_edge, (0.0, 0.015), (right_edge[0], 0.31), f"fold {attempt + 1}")
    slots = {"tape_red": (-0.05, 0.02), "card_box": (0.05, 0.02), "battery": (-0.05, -0.03), "tissue": (0.05, -0.03)}
    periods = {"tape_red": math.pi / 2, "card_box": math.pi, "battery": math.pi, "tissue": math.pi}
    for it in order:
        w = yield_world()
        box_p, _ = w.obj("box")
        ok = yield from pick(w, "right", it, grasp_dz=0.004, period=periods[it], open_w=1.0 if it.startswith("tape") else 0.55)
        if not ok:
            log(event="give_up", obj=it)
            continue
        dx, dy = slots[it]
        yield from place(yield_world(), "right", [box_p[0] + dx, box_p[1] + dy, 0.855], 0.0, f"box ({it})", approach=0.0, lower=False, release_open=1.0)
    yield Step("both arms home", home_targets(), tol=0.02, dwell=2)


def script_pick_test(world):
    dz = float(os.environ.get("SHIDA_GRASP_DZ", "0.0"))
    yield from pick(world, "left", "cube_red", grasp_dz=dz, lift_h=0.08)
    yield Step("hold", {"left": (world.obj("cube_red")[0] + [0, 0, 0.08 + dz], topdown(wrap(yaw_of(world.obj("cube_red")[1].as_quat()), math.pi / 2)), 0.0), "right": "home"}, dwell=3)


def _grid(name, default):
    v = os.environ.get(name)
    return tuple(float(s) for s in v.split(",")) if v else default


def script_reach(world):
    res = []
    for lift in _grid("SHIDA_REACH_LIFT", (0.379, 0.55)):
        yield Step(f"lift {lift}", home_targets(), lift=lift, tol=0.02, dwell=1)
        for z in _grid("SHIDA_REACH_Z", (0.80, 0.86)):
            for x in _grid("SHIDA_REACH_X", (0.38, 0.44, 0.50, 0.56, 0.62)):
                for y in _grid("SHIDA_REACH_Y", (0.30, 0.20, 0.10, 0.0)):
                    st = Step(f"reach L lift={lift} x={x} y={y} z={z}", {"left": ([x, y, z], topdown(0.0), 1.0), "right": "home"},
                              tol=0.005, dwell=1, timeout=3, lift=lift)
                    yield st
                    res.append([lift, z, x, y, round(st.last_err.get("left", -1), 4)])
                    log(event="reach", lift=lift, z=z, x=x, y=y, err=res[-1][-1])
    log(event="reach_table", rows=res)


# ----------------------------------------------------------------------------- atomic mode (agent harness)
# SHIDA_MOCK_MODE=atomic: every instruction is ONE sub-instruction from the agent (agent/prompts.py GRAMMAR).
# The mock runs that primitive once, then holds the final pose until the instruction changes, like a policy
# that has finished. It never reports success: the agent must judge from the images.
# SHIDA_FAIL_RATE injects failures (grasp too high = miss; slip = drop during carry) to test the agent's recovery.
ATOMIC = os.environ.get("SHIDA_MOCK_MODE") == "atomic"
ORACLE = bool(os.environ.get("AGENT_ORACLE"))
FAIL_RATE = float(os.environ.get("SHIDA_FAIL_RATE", "0"))
RNG = np.random.default_rng(int(os.environ.get("SHIDA_FAIL_SEED", "0")))
TYPES = [("tape", ("tape", "roll")), ("cube", ("cube", "block")), ("card_box", ("card box", "card-box", "playing-card", "playing card")),
         ("bottle", ("bottle",)), ("battery", ("battery",)), ("tissue", ("tissue",)), ("marker", ("marker", " pen")),
         ("hand_towel", ("hand towel", "hand-towel")), ("towel", ("towel",)), ("box", ("box",))]
COLOURS = [("dirty_yellow", ("earth-yellow", "earth yellow", "dirty yellow", "dirty-yellow", "ochre", "mustard")),
           ("red", ("red",)), ("black", ("black",)), ("yellow", ("yellow",)), ("purple", ("purple", "violet")),
           ("green", ("green",)), ("blue", ("blue",)), ("pink", ("pink",)), ("orange", ("orange",))]
# A-board case geometry (hand-over spot) when SHIDA_CASE is set; shida_cases lives in the hook directory
sys.path.insert(0, os.environ.get("SHIDA_HOOK_DIR", "/home/chase/LZX/shida/hook"))
try:
    import shida_cases as _cases
    CASE = _cases.CASES.get(os.environ.get("SHIDA_CASE", ""), {})
    HANDOVER = tuple(CASE.get("handover", _cases.HANDOVER))
except Exception:
    CASE, HANDOVER = {}, (0.34, -0.03)
HALF_H = {"tape": 0.010, "tape_purple": 0.0125, "cube": 0.0125, "card_box": 0.009, "battery": 0.016, "tissue": 0.010,
          "marker": 0.012, "bottle": 0.025}


def _inject(kind):
    hit = FAIL_RATE > 0 and RNG.random() < FAIL_RATE
    return hit


def resolve(w, phrase, kind=None):
    """Natural-language object phrase -> sim object name, or None."""
    s = phrase.lower()
    typ = next((t for t, keys in TYPES if any(k in s for k in keys)), None) if kind is None else kind
    col = next((c for c, keys in COLOURS if any(k in s for k in keys)), None)
    names = list(w.d["objects"].keys())
    if typ in ("tape", "cube", "plate"):
        if typ == "tape":     # how a VLM may name the rendered tape colours
            if col in ("yellow", None) and any(k in s for k in ("beige", "cream", "tan", "khaki", "sand")):
                col = "dirty_yellow"
            col = {"yellow": "dirty_yellow", "pink": "red"}.get(col, col)
            if col is None and any(k in s for k in ("magenta", "crimson")):
                col = "red"
        if col == "dirty_yellow" and typ != "tape":
            col = "yellow"
        cand = f"{typ}_{col}"
        return cand if cand in names else None
    if typ == "box":
        return "box" if "box" in names else None
    return typ if typ in names else None


def parse_instruction(w, inst):
    s = inst.lower()
    s = s.split(":", 1)[1] if s.split(":", 1)[0].strip() in ("try again", "try once more", "again") or s.startswith("attempt") else s
    arm = "left" if "left arm" in s else ("right" if "right arm" in s else None)
    if "return" in s and "home" in s:
        return {"kind": "home"}
    if "towel" in s and "hand towel" not in s:
        key = "towel2" if "pink towel" in s else "towel"
        cloth = w.d.get("deformables", {}).get(key, {}).get("nodes") or []
        if len(cloth) == 351 or (len(cloth) == 336 and os.environ.get("SHIDA_CASE", "").startswith("d5")):
            if "folded" in s and "box" in s:
                return {"kind": "boxed_cloth", "key": key}
            if s.strip().startswith("fold"):
                return {"kind": "fold_cloth", "key": key}
    if "towel" in s and "hand towel" not in s and any(k in s for k in ("fold", "pull", "lift", "flip", "move")):
        return {"kind": "towel"}
    m = re.search(r"stand (?:the )?(.+?) upright (?:on|onto) (?:the )?(.+?)(?: with| using|\.|$)", s)
    if m:
        return {"kind": "place", "obj": resolve(w, m.group(1)), "target": ("plate", resolve(w, m.group(2), kind="plate")), "arm": arm}
    m = re.search(r"pick up (?:the )?(.+?)(?: with| using| from|\.|$)", s)
    if m:
        return {"kind": "pick", "obj": resolve(w, m.group(1)), "arm": arm}
    m = re.search(r"(?:place|put|stack) (?:the )?(.+?)(?: down)? (into|onto|on top of|on|in|at) (?:the )?(.+?)(?: with| using|\.|$)", s)
    if m:
        obj, dest = resolve(w, m.group(1)), m.group(3)
        if "hand-over" in dest or "handover" in dest or "hand over" in dest:
            target = ("handover", "handover")
        elif "table" in dest:
            target = ("table", "left" if "left" in dest else ("right" if "right" in dest else (arm or "left")))
        elif "box" in dest and "card" not in dest:
            target = ("box", "box")
        elif "plate" in dest:
            region = next((side for side in ("left", "right") if f"{side} side" in dest), None)
            target = (f"plate_{region}" if region and "pink" in dest else "plate", resolve(w, dest, kind="plate"))
        elif "cube" in dest:
            target = ("cube", resolve(w, dest, kind="cube"))
        else:
            target = (None, None)
        return {"kind": "place", "obj": obj, "target": target, "arm": arm}
    return {"kind": "unknown"}


PICK_ARGS = {"tape": dict(grasp_dz=0.008, open_w=0.62), "cube": dict(open_w=0.5),
             "card_box": dict(grasp_dz=0.004, period=math.pi), "bottle": dict(grasp_dz=0.085, yaw=0.0, lift_h=0.05, approach=0.03),
             "battery": dict(grasp_dz=0.004, period=math.pi), "tissue": dict(grasp_dz=0.004, period=math.pi),
             "marker": dict(grasp_dz=0.002, period=math.pi)}
SKIP_NEIGHBOUR = ("plate", "box", "card", "table", "towel", "hand_towel")


def kind_of(obj):
    return obj.split("_")[0] if obj.startswith(("tape", "cube")) else obj


def has_towel(w):
    return bool(w.d.get("deformables", {}).get("towel"))


def box_pose(w):
    p, Rb = w.obj("box")
    return p, yaw_of(Rb.as_quat())


def finger_axis(yaw):
    return np.array([-math.sin(yaw), math.cos(yaw)])


def bottle_axis(w):
    _, Rb = w.obj("bottle")
    return Rb.apply([0.0, 0.0, 1.0])


def atomic_pick(w, ctrl, arm, obj):
    args = dict(PICK_ARGS.get(kind_of(obj), {}))
    p, Ro = w.obj(obj)
    if obj.startswith("tape") and not has_towel(w) and "box" in w.d["objects"]:
        box, args["yaw"] = box_pose(w)                 # D1: fingers across the box's short side (see script_d1)
        if ORACLE and side(box) == arm and np.linalg.norm(p[:2] - HANDOVER) < 0.09:
            # The receiving arm turns out of its home pose over the box. Open only above the roll.
            args.update(open_after_approach=True, open_w=0.48, approach=0.11)
    if obj == "bottle" and bottle_axis(w)[2] < 0.5:   # lying bottle: grasp its middle across the body
        a = bottle_axis(w)
        args = dict(grasp_dz=0.0, yaw=math.atan2(a[1], a[0]), open_w=0.55, lift_h=0.09, approach=0.12,  # high: a low sideways approach knocked the bottle off
                    tcp_offset=[a[0] * 0.07, a[1] * 0.07, 0.0])
        ctrl.bottle_lying = True
    # neighbours within 6 cm (touching cubes, stacked pairs): close the fingers across the free direction, open less
    # neighbours within 15 cm: close the fingers across the free direction (an open G gripper spans ~13-21 cm)
    near = [np.asarray(v["pos"][:2]) - p[:2] for k, v in w.d["objects"].items()
            if k != obj and not k.startswith(SKIP_NEIGHBOUR) and np.linalg.norm(np.asarray(v["pos"][:2]) - p[:2]) < 0.15
            and abs(v["pos"][2] - p[2]) < 0.03]
    if near and obj != "bottle":
        base = wrap(yaw_of(Ro.as_quat()), args.get("period", math.pi / 2)) if "yaw" not in args else args["yaw"]
        cands = [base, base + math.pi / 2] if kind_of(obj) != "tape" else [base + k * math.pi / 8 for k in range(8)]
        # weight by closeness: a neighbour along the finger axis is what gets swept
        score = lambda y: max(abs(float(finger_axis(y) @ (n / (np.linalg.norm(n) + 1e-9)))) * (0.15 / max(np.linalg.norm(n), 0.02))
                              for n in near)
        args["yaw"] = min(cands, key=score)
        if min(np.linalg.norm(n) for n in near) < 0.06:
            args["open_w"] = min(args.get("open_w", 0.55), 0.42)
        log(event="pick_neighbours", obj=obj, n=len(near), yaw=round(args["yaw"], 3))
    if _inject("miss"):
        args["grasp_dz"] = args.get("grasp_dz", 0.006) + 0.045
        log(event="inject", kind="miss", obj=obj, arm=arm)
    ok = yield from pick(w, arm, obj, retries=1 if ORACLE else 0, **args)
    ctrl.held[arm] = obj if ok or not ORACLE else None
    ctrl.grasp_yaw[arm] = args.get("yaw")
    log(event="atomic_pick_end", obj=obj, arm=arm, privileged_ok=ok)


def bottle_upright(w, ctrl, arm, plate):
    """Lying bottle held across its middle -> rotate it upright (gripper horizontal) and stand it on the plate."""
    other = "right" if arm == "left" else "left"
    a = bottle_axis(w)
    a_xy = np.array([a[0], a[1], 0.0])
    a_xy /= np.linalg.norm(a_xy) + 1e-9
    k = np.cross(a_xy, [0, 0, 1.0])
    Rg0 = topdown(ctrl.grasp_yaw.get(arm) or math.atan2(a[1], a[0]))
    Rg = R.from_rotvec(k / (np.linalg.norm(k) + 1e-9) * math.pi / 2) * Rg0
    t = w.obj(plate)[0] + np.array([0.0, 0.0, 0.003])
    goal = np.array([t[0] + 0.03, t[1] - 0.035, t[2] + 0.07 + 0.008])     # near-right part of the plate (card box sits far-left)
    yield Step(f"{arm}: raise bottle", {arm: (up(w.obj("bottle")[0] + np.r_[a_xy[:2] * 0.07, 0], 0.10), Rg0, 0.0), other: "home"}, tol=0.02, vmax=0.12)
    yield Step(f"{arm}: turn bottle upright", {arm: (goal + np.array([0, 0, 0.06]), Rg, 0.0), other: "home"}, tol=0.02, vmax=0.10, timeout=14)
    yield Step(f"{arm}: lower bottle onto {plate}", {arm: (goal, Rg, 0.0), other: "home"}, tol=0.008, dwell=1, vmax=0.06)
    yield Step(f"{arm}: release bottle", {arm: (goal, Rg, 0.6), other: "home"}, tol=0.02, dwell=1, settle=1)
    back = goal - np.array([0.10 * a_xy[0], 0.10 * a_xy[1], 0.0])
    yield Step(f"{arm}: slide back from bottle", {arm: (back, Rg, 0.6), other: "home"}, tol=0.015, vmax=0.06)
    yield Step(f"{arm}: lift clear of bottle", {arm: (back + np.array([0, 0, 0.06]), Rg, 0.6), other: "home"}, tol=0.02)
    ctrl.bottle_lying = False


def atomic_place(w, ctrl, arm, obj, target):
    tkind, tname = target
    if _inject("slip"):
        log(event="inject", kind="slip", obj=obj, arm=arm)
        cur = ctrl.last_targets.get(arm)
        if isinstance(cur, tuple):
            yield Step(f"{arm}: (injected) slip {obj}", {arm: (cur[0], cur[1], 0.6), "left" if arm == "right" else "right": "home"}, tol=0.03, dwell=2, settle=1)
    kw = {}
    yaw = 0.0
    if obj == "bottle" and getattr(ctrl, "bottle_lying", False) and tkind == "plate":
        yield from bottle_upright(w, ctrl, arm, tname)
        ctrl.held[arm] = None
        return
    if tkind == "box":
        box_p, by = box_pose(w)
        c, s_ = math.cos(by), math.sin(by)
        to_w = lambda lx, ly: (box_p[0] + c * lx - s_ * ly, box_p[1] + s_ * lx + c * ly)
        if has_towel(w):      # D4: drop from just above the rim into one of four slots
            slots = [(-0.05, 0.03), (0.05, 0.03), (-0.05, -0.03), (0.05, -0.03)]
            lx, ly = slots[ctrl.box_count % 4]
            x, y = to_w(lx, ly)
            goal, yaw, kw = [x, y, 0.845], by, dict(approach=0.0, lower=False, release_open=1.0)
        else:                 # D1: two columns along the long side, two layers, lowered in; fingers across the short side
            lx, layer = [(0.055, 0), (-0.055, 0), (-0.055, 1), (0.055, 1)][ctrl.box_count % 4]
            # prefer the column nearer to the placing arm on the first layer
            if ctrl.box_count % 2 == 0:
                cand = [to_w(0.055, 0), to_w(-0.055, 0)]
                arm_y = 1 if arm == "left" else -1
                lx = 0.055 if (cand[0][1] - cand[1][1]) * arm_y > 0 else -0.055
                ctrl.d1_first_col = lx
            else:
                lx = -getattr(ctrl, "d1_first_col", 0.055)
            layer = ctrl.box_count // 2
            x, y = to_w(lx, 0.0)
            centre_z = TABLE_Z + 0.0045 + 0.01 + 0.02 * layer + (0.0025 if obj == "tape_purple" else 0.0)
            goal, yaw, kw = [x, y, centre_z + 0.012], by, dict(
                approach=0.08, release_open=0.48 if ORACLE else 0.6, close_above_box=ORACLE)
        ctrl.box_count += 1
    elif tkind == "table":     # put it down on a free spot of the table on that side
        sgn = 1 if tname == "left" else -1
        hh = HALF_H.get(obj, HALF_H.get(kind_of(obj), 0.012))
        rad = lambda k: 0.15 if k == "box" else (0.095 if k.startswith("plate") else 0.055)
        others = [(np.asarray(v["pos"][:2]), rad(k)) for k, v in w.d["objects"].items()
                  if k != obj and not k.startswith(("table", "card"))]
        best, bc = None, -1.0
        for x in (0.36, 0.42, 0.48):
            for y in (0.06, 0.12, 0.18, 0.24, 0.30):
                q = np.array([x, sgn * y])
                c = min([np.linalg.norm(q - p_) - r_ for p_, r_ in others] or [1.0])
                if c > bc:
                    best, bc = q, c
        goal = [best[0], best[1], TABLE_Z + hh + 0.004 + 0.006]
        yaw = ctrl.grasp_yaw.get(arm) or 0.0
        kw = dict(release_open=0.6 if kind_of(obj) in ("tape", "cube") else 0.45)
        log(event="table_spot", obj=obj, spot=[round(v, 3) for v in best], clearance=round(bc, 3))
    elif tkind == "handover":
        hh = HALF_H.get(obj, HALF_H.get(kind_of(obj), 0.012))
        goal = [HANDOVER[0], HANDOVER[1], TABLE_Z + hh + 0.004 + 0.006]
        # fingers along x (towards/away from the robot): containers stand left/right of the spot and open fingers
        # pointing sideways hit them; rise straight up before leaving (a roll's hole can hook a finger)
        yaw = math.pi / 2
        release_open = 0.6
        if kind_of(obj) == "tape":
            release_open = 0.48 if ORACLE else 0.7
        kw = dict(release_open=release_open, approach=0.10)
    elif tkind in ("plate", "plate_left", "plate_right"):
        t = w.obj(tname)[0] + np.array([0, 0, 0.003])
        if obj == "card_box":
            goal, kw = [t[0] + 0.01, t[1] + 0.04, t[2] + 0.019], {}
        elif obj == "bottle":
            goal, kw = [t[0] - 0.03, t[1] - 0.04, t[2] + 0.089], dict(approach=0.03, stage_out=True, slide_back=0.09, release_open=0.6)
        elif obj.startswith("cube"):
            lateral = {"plate_left": 0.037, "plate_right": -0.037}.get(tkind, 0)
            goal, kw = [t[0], t[1] + lateral, t[2] + 0.0125 + 0.012], dict(release_open=0.6)
        else:
            half = HALF_H.get(obj, 0.012)
            goal = [t[0], t[1], t[2] + half + 0.01]
    elif tkind == "cube":
        sp, sR = w.obj(tname)
        # G fingertips rise and spread as they open. On higher layers, opening fully can pull the supporting cube away.
        release_z = 0.012 if ORACLE else 0.006
        goal = [sp[0], sp[1], sp[2] + 0.025 + 0.012 + release_z]
        yaw = wrap(yaw_of(sR.as_quat()), math.pi / 2)
        kw = dict(release_open=0.35, approach=0.035, retreat_vmax=0.04) if ORACLE else dict(release_open=0.85, retreat_vmax=0.04)
    else:
        log(event="atomic_bad_target", obj=obj, target=target)
        return
    yield from place(w, arm, goal, yaw, f"{tname} ({obj})", **kw)
    ctrl.held[arm] = None


def towel_corners(n):
    """Near-left and near-right towel points (robot side), from the current nodes."""
    left = n[int(np.argmax(n[:, 1] - n[:, 0]))]
    right = n[int(np.argmax(-n[:, 1] - n[:, 0]))]
    return left, right


def atomic_towel(w, ctrl):
    """Both arms pinch the two near corners, lift, carry them over to the far side and lay the towel down folded
    (organiser: 'pinch two corners, lift towards the far side')."""
    n = towel_nodes(w)
    if len(n) == 0:
        log(event="no_towel_state")
        return
    # pinch the near edge at y = +-0.16 (inside the towel's sides), 2 cm in from where the edge is now, never off the
    # table edge (x >= 0.33): a soft towel drapes over the table's near edge and a gripper sent there gets caught
    def edge_point(ys):
        band = n[np.abs(n[:, 1] - ys) < 0.03]
        band = band[band[:, 2] > TABLE_Z - 0.002] if len(band[band[:, 2] > TABLE_Z - 0.002]) else band
        x = float(band[:, 0].min()) if len(band) else 0.33
        return np.array([max(x + 0.02, 0.33), ys, 0.0])

    def pinch_z(p):
        near = n[np.linalg.norm(n[:, :2] - p[:2], axis=1) < 0.025]
        cz = float(np.median(near[:, 2])) if len(near) else TABLE_Z
        return TABLE_Z + 0.013 if cz < TABLE_Z + 0.008 else cz + 0.007     # tips ~6 mm into the cloth layer
    # y extent of the NEAR edge band (a corner can be crumpled inwards; the far side is wider then)
    flat = n[n[:, 2] > TABLE_Z - 0.002]
    flat = flat if len(flat) else n
    near = flat[flat[:, 0] < max(float(flat[:, 0].min()), 0.31) + 0.06]
    near = near if len(near) >= 4 else flat
    ymax, ymin = float(near[:, 1].max()), float(near[:, 1].min())
    gl, gr = edge_point(min(0.16, ymax - 0.03)), edge_point(max(-0.16, ymin + 0.03))
    gl[2], gr[2] = pinch_z(gl), pinch_z(gr)
    log(event="towel_pinch", left=[round(v, 3) for v in gl], right=[round(v, 3) for v in gr])
    Rg = topdown(math.pi / 2)
    far = min(0.56, max(n[:, 0]) - 0.01)
    both = lambda pl, pr, g: {"left": (pl, Rg, g), "right": (pr, Rg, g)}
    # come in high and descend vertically: a low lateral approach sweeps the near corner inwards
    yield Step("both: high above towel corners", both(up(gl, 0.13), up(gr, 0.13), 0.45), tol=0.02)
    yield Step("both: above towel corners", both(up(gl, 0.06), up(gr, 0.06), 0.45), tol=0.02, vmax=0.10)
    yield Step("both: down to towel corners", both(gl, gr, 0.45), tol=0.008, dwell=1, vmax=0.10)
    yield Step("both: pinch towel corners", both(gl, gr, 0.0), tol=0.02, dwell=4)
    yield Step("both: lift towel", both(gl + [0.02, 0, 0.08], gr + [0.02, 0, 0.08], 0.0), tol=0.02, vmax=0.06)
    mid_l, mid_r = np.array([0.46, gl[1], 0.86]), np.array([0.46, gr[1], 0.86])
    yield Step("both: carry towel over", both(mid_l, mid_r, 0.0), tol=0.02, vmax=0.06)
    lay_l, lay_r = np.array([far, gl[1], 0.80]), np.array([far, gr[1], 0.80])
    yield Step("both: lay towel on far side", both(lay_l, lay_r, 0.0), tol=0.02, vmax=0.08)
    yield Step("both: release towel", both(lay_l, lay_r, 1.0), tol=0.03, dwell=1)
    yield Step("both: clear of towel", both(up(lay_l, 0.07), up(lay_r, 0.07), 1.0), tol=0.03)
    ctrl.towel_moves += 1


def make_atomic_script(ctrl, inst):
    def gen(world):
        w = yield_world() or world
        a = parse_instruction(w, inst)
        log(event="atomic", instruction=inst, parsed=a)
        if a["kind"] == "home":
            yield Step("both arms home", home_targets(), tol=0.02, dwell=2)
        elif a["kind"] == "towel":
            yield from atomic_towel(w, ctrl)
        elif a["kind"] == "fold_cloth":
            yield from towel_fold(w, a["key"], "x", "single fold")
        elif a["kind"] == "boxed_cloth":
            yield from towel_to_box(w, a["key"], "folded towel into box")
        elif a["kind"] == "pick" and a["obj"]:
            arm = a["arm"] or side(w.obj(a["obj"])[0])
            yield from atomic_pick(w, ctrl, arm, a["obj"])
        elif a["kind"] == "place" and a["obj"] and a["target"][1]:
            holding_arm = next((k for k, v in ctrl.held.items() if v == a["obj"]), None)
            arm = a["arm"] or holding_arm or side(w.obj(a["obj"])[0])
            if ORACLE and ctrl.held.get(arm) != a["obj"]:
                log(event="atomic_place_skipped", obj=a["obj"], arm=arm, reason="failed grasp")
            else:
                yield from atomic_place(w, ctrl, arm, a["obj"], a["target"])
        else:
            log(event="atomic_unparsed", instruction=inst, parsed=a)
        # finished (or not understood): hold the last commanded pose, as a policy with nothing left to do
        while True:
            yield Step("hold", dict(ctrl.last_targets), tol=1.0, dwell=10 ** 9, timeout=10 ** 9)
    return gen


# ----------------------------------------------------------------------------- D5 oracle (2026-11-25)
# Scripted folding with privileged towel nodes, to prove the D5 scene can be solved in the sim (towel physics, grasp
# assist, scoring) before WALLX is judged on it. Not a model of how WALLX should move.
def towel_nodes_k(w, key="towel"):
    return np.asarray(w.d.get("deformables", {}).get(key, {}).get("nodes") or [], dtype=float).reshape(-1, 3)


def _pinch_z(n, p):
    near = n[np.linalg.norm(n[:, :2] - p[:2], axis=1) < 0.025]
    cz = float(np.median(near[:, 2])) if len(near) else TABLE_Z
    return TABLE_Z + 0.013 if cz < TABLE_Z + 0.008 else cz + 0.007


def towel_fold(w, key, axis, label):
    """Fold in half: pinch two points on the low edge of `axis` (x: the near edge, y: the -y edge), carry them over
    and lay them on the opposite edge."""
    n = towel_nodes_k(w, key)
    if len(n) == 0:
        log(event="no_towel_state", key=key)
        return
    x0, x1, y0, y1 = n[:, 0].min(), n[:, 0].max(), n[:, 1].min(), n[:, 1].max()
    if axis == "x":
        yaw = math.pi / 2
        pl, pr = np.array([x0 + 0.02, y1 - 0.04, 0.0]), np.array([x0 + 0.02, y0 + 0.04, 0.0])
        dl, dr = np.array([x1 - 0.01, pl[1], 0.0]), np.array([x1 - 0.01, pr[1], 0.0])
    else:
        yaw = 0.0
        pl, pr = np.array([x1 - 0.03, y0 + 0.02, 0.0]), np.array([x0 + 0.03, y0 + 0.02, 0.0])
        dl, dr = np.array([pl[0], y1 - 0.01, 0.0]), np.array([pr[0], y1 - 0.01, 0.0])
    pl[2], pr[2] = _pinch_z(n, pl), _pinch_z(n, pr)
    top = float(n[:, 2].max())
    dl[2] = dr[2] = top + 0.03
    Rg = topdown(yaw)
    both = lambda a, b, g: {"left": (a, Rg, g), "right": (b, Rg, g)}   # noqa: E731
    log(event="d5_fold", key=key, axis=axis, pinch=[pl.round(3).tolist(), pr.round(3).tolist()], to=[dl.round(3).tolist(), dr.round(3).tolist()])
    yield Step(f"both: above {label}", both(up(pl, 0.10), up(pr, 0.10), 0.45), tol=0.02)
    yield Step(f"both: down to {label}", both(pl, pr, 0.45), tol=0.008, dwell=1, vmax=0.10)
    yield Step(f"both: pinch {label}", both(pl, pr, 0.0), tol=0.02, dwell=4)
    yield Step(f"both: lift {label}", both(up(pl, 0.10), up(pr, 0.10), 0.0), tol=0.02, vmax=0.06)
    mid = lambda a, b: (a + b) / 2 + [0, 0, 0.12]     # noqa: E731
    yield Step(f"both: carry {label} over", both(mid(pl, dl), mid(pr, dr), 0.0), tol=0.02, vmax=0.06)
    yield Step(f"both: lay {label}", both(dl, dr, 0.0), tol=0.015, vmax=0.06)
    yield Step(f"both: release {label}", both(dl, dr, 1.0), tol=0.03, dwell=2)
    yield Step(f"both: clear of {label}", both(up(dl, 0.08), up(dr, 0.08), 1.0), tol=0.03)


def towel_to_box(w, key, label):
    n = towel_nodes_k(w, key)
    bp, byaw = box_pose(w)
    x0, x1 = n[:, 0].min(), n[:, 0].max()
    yc = float(np.median(n[:, 1]))
    pl, pr = np.array([x1 - 0.02, yc + 0.03, 0.0]), np.array([x0 + 0.02, yc - 0.03, 0.0])
    pl[2], pr[2] = _pinch_z(n, pl), _pinch_z(n, pr)
    Rg = topdown(0.0)
    both = lambda a, b, g: {"left": (a, Rg, g), "right": (b, Rg, g)}   # noqa: E731
    half = (pl - pr) / 2
    cl, cr = bp + half, bp - half
    cl[2] = cr[2] = TABLE_Z + 0.16
    log(event="d5_box", key=key, pinch=[pl.round(3).tolist(), pr.round(3).tolist()], box=bp.round(3).tolist())
    yield Step(f"both: above {label}", both(up(pl, 0.10), up(pr, 0.10), 0.45), tol=0.02)
    yield Step(f"both: down to {label}", both(pl, pr, 0.45), tol=0.008, dwell=1, vmax=0.10)
    yield Step(f"both: pinch {label}", both(pl, pr, 0.0), tol=0.02, dwell=4)
    yield Step(f"both: lift {label}", both(up(pl, 0.14), up(pr, 0.14), 0.0), tol=0.02, vmax=0.06)
    yield Step(f"both: over the box ({label})", both(cl, cr, 0.0), tol=0.02, vmax=0.06)
    yield Step(f"both: lower into the box ({label})", both(cl - [0, 0, 0.07], cr - [0, 0, 0.07], 0.0), tol=0.02, vmax=0.05)
    yield Step(f"both: release in the box ({label})", both(cl - [0, 0, 0.07], cr - [0, 0, 0.07], 1.0), tol=0.03, dwell=2)
    yield Step(f"both: out of the box ({label})", both(cl + [0, 0, 0.05], cr + [0, 0, 0.05], 1.0), tol=0.03)


def script_d5(world):
    """Scripted diagnostic of the updated fold-and-store sequence."""
    plan = case_plan()
    keys = plan["order"] if plan else list(world.d.get("deformables", {}))
    if not keys:
        return
    yield Step("let towels settle", home_targets(), tol=0.05, dwell=3)
    for key in keys:
        yield from towel_fold(yield_world(), key, "x", f"{key} single fold")
        yield Step("clear the folded cloth", home_targets(), tol=0.03, dwell=3)
        if plan and plan.get("disturb") == "open_towel_fold":
            import shida_score
            if not any(shida_score.d5_fold_axes(towel_nodes_k(yield_world(), key))):
                yield from towel_fold(yield_world(), key, "x", f"{key} restore the fold")
        yield from towel_to_box(yield_world(), key, f"{key} into box")
        yield Step("both arms clear of the box", home_targets(), tol=0.03, dwell=2)
        w = yield_world()
        bp, rotation = w.obj("box")
        coords = rotation.inv().apply(towel_nodes_k(w, key) - bp)
        if not len(coords) or not ((np.abs(coords[:, :2]) <= (0.125, 0.09)).all()
                                    and (coords[:, 2] >= -0.004).all() and (coords[:, 2] <= 0.08).all()):
            log(event="d5_storage_unconfirmed", key=key)
            return


SCRIPTS = {"d1": script_d1, "d2": script_d2, "d3": script_d3, "d4": script_d4, "d5": script_d5,
           "pick_test": script_pick_test, "reach": script_reach}
_LATEST = {"world": None}


def yield_world():
    return _LATEST["world"]


def pick_script(instruction):
    s = (instruction or "").lower()
    forced = os.environ.get("SHIDA_TASK")
    if forced:
        return forced
    if "towel" in s and "fold" in s:
        return "d5"
    if "towel" in s:
        return "d4"
    if "cube" in s or "stack" in s:
        return "d3"
    if "trash" in s or "sort" in s or ("plate" in s and any(k in s for k in ("battery", "bottle", "card", "tissue", "waste"))):
        return "d2"          # A-board D2 cases say "put the playing-card box onto the blue plate", "hazardous waste"
    if "tape" in s or "roll" in s:
        return "d1"
    return None


# ----------------------------------------------------------------------------- controller
class Controller:
    def __init__(self):
        self.reset(None)

    def reset(self, instruction):
        if ATOMIC and getattr(self, "instruction", None) is not None:
            # next sub-instruction of the same episode: keep arm commands and what each arm holds
            self.instruction = instruction
            self.script = Script(make_atomic_script(self, instruction))
            log(event="sub_instruction", instruction=instruction)
            return
        self.instruction = instruction
        self.held = {"left": None, "right": None}
        self.last_targets = home_targets()
        self.box_count = 0
        self.towel_moves = 0
        self.grasp_yaw = {"left": None, "right": None}
        self.bottle_lying = False
        if ATOMIC:
            self.script = Script(make_atomic_script(self, instruction))
            self.cmd = {}
            self.n = 0
            self.lift = float(os.environ.get("SHIDA_LIFT", LIFT))
            log(event="episode", instruction=instruction, script="atomic", fail_rate=FAIL_RATE)
            return
        name = pick_script(instruction)
        self.script = Script(SCRIPTS[name]) if name in SCRIPTS else None
        self.cmd = {}           # arm -> (pos_lift, R_lift, grip) last commanded (chunk end)
        self.n = 0
        self.lift = float(os.environ.get("SHIDA_LIFT", LIFT))
        log(event="episode", instruction=instruction, script=name)

    def _target_lift(self, world, arm, tgt):
        if tgt == "home" or tgt is None:
            p, Rh = world.home[arm]
            return p, Rh, HOME_GRIP
        tcp_w, R_w, grip = tgt
        tcp_w = np.asarray(tcp_w, dtype=float)
        lo, hi = CLAMP_LO, CLAMP_HI
        c = np.clip(tcp_w, lo, hi)
        if np.any(np.abs(c - tcp_w) > 1e-6):
            log(event="clamped", arm=arm, target=[round(v, 3) for v in tcp_w], to=[round(v, 3) for v in c])
        tcp_w = c
        base_w = base_for_tcp(tcp_w, R_w)
        p, Rl = world.to_lift(base_w, R_w)
        return p, Rl, grip

    def chunk(self, world):
        self.n += 1
        step = self.script.current(world) if self.script else None
        try:
            with open(MOCK_STATUS, "w") as f:
                f.write(step.label if step else "none")
        except OSError:
            pass
        if step and step.label != "hold":
            self.last_targets = step.targets
        if step and step.lift is not None and abs(step.lift - self.lift) > 1e-4:
            self.lift = step.lift
            self.cmd = {}      # lift frame moves: restart interpolation from measured pose
        rows = {}
        all_reached = True
        for arm in ("left", "right"):
            tgt = step.targets.get(arm, "home") if step else "home"
            p_t, R_t, g_t = self._target_lift(world, arm, tgt)
            p_m, R_m = world.ee_lift(arm)
            if arm not in self.cmd:
                self.cmd[arm] = (p_m, R_m, world.grip(arm))
            if (tgt == "home" or tgt is None) and float(np.linalg.norm(p_m - world.home[arm][0])) > 0.08:
                g_t = self.cmd[arm][2]   # keep the release opening until near home: closing early drags objects just placed
            p0, R0, g0 = self.cmd[arm]
            # speed-limited move from last command toward target over this chunk
            span = H * DT
            dp = p_t - p0
            dist = float(np.linalg.norm(dp))
            rot = (R_t * R0.inv()).magnitude()
            vmax = step.vmax if (step and step.vmax) else VMAX
            frac = min(1.0, vmax * span / max(dist, 1e-9), WMAX * span / max(rot, 1e-9))
            key = R.from_quat(np.stack([R0.as_quat(), R_t.as_quat()]))
            slerp = Slerp([0.0, 1.0], key)
            out = np.zeros((H, 7), np.float32)
            home_p, home_R = world.home[arm]
            for i in range(H):
                s = frac * (i + 1) / H
                s_smooth = s if frac < 1.0 else 0.5 - 0.5 * math.cos(math.pi * (i + 1) / H)
                p = p0 + dp * s_smooth
                Rr = slerp([s_smooth])[0]
                out[i, 0:3] = p - home_p
                out[i, 3:6] = (Rr * home_R.inv()).as_euler("xyz")
                out[i, 6] = g_t
            end_p = p0 + dp * frac
            self.cmd[arm] = (end_p, slerp([frac])[0], g_t)
            err = float(np.linalg.norm(p_m - p_t))
            if frac < 1.0 or (step and err > step.tol):
                all_reached = False
            rows[arm] = (out, err)
            if step:
                step.last_err[arm] = err
        if step:
            step.chunks += 1
            if all_reached:
                step.reached_chunks += 1
            ready = step.reached_chunks > step.dwell
            if ready or step.chunks >= step.timeout:
                if not ready:
                    log(event="step_timeout", label=step.label, err={a: round(rows[a][1], 4) for a in rows})
                self.script.advance()
        if os.environ.get("SHIDA_DEBUG"):
            d = world.d
            dbg = {"grip": {a: round(world.grip(a), 3) for a in ("left", "right")},
                   "objs": {k: [round(x, 4) for x in v["pos"]] for k, v in d["objects"].items() if not k.startswith("table")},
                   "tips_left": [[round(x, 4) for x in d["bodies"].get(b, [0, 0, 0])] for b in ("left_arm_gripper_left_tip_link", "left_arm_gripper_right_tip_link")],
                   "tips_right": [[round(x, 4) for x in d["bodies"].get(b, [0, 0, 0])] for b in ("right_arm_gripper_left_tip_link", "right_arm_gripper_right_tip_link")],
                   "fingers": {k: round(v, 3) for k, v in d.get("joints", {}).items() if "gripper_" in k and k.endswith("_joint")}}
            log(event="debug", n=self.n, step=step.label if step else None, **dbg)
        if self.n % 5 == 0 or (step and step.chunks == 1):
            log(event="chunk", n=self.n, step=step.label if step else None,
                err={a: round(rows[a][1], 4) for a in rows})
        return {
            "follow1_pos": rows["left"][0], "follow2_pos": rows["right"][0],
            "velocity_decomposed_odom": np.zeros((H, 3), np.float32),
            "lift": np.full((H, 1), self.lift, np.float32),
            "head_pos": np.tile(HEAD.astype(np.float32), (H, 1)),
        }


CTRL = Controller()


def read_world():
    try:
        with open(STATE_FILE) as f:
            d = json.load(f)
        if time.time() - d.get("t", 0) > 30 or "_left_ee_ref" not in d:
            return None
        return World(d)
    except Exception:
        return None


def hold_response(state):
    z = np.zeros((H, 7), np.float32)
    z[:, 6] = 1.0
    return {"follow1_pos": z, "follow2_pos": z.copy(), "velocity_decomposed_odom": np.zeros((H, 3), np.float32),
            "lift": np.full((H, 1), LIFT, np.float32), "head_pos": np.tile(HEAD.astype(np.float32), (H, 1))}


def handler(ws):
    ws.send(msgpack.packb({"server": "shida_mock_wallx", "action_horizon": H}))
    for raw in ws:
        req = msgpack.unpackb(raw, object_hook=msgpack_numpy.decode)
        inst = req.get("instruction") or ""
        if inst == "conformance check":
            resp = hold_response(req.get("state"))
        else:
            if inst != CTRL.instruction:
                CTRL.reset(inst)
            world = read_world()
            _LATEST["world"] = world
            resp = hold_response(req.get("state")) if world is None else CTRL.chunk(world)
        ws.send(msgpack.packb(resp, default=msgpack_numpy.encode))


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8002
    with serve(handler, "127.0.0.1", port, max_size=None, compression=None) as s:
        s.serve_forever()

"""Per-request case runtime inside the sim (called by shida_state_hook before every policy request).

  * appends a trajectory frame to SHIDA_TRAJ_FILE,
  * applies the case's referee disturbance once its trigger condition holds (organiser: disturbances only
    while the grippers are away from the objects being handled),
  * scores the case live (shida_score) into SHIDA_SCORE_FILE,
  * sets DONE (read by shida_terms.case_done to end the episode) when the score is full and both arms are
  back home, when the agent declares it has finished, or when a configured budget runs out.
Never sends anything to the policy: the agent only sees camera images.
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np

import shida_cases
import shida_score

CASE_ID = os.environ.get("SHIDA_CASE", "")
CASE = shida_cases.CASES.get(CASE_ID)
TRAJ = os.environ.get("SHIDA_TRAJ_FILE", "/home/chase/LZX/shida/state/traj.jsonl")
SCORE = os.environ.get("SHIDA_SCORE_FILE", "/home/chase/LZX/shida/state/score.json")
AGENT_DONE = os.environ.get("SHIDA_AGENT_DONE_FILE", "/home/chase/LZX/shida/state/agent_done")
# robot-time cap (2026-11-24): end the episode after this many policy requests (1 request = 32 steps = 1.07 s of
# robot time), so a run's budget does not depend on how fast the GPU steps the sim (0 = no cap; wall timeout only)
MAX_FRAMES = int(os.environ.get("SHIDA_MAX_FRAMES", "0"))
# Historical comparisons start at the first observation. Competition practice
# can instead start at the first measured arm movement.
MAX_WALL_S = float(os.environ.get("SHIDA_MAX_WALL_S", "0"))
WALL_START_ON_MOTION = os.environ.get("SHIDA_WALL_CLOCK_START") == "motion"
# Gripper force cap, SHIDA_GRIP_EFFORT=<N m> (off by default). Tried on 2026-11-25 because objects "lifted" by WALLX
# fell out of a closed gripper; a scripted centred grasp (oracle d3c1) holds the cube at 200 (asset default), 20 and
# 5 N m alike, tip gap 2.78 cm = cube width, no penetration. So the sim gripper is fine: those objects were never
# between the fingers (edge pinches / flicks by an off-centre WALLX approach). Kept as an option only.
GRIP_EFFORT = float(os.environ.get("SHIDA_GRIP_EFFORT", "0") or 0)
STATE = {"frames": [], "done": False, "disturbed": False, "home_ok": 0, "towel0": None}
for _f in (TRAJ, SCORE, AGENT_DONE):
    try:
        os.remove(_f)
    except OSError:
        pass


def _r(v, n=4):
    return [round(float(x), n) for x in v]


def _frame(world: dict) -> dict:
    b = world.get("bodies", {})
    tips, fingers = {}, {}
    for arm in ("left", "right"):
        a, c = b.get(f"{arm}_arm_gripper_left_tip_link"), b.get(f"{arm}_arm_gripper_right_tip_link")
        if a and c:
            tips[arm] = _r((np.asarray(a) + np.asarray(c)) / 2)
            fingers[arm] = round(float(np.linalg.norm(np.asarray(a) - np.asarray(c))), 4)   # tip-to-tip gap (m)
    home = {}
    lift = world.get("lift_link")
    if lift:
        lift_pos = np.asarray(lift["pos"])
        axis, scalar = np.asarray(lift["quat_xyzw"][:3]), lift["quat_xyzw"][3]
    for arm in ("left", "right"):
        g, ref = world.get(f"{arm}_arm_gripper_base_link"), world.get(f"_{arm}_ee_ref")
        if g and ref and lift:
            # The reference is relative to lift_link, while the measured gripper pose is in world coordinates.
            local = np.asarray(ref["pos"])
            cross = 2 * np.cross(axis, local)
            home_world = lift_pos + local + scalar * cross + np.cross(axis, cross)
            home[arm] = round(float(np.linalg.norm(np.asarray(g["pos"]) - home_world)), 4)
    objs = {k: _r(v["pos"] + v["quat_xyzw"]) for k, v in world.get("objects", {}).items()
            if not k.startswith("table")}
    towel = world.get("deformables", {}).get("towel", {}).get("nodes")
    towel2 = world.get("deformables", {}).get("towel2", {}).get("nodes")      # the pink towel (two-towel D5 cases)
    root = world.get("robot_root") or {}
    return {"i": len(STATE["frames"]), "step": world.get("step"), "objs": objs, "tips": tips, "gap": fingers, "home": home,
            "root": _r((root.get("pos") or [0, 0, 0]) + (root.get("quat_xyzw") or [0, 0, 0, 1])),
            "towel": [_r(n, 3) for n in towel] if towel else None,
            **({"towel2": [_r(n, 3) for n in towel2]} if towel2 else {}), "events": []}


# ------------------------------------------------------------------------------------------------ referee
def _tips_far(fr, points, dist):
    """Both grippers' fingertips at least `dist` (3-D) from every point: 'the gripper has left'."""
    for arm, t in fr["tips"].items():
        for p in points:
            if float(np.linalg.norm(np.asarray(t[:3]) - np.asarray(p[:3]))) < dist:
                return False
    return True


def _teleport(env, name, pos, quat):
    import torch
    o = env.unwrapped.scene[name]
    rp = o.data.root_pos_w
    rp = rp.torch if hasattr(rp, "torch") else rp
    dev = torch.device(str(getattr(rp, "device", "cuda:0")))   # warp arrays carry a warp Device, not a torch one
    pose = torch.tensor([list(pos) + list(quat)], dtype=torch.float32, device=dev)
    ids = torch.tensor([0], dtype=torch.int32, device=dev)
    o.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
    o.write_root_velocity_to_sim_index(root_velocity=torch.zeros((1, 6), dtype=torch.float32, device=dev), env_ids=ids)


def _open_fold(nodes, single_fold=False):
    dims = shida_score.towel_grid(nodes)
    if dims is None:
        return None
    fold_x, fold_y = (shida_score.d5_fold_axes(nodes) if single_fold or dims == shida_cases.D5_GRID
                      else shida_score.towel_fold_axes(nodes))
    if fold_x == fold_y:
        return None
    nx, ny = dims
    grid = nodes.reshape(ny, nx, 3).copy()
    if fold_x:
        grid = grid.transpose(1, 0, 2)
    split = len(grid) // 2
    lower, upper = grid[:split], grid[-split:]
    layer = lower if lower[..., 2].mean() > upper[..., 2].mean() else upper
    crease = grid[(len(grid) - 1) // 2:split + 1].mean(axis=0)
    axis = crease[-1] - crease[0]
    length = np.linalg.norm(axis)
    if length < 0.10:
        return None
    axis /= length
    origin = crease.mean(axis=0)
    offsets = layer - origin
    cross = np.cross(axis, offsets)
    angle = math.copysign(math.radians(110), cross[..., 2].mean())
    layer[:] = (origin + offsets * math.cos(angle) + cross * math.sin(angle)
                + (offsets @ axis)[..., None] * axis * (1 - math.cos(angle)))
    layer[..., 2] = np.maximum(layer[..., 2], shida_cases.TZ + 0.002)
    if fold_x:
        grid = grid.transpose(1, 0, 2)
    return grid.reshape(-1, 3)


def _write_towel(env, nodes, key="towel"):
    import torch

    towel = env.unwrapped.scene[key]
    positions = towel.data.nodal_pos_w
    positions = positions.torch if hasattr(positions, "torch") else positions
    pos = torch.as_tensor(nodes[None], dtype=positions.dtype, device=positions.device).contiguous()
    ids = torch.tensor([0], dtype=torch.int32, device=pos.device)
    towel.write_nodal_pos_to_sim_index(pos, env_ids=ids)
    towel.write_nodal_velocity_to_sim_index(torch.zeros_like(pos), env_ids=ids)


def _referee(env, F):
    dis = CASE.get("disturb")
    if not dis or STATE["disturbed"] or len(F) <= shida_score.SETTLE + 2:
        return None
    fr = F[-1]
    kind = dis["kind"]
    if kind == "swap_remaining":                 # D1-5: after two rolls are boxed, swap the other two on the table
        boxed = [n for n in dis["items"] if shida_score.in_box(fr, n)]
        rest = [n for n in dis["items"] if n not in boxed]
        if len(boxed) >= dis["after_in_box"] and len(rest) == 2 and all(fr["objs"][n][2] < shida_cases.TZ + 0.03 for n in rest) \
                and _tips_far(fr, [fr["objs"][n] for n in rest], 0.12):
            a, b = rest
            pa, pb = fr["objs"][a], fr["objs"][b]
            _teleport(env, a, pb[:2] + [pa[2]], pa[3:])
            _teleport(env, b, pa[:2] + [pb[2]], pb[3:])
            return {"kind": kind, "swapped": rest}
    elif kind == "swap_plates":                  # D2-5: after two items are placed, swap blue and yellow plates with contents
        placed = [n for n in ("battery", "bottle", "card_box", "tissue") if shida_score.correct_d2(fr, n)]
        pa_n, pb_n = dis["plates"]
        pa, pb = fr["objs"][pa_n], fr["objs"][pb_n]
        if len(placed) >= dis["after_placed"] and _tips_far(fr, [pa, pb], 0.15):
            moves = []
            for src, dst in ((pa, pb), (pb, pa)):
                delta = np.asarray(dst[:2]) - np.asarray(src[:2])
                for n, v in fr["objs"].items():
                    if n in (pa_n, pb_n) or n == "table":
                        continue
                    if np.linalg.norm(np.asarray(v[:2]) - np.asarray(src[:2])) < 0.09 and v[2] > src[2] + 0.002:
                        moves.append((n, _r(np.asarray(v[:2]) + delta) + [v[2] + 0.003], v[3:]))
            for n, pos, _ in moves:
                if n == "bottle" and shida_score.upright(fr, n):
                    # Its base can clear the gripper while the neck at the swap destination intersects it.
                    top = pos[:2] + [pos[2] + 0.145]
                    mid = pos[:2] + [pos[2] + 0.075]
                    if not _tips_far(fr, [top, mid], 0.10):
                        return None
            _teleport(env, pa_n, pb[:3], pa[3:])
            _teleport(env, pb_n, pa[:3], pb[3:])
            for n, pos, q in moves:
                _teleport(env, n, pos, q)
            return {"kind": kind, "moved": [m[0] for m in moves]}
    elif kind == "unstack_pair_top":
        seq = CASE["cube_order"]
        base, top = seq[:2]
        if (all(shida_score.pair_stable(F, seq, i) for i in (0, 1))
                and _tips_far(fr, [fr["objs"][base], fr["objs"][top]], 0.10)):
            init = F[shida_score.SETTLE]["objs"][top]
            if _tips_far(fr, [init], 0.10):
                _teleport(env, top, init[:3], init[3:])
                return {"kind": kind, "cube": top}
    elif kind == "unstack_top":                  # D3-5: after n layers (A board: 3), the referee puts the top cube back on the table
        seq, n = dis["order"], dis.get("after_layers", 3)
        if all(shida_score.layer_ok(fr, c, k, seq[k - 1] if k else None) for k, c in enumerate(seq[:n])) \
                and _tips_far(fr, [fr["objs"][seq[n - 1]]], 0.10):
            init = F[shida_score.SETTLE]["objs"][seq[n - 1]]
            _teleport(env, seq[n - 1], init[:3], init[3:])
            return {"kind": kind, "cube": seq[n - 1]}
    elif kind == "open_towel_fold":
        key = dis.get("key", "towel")
        def folded(f):
            if CASE.get("towel_order"):
                return shida_score.d5_folded(f, key)
            return shida_score.towel_folds(f, key=key) == 1
        if set(fr["tips"]) != {"left", "right"} or not all(folded(f) for f in F[-2:]):
            return None
        nodes = np.asarray(fr[key], dtype=float)
        if not _tips_far(fr, nodes, 0.10):
            return None
        opened = _open_fold(nodes, single_fold=bool(CASE.get("towel_order")))
        if opened is not None and _tips_far(fr, opened, 0.10):
            _write_towel(env, opened, key)
            return {"kind": kind, "towel": key}
    elif kind == "recover_towel":                # D4-5: after the towel is off and the grippers left, cover half the items again
        items = [n for n in CASE["objects"] if n not in ("box", "towel", "card", "hand_towel")]
        nodes = np.asarray(fr["towel"] or [], dtype=float).reshape(-1, 3)
        arms_home = fr["home"] and all(v < 0.06 for v in fr["home"].values())
        if len(nodes) and shida_score.towel_on_table(fr) and not shida_score.towel_cover(fr, items) \
                and (arms_home or _tips_far(fr, nodes[::7].tolist(), 0.12)) \
                and not any(shida_score.in_box(fr, n) for n in items):
            flat = np.array(STATE["towel0"], dtype=float)
            flat[:, 0] += dis["shift_x"]
            flat[:, 1] += dis.get("shift_y", 0.0)
            flat[:, 2] = shida_cases.TZ + (0.07 if getattr(shida_cases, "D4_CARD_BOX_UPRIGHT", False) else 0.06)   # above a standing box
            if not _tips_far(fr, flat[::7], 0.07):
                return None
            import torch

            towel = env.unwrapped.scene["towel"]
            dev = "cuda:0"
            ids = torch.tensor([0], dtype=torch.int32, device=dev)
            towel.write_nodal_pos_to_sim_index(torch.tensor(flat[None], dtype=torch.float32, device=dev), env_ids=ids)
            towel.write_nodal_velocity_to_sim_index(torch.zeros((1,) + flat.shape, dtype=torch.float32, device=dev), env_ids=ids)
            return {"kind": kind, "shift_x": dis["shift_x"], "shift_y": dis.get("shift_y", 0.0)}
    return None


# ------------------------------------------------------------------------------------------------ entry point
def _limit_grip(env) -> None:
    robot = env.unwrapped.scene["robot"]
    ids, names = robot.find_joints(["left_arm_gripper.*", "right_arm_gripper.*"])
    robot.write_joint_effort_limit_to_sim_index(limits=float(GRIP_EFFORT), joint_ids=ids)
    print(f"[shida_case] gripper effort limit {GRIP_EFFORT} N m on {names}", flush=True)


def _observe_arm_start(world, now):
    if "arm_started_monotonic" in STATE:
        return
    baseline = STATE.setdefault("arm_start_joints", {})
    joints = world.get("joints", {})
    for arm in ("left", "right"):
        for index in range(1, 7):
            name = f"{arm}_arm_joint{index}"
            value = joints.get(name)
            if value is not None and np.isfinite(value) and abs(value - baseline.setdefault(name, value)) >= 0.02:
                STATE["arm_started_monotonic"] = now
                return


def on_request(env, world: dict) -> None:
    if CASE is None:
        return
    if STATE["done"]:
        return
    if GRIP_EFFORT > 0 and not STATE.get("grip_set"):
        STATE["grip_set"] = True
        try:
            _limit_grip(env)
        except Exception as exc:
            print(f"[shida_case] gripper effort limit failed: {exc!r}", flush=True)
    now = time.monotonic()
    episode_start = STATE.setdefault("started_monotonic", now)
    if WALL_START_ON_MOTION:
        _observe_arm_start(world, now)
        elapsed = now - STATE.get("arm_started_monotonic", now)
    else:
        elapsed = now - episode_start
    wall_capped = MAX_WALL_S > 0 and elapsed >= MAX_WALL_S
    F = STATE["frames"]
    if not wall_capped:
        fr = _frame(world)
        fr["wall_elapsed_s"] = round(elapsed, 3)
        if WALL_START_ON_MOTION:
            fr["episode_elapsed_s"] = round(now - episode_start, 3)
        F.append(fr)
        if STATE["towel0"] is None and fr["towel"]:
            nodes = np.asarray(fr["towel"], dtype=float)
            # The flat reference grid is used for the D4-5 re-cover.
            STATE["towel0"] = nodes.tolist()
        try:
            ev = _referee(env, F)
        except Exception as exc:
            ev = None
            print(f"[shida_case] referee failed: {exc!r}", flush=True)
        if ev:
            STATE["disturbed"] = True
            ev["frame"] = fr["i"]
            fr["events"].append(ev)
            print(f"[shida_case] DISTURB {ev}", flush=True)
        home_ok = fr["home"] and all(v < 0.05 for v in fr["home"].values())
        STATE["home_ok"] = STATE["home_ok"] + 1 if home_ok else 0
        with open(TRAJ, "a") as f:
            f.write(json.dumps(fr) + "\n")
    # A slow inference or action chunk can straddle the cutoff. Score the
    # last complete observation within the budget.
    fr = F[-1]
    s = shida_score.score(CASE, F)
    if CASE.get("ruleset"):
        s["ruleset"] = CASE["ruleset"]
    agent_done = not wall_capped and os.path.exists(AGENT_DONE)
    capped = bool(MAX_FRAMES) and fr["i"] + 1 >= MAX_FRAMES
    if (s["total"] >= s["max"] - 1e-6 and STATE["home_ok"] >= 2) or agent_done or capped or wall_capped:
        STATE["done"] = True
    tmp = SCORE + ".tmp"
    motion_start = STATE.get("arm_started_monotonic")
    clock = {"wall_clock_start": "motion", "motion_start_episode_s":
             round(motion_start - episode_start, 3) if motion_start is not None else None} if WALL_START_ON_MOTION else {}
    with open(tmp, "w") as f:
        json.dump({"case": CASE_ID, "frame": fr["i"], "step": fr["step"], "t": time.time(), "done": STATE["done"],
                   "agent_done": agent_done, "capped": capped, "wall_capped": wall_capped,
                   "wall_elapsed_s": fr["wall_elapsed_s"], "wall_stop_s": round(elapsed, 3),
                   "disturbed": STATE["disturbed"], **clock, **s}, f)
    os.replace(tmp, SCORE)


def waiting_for_towels() -> bool:
    return bool(CASE and CASE_ID.startswith("d5c") and any(
        o.get("shape") == "drop" and name not in ASSIST["shaped"] for name, o in CASE["objects"].items()))


def done() -> bool:
    return bool(STATE["done"])


# ------------------------------------------------------------------------------------------------ base hold
# SIM-ONLY fidelity fix (declared, 2026-11-25): the Quanta X1 base is a free body in X2Real, and the arms pressing on
# the table shoved it around: d4c6 (round 8) ended 40 cm away and turned 69 deg, d5t1 turned 11 deg and lost sight
# of the pink towel. WALLX never drives the base (the bridge sends zero base velocity, return_body off, as the
# organiser advises), and the real robot is heavy with locked wheels, so the base is held at its first pose.
# SHIDA_HOLD_BASE: "lock" (default) = lock the wheels (very high wheel-joint damping), as the real robot's wheels are
# locked; "pose" = the first fix, writing the base pose back every step -- the oracle check showed it disturbs the arm
# (d1c1 scripted: 10/10 without it, 4/10 with it: the carrying hand could not rise over the box wall); "0" = off.
# "anchor" (default since the d1c1 oracle drifted 10.7 cm with locked wheels alone): locked wheels plus a stiff
# spring-damper force on the base towards its first pose -- a physical anchor, no teleport.
HOLD_BASE = os.environ.get("SHIDA_HOLD_BASE", "anchor")
BASE = {"pose": None, "warned": False, "locked": False, "n": 0}


def _anchor(robot, p) -> None:
    """Spring-damper wrench on the root body towards its first pose (xy and yaw). Gains scale with the robot's total
    mass so the 30 Hz update stays stable: omega 20 rad/s, damping ratio 0.7."""
    import torch
    if "m" not in BASE:
        try:
            m = robot.root_view.get_masses()
            m = (m.torch if hasattr(m, "torch") else torch.as_tensor(np.asarray(m)))
            BASE["m"] = float(m.reshape(-1).sum()) if m.numel() else 60.0
        except Exception as exc:
            print(f"[shida_case] hold_base: mass unknown ({exc!r}), using 60 kg", flush=True)
            BASE["m"] = 60.0
        print(f"[shida_case] hold_base: anchor on, robot mass {BASE['m']:.1f} kg", flush=True)
    # the wrench is set once per 30 Hz env step and held over 4 physics substeps: explicit, so keep w*dt and
    # c*dt/I well inside the stable range. 20 rad/s with roll/pitch blew up (NaN, d1c3 oracle).
    m, w, z = BASE["m"], 15.0, 0.7
    k, c = m * w * w, 2 * z * w * m
    I = m * 0.09                                       # ~ m * (0.3 m)^2 about z
    kr, cr = I * w * w, 2 * z * w * I
    Ip = m * 0.5                                       # roll / pitch: tall robot, COM ~0.7 m up
    wp_ = 8.0                                          # roll / pitch: softer, the true inertia is unknown
    kp, cp = Ip * wp_ * wp_, 2 * z * wp_ * Ip
    v = robot.data.root_lin_vel_w
    v = (v.torch if hasattr(v, "torch") else v)[0]
    om = robot.data.root_ang_vel_w
    om = (om.torch if hasattr(om, "torch") else om)[0]
    # orientation error as a rotation vector, world frame: q_err = q * q0^-1 (quaternions x, y, z, w)
    x1, y1, z1, w1 = [float(v_) for v_ in p[0, 3:7]]
    x0, y0, z0, w0 = [float(v_) for v_ in BASE["pose"][0, 3:7]]
    x0, y0, z0 = -x0, -y0, -z0                         # q0^-1
    ew = w1 * w0 - x1 * x0 - y1 * y0 - z1 * z0
    ex = w1 * x0 + x1 * w0 + y1 * z0 - z1 * y0
    ey = w1 * y0 - x1 * z0 + y1 * w0 + z1 * x0
    ez = w1 * z0 + x1 * y0 - y1 * x0 + z1 * w0
    if ew < 0:
        ew, ex, ey, ez = -ew, -ex, -ey, -ez
    ang = 2 * math.atan2(math.sqrt(ex * ex + ey * ey + ez * ez), ew)
    sn = math.sqrt(ex * ex + ey * ey + ez * ez) or 1.0
    e = [ang * ex / sn, ang * ey / sn, ang * ez / sn]
    f = torch.zeros((1, 1, 3), device=p.device)
    t = torch.zeros((1, 1, 3), device=p.device)
    f[0, 0, :2] = -k * (p[0, :2] - BASE["pose"][0, :2]) - c * v[:2]
    # d1c3 oracle: with the wheels locked the top-heavy robot tipped over the wheels (roll -98 deg) when the arm
    # pushed on the box -- the real robot's heavy base keeps it upright: roll and pitch are held too
    t[0, 0, 0] = -kp * e[0] - cp * float(om[0])
    t[0, 0, 1] = -kp * e[1] - cp * float(om[1])
    t[0, 0, 2] = -kr * e[2] - cr * float(om[2])
    if not (torch.isfinite(f).all() and torch.isfinite(t).all()):
        return                                         # never feed PhysX a non-finite wrench
    f.clamp_(-3000.0, 3000.0)
    t.clamp_(-3000.0, 3000.0)
    robot.permanent_wrench_composer.set_forces_and_torques_index(
        forces=f, torques=t, body_ids=[0], env_ids=torch.tensor([0], dtype=torch.int32, device=p.device), is_global=True)


def hold_base(env) -> None:
    if HOLD_BASE in ("0", "", "off"):
        return
    import torch
    robot = getattr(env, "unwrapped", env).scene["robot"]
    p = robot.data.root_link_pose_w
    p = (p.torch if hasattr(p, "torch") else p)[0:1].clone()
    if BASE["pose"] is None:
        BASE["pose"] = p
        print(f"[shida_case] hold_base ({HOLD_BASE}) at {[round(float(v), 3) for v in p[0, :3]]}", flush=True)
    if HOLD_BASE in ("lock", "anchor"):
        if HOLD_BASE == "anchor":
            _anchor(robot, p)
        if not BASE["locked"]:
            ids = [i for i, n in enumerate(robot.joint_names) if "wheel" in n]
            if ids:
                robot.write_joint_damping_to_sim_index(damping=torch.full((1, len(ids)), 1.0e9, device=p.device),
                                                       joint_ids=ids, env_ids=torch.tensor([0], dtype=torch.int32, device=p.device))
            BASE["locked"] = True
            print(f"[shida_case] hold_base: wheels locked {[robot.joint_names[i] for i in ids]}", flush=True)
        BASE["n"] += 1
        if BASE["n"] % 300 == 0:
            drift = float(torch.linalg.norm(p[0, :2] - BASE["pose"][0, :2]))
            if drift > 0.01:
                print(f"[shida_case] hold_base: base drifted {drift * 100:.1f} cm with locked wheels", flush=True)
        return
    drift = float(torch.linalg.norm(p[0, :2] - BASE["pose"][0, :2]))
    if drift > 0.01 and not BASE["warned"]:
        print(f"[shida_case] hold_base: base pushed {drift * 100:.1f} cm, put back (logged once)", flush=True)
        BASE["warned"] = True
    ids = torch.tensor([0], dtype=torch.int32, device=p.device)
    robot.write_root_pose_to_sim_index(root_pose=BASE["pose"], env_ids=ids)
    robot.write_root_velocity_to_sim_index(root_velocity=torch.zeros((1, 6), dtype=p.dtype, device=p.device), env_ids=ids)


# ------------------------------------------------------------------------------------------------ towel grasp assist
# SIM-ONLY workaround (declared): PhysX surface cloth cannot be held by friction between two rigid fingertips
# (it slides out as a small tent; surface deformables have no kinematic node targets). While a gripper that has
# just closed on the towel stays closed, the towel nodes that were between its fingertips follow the fingertip
# midpoint. The policy side is unchanged: the gripper must still be placed on the towel edge and closed there.
ASSIST = {"idx": None, "left": None, "right": None, "closed_at": {"left": -1, "right": -1}, "steps": 0, "shaped": set()}
ASSIST_R = float(os.environ.get("SHIDA_TOWEL_ASSIST_R", "0.04"))
ASSIST_ON = os.environ.get("SHIDA_TOWEL_ASSIST", "1") == "1"


def _zfold3(s_, a, b):
    """Z-fold of a coordinate s_ in [0, L] into three layers with hinges at a and b: (position, layer)."""
    import torch
    pos = torch.where(s_ <= a + 1e-4, s_, torch.where(s_ <= b + 1e-4, 2 * a - s_, s_ - 2 * (b - a)))
    layer = torch.where(s_ <= a + 1e-4, 0.0, torch.where(s_ <= b + 1e-4, 1.0, 2.0))
    return pos, layer


DROP_LIFT, DROP_UP, DROP_HOLD, DROP_SETTLE = 0.27, 40, 25, 45   # m, steps lifting / holding / settling (30 = 1 s)


def _towel_drop(k: str, towel) -> None:
    """A really crumpled start (the team, 2026-11-25: "is the towel's crumpled state simulated?"): the flat towel is
    pinched at its centre, lifted 27 cm (its corners just clear the table) while drifting a few cm, held, and let go;
    it falls into an irregular heap, as a towel dropped on a table. The FEM rest shape stays flat, so it can be spread
    again. Runs over the first ~2 s; the pinch is a kinematic hold of the ~9 centre nodes, nothing else is touched."""
    import torch
    st = ASSIST.setdefault("drop", {}).get(k)
    p = towel.data.nodal_pos_w
    pos = (p.torch if hasattr(p, "torch") else p)[0].clone()
    if st is None:
        c = pos.mean(dim=0)
        idx = torch.nonzero(torch.linalg.norm(pos[:, :2] - c[:2], dim=1) < 0.025).flatten()
        st = ASSIST["drop"][k] = {"t": 0, "idx": idx, "p0": pos[idx].clone(), "c0": c.clone()}
        print(f"[shida_case] towel_start_shape {k}: pinch {len(idx)} centre nodes and drop", flush=True)
    st["t"] += 1
    t = st["t"]
    ids = torch.tensor([0], dtype=torch.int32, device=pos.device)
    if t > DROP_UP + DROP_HOLD:                          # let go: the towel falls into a heap
        if t == DROP_UP + DROP_HOLD + 1:
            print(f"[shida_case] towel_start_shape {k}: released", flush=True)
        if t < DROP_UP + DROP_HOLD + DROP_SETTLE:
            return
        # the swing at release threw the heap 20-40 cm (first try): put the settled heap back where the case puts it
        c = pos.mean(dim=0)
        center = CASE["objects"][k].get("shape_center")
        target = pos.new_tensor(center) if center is not None else st["c0"][:2]
        pos[:, :2] += target - c[:2]
        pos[:, 2] = torch.clamp(pos[:, 2], min=shida_cases.TZ + 0.002)
        towel.write_nodal_pos_to_sim_index(pos[None].contiguous(), env_ids=ids)
        towel.write_nodal_velocity_to_sim_index(torch.zeros_like(pos)[None].contiguous(), env_ids=ids)
        ASSIST["shaped"].add(k)
        print(f"[shida_case] towel_start_shape {k}: heap {np.ptp(pos[:, 0].cpu().numpy()):.2f} x "
              f"{np.ptp(pos[:, 1].cpu().numpy()):.2f} m, recentered at {[round(float(v), 3) for v in target]}", flush=True)
        return
    f = min(1.0, t / DROP_UP)
    tgt = st["p0"].clone()
    tgt[:, 2] += DROP_LIFT * f
    tgt[:, 0] += 0.03 * f                              # a little drift and twist so the heap is not symmetric
    tgt[:, 1] += 0.02 * math.sin(3.0 * f)
    pos[st["idx"]] = tgt
    vel = towel.data.nodal_vel_w
    vel = (vel.torch if hasattr(vel, "torch") else vel)[0].clone()
    vel[st["idx"]] = 0.0
    towel.write_nodal_pos_to_sim_index(pos[None].contiguous(), env_ids=ids)
    towel.write_nodal_velocity_to_sim_index(vel[None].contiguous(), env_ids=ids)


def towel_start_shape(towels: dict) -> None:
    """Two-towel D5 cases: a towel whose case entry has "shape": "zfold" starts "crumpled", laid out at the first step
    as a Z-fold in three along BOTH sides (y: 0.14 / 0.14 / 0.12 m, x: 0.10 / 0.10 / 0.10 m; nine layers 5 mm apart):
    a 10 x 14 cm lump centred where it was spawned. (d5t1 first try, y only: a flat 14 x 30 cm strip that looked
    already folded.) Done on the flat towel, so its FEM rest shape stays flat (it can be spread again). The corners
    end 10-12 cm apart, never in pairs, so the start never counts as folded."""
    import torch
    for k, towel in towels.items():
        if (CASE["objects"][k] or {}).get("shape") == "drop" and k not in ASSIST["shaped"]:
            _towel_drop(k, towel)
            continue
        if (CASE["objects"][k] or {}).get("shape") != "zfold" or k in ASSIST["shaped"]:
            continue
        p = towel.data.nodal_pos_w
        pos = (p.torch if hasattr(p, "torch") else p)[0].clone()
        c = pos.mean(dim=0)
        sy = (pos[:, 1] - c[1]) + 0.20                       # 0 .. 0.40 along y (yaw 0 assumed)
        sx = (pos[:, 0] - c[0]) + 0.15                       # 0 .. 0.30 along x
        y2, ly = _zfold3(sy, 0.14, 0.28)
        x2, lx = _zfold3(sx, 0.10, 0.20)
        pos[:, 1] = c[1] + y2 - 0.07
        pos[:, 0] = c[0] + x2 - 0.05
        ly = torch.where(lx == 1.0, 2.0 - ly, ly)            # the middle x segment is turned over: its y layers flip
        pos[:, 2] = shida_cases.TZ + 0.003 + 0.005 * (3 * lx + ly)
        dev = pos.device
        ids = torch.tensor([0], dtype=torch.int32, device=dev)
        towel.write_nodal_pos_to_sim_index(pos[None].contiguous(), env_ids=ids)
        towel.write_nodal_velocity_to_sim_index(torch.zeros_like(pos)[None].contiguous(), env_ids=ids)
        ASSIST["shaped"].add(k)
        print(f"[shida_case] towel_start_shape {k}: Z-fold lump at {[round(float(v), 3) for v in c[:2]]}", flush=True)


def towel_assist(env) -> None:
    """ASSIST[arm] = (towel key, node indices, offsets) while that gripper holds cloth. Two-towel D5 cases have
    "towel" (white) and "towel2" (pink); a closing gripper takes the nodes of whichever towel is between its tips."""
    if CASE is None:
        return
    keys = [k for k in ("towel", "towel2") if k in CASE["objects"]]
    if not keys:
        return
    import torch
    u = getattr(env, "unwrapped", env)
    scene = u.scene
    try:
        towels = {k: scene[k] for k in keys}
    except Exception:
        return
    towel_start_shape(towels)
    if not ASSIST_ON:
        return
    robot = scene["robot"]
    if ASSIST["idx"] is None:
        names = list(robot.body_names)
        ASSIST["idx"] = {arm: (names.index(f"{arm}_arm_gripper_left_tip_link"), names.index(f"{arm}_arm_gripper_right_tip_link"))
                         for arm in ("left", "right")}
    ASSIST["steps"] += 1
    pos = {}
    for k, t in towels.items():
        p = t.data.nodal_pos_w
        pos[k] = (p.torch if hasattr(p, "torch") else p)[0].clone()
    held = {}
    for arm in ("left", "right"):
        il, ir = ASSIST["idx"][arm]
        a, b = robot.data.body_pos_w[0, il], robot.data.body_pos_w[0, ir]
        mid, gap = (a + b) / 2, float(torch.linalg.norm(a - b))
        if ASSIST["steps"] % 32 == 0 and float(mid[2]) < 0.80:
            print(f"[shida_case] towel_assist gap {arm} {gap:.4f} z {float(mid[2]):.3f}", flush=True)
        # 2026-11-25 (d5c1): a closed gripper that had gone 19 cm under the table top kept "holding" cloth nodes, which
        # were pulled through the table and the FEM towel exploded 2.5 m away. A hand under the table holds nothing.
        # 2026-11-25 (round 8 d5c1): only UNDER the table top, i.e. inside its footprint. A hand in front of the near
        # edge (x < 0.30) below the top's height is holding a hanging towel, as a real gripper would; releasing it
        # there dropped the towel on the floor at frame 16 and wasted the remaining 240 frames.
        on_table = 0.30 < float(mid[0]) < 1.15 and abs(float(mid[1])) < 0.70
        under = on_table and float(mid[2]) < shida_cases.TZ - 0.03
        if gap > 0.045 or under:                         # open (or under the table): release whatever was held
            if ASSIST[arm] is not None:
                why = f"fingertips {float(mid[2]):.3f} below the table top" if under else f"step {ASSIST['steps']}"
                print(f"[shida_case] towel_assist release {arm} {ASSIST[arm][0]}: {why}", flush=True)
            ASSIST[arm] = None
            ASSIST["closed_at"][arm] = -1
            continue
        if ASSIST["closed_at"][arm] == -1:
            ASSIST["closed_at"][arm] = ASSIST["steps"]
        if ASSIST[arm] is None and ASSIST["closed_at"][arm] >= 0 and ASSIST["steps"] - ASSIST["closed_at"][arm] < 60:   # only right after closing
            best = None
            for k in keys:
                d = torch.linalg.norm(pos[k] - mid, dim=1)
                idx = torch.nonzero(d < ASSIST_R).flatten()
                if len(idx) and (best is None or float(d.min()) < best[0]):
                    best = (float(d.min()), k, idx)
            if best:
                _, k, idx = best
                ASSIST[arm] = (k, idx, (pos[k][idx] - mid).clone())
                print(f"[shida_case] towel_assist grab {arm} {k} nodes {len(idx)} at {[round(float(x), 3) for x in mid]}", flush=True)
        if ASSIST[arm] is not None:
            k, idx, off = ASSIST[arm]
            # d5t1 rerun: the held corner, pinned to the fingertips (infinite force), pulled the towel THROUGH the
            # table top as the hand went down in front of it; a real towel slides over the edge or slips out of the
            # fingers. Cloth starting to pass under the top inside its footprint: let go and put it back on top.
            p_ = pos[k]
            inside = (p_[:, 0] > 0.31) & (p_[:, 0] < 1.15) & (p_[:, 1].abs() < 0.70)
            through = inside & (p_[:, 2] < shida_cases.TZ - 0.005) & (p_[:, 2] > shida_cases.TZ - 0.10)
            if bool(through.any()):
                p_[through, 2] = shida_cases.TZ + 0.003
                held.setdefault(k, []).append(torch.nonzero(through).flatten())   # written back, velocity zeroed
                print(f"[shida_case] towel_assist release {arm} {k}: {int(through.sum())} nodes passing through the table", flush=True)
                ASSIST[arm] = None
                ASSIST["closed_at"][arm] = -2               # no re-grab until this gripper has opened again
                continue
            new = mid + off
            over = (new[:, 0] > 0.30) & (new[:, 0] < 1.15) & (new[:, 1].abs() < 0.70)     # above the table top
            new[:, 2] = torch.where(over, torch.clamp(new[:, 2], min=shida_cases.TZ + 0.002), new[:, 2])
            pos[k][idx] = new
            held.setdefault(k, []).append(idx)
    for k, idxs in held.items():
        towel = towels[k]
        dev = pos[k].device
        ids = torch.tensor([0], dtype=torch.int32, device=dev)
        vel = towel.data.nodal_vel_w
        vel = (vel.torch if hasattr(vel, "torch") else vel)[0].clone()
        for idx in idxs:
            vel[idx] = 0.0
        towel.write_nodal_pos_to_sim_index(pos[k][None].contiguous(), env_ids=ids)
        towel.write_nodal_velocity_to_sim_index(vel[None].contiguous(), env_ids=ids)

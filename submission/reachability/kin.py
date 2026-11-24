"""Kinematic model of the competition dual-arm platform.

Default platform: Quanta X1 Pro (see PLATFORMS / configure() below). The
original desktop fx001 assumption is kept as platform="desktop".

Sources (all from the official SDK repo X-Square-Robot/sdk_robot):
  - Arm chain: urdf/quanta_x1/ex001_robot.urdf  (ex001 6-DOF arm, same arm as
    the X2Real "ArtiXon Arm-6A" / ex001_6r embodiment)
  - Mounting:  urdf/desktop/slave/01_fx001_slave_a_asm.SLDASM.urdf
               arms at (0, +/-0.29, 0.03); tabletop is the z=0 plane of
               slave_base_link (x -0.045..0.955, y -0.625..0.575)
  - Joint limits: examples/desktop/arm_control.py (desktop-specific)
  - Gripper TCP offsets: X2Real manaenv/assets/robots/ex001_6r.py
      H (parallel sliding fingers): (0.165, 0, 0)
      G (pivoting jaws):            (0.217, 0, -0.01)

Frame: x forward (away from the arm mounting bar, toward the human side),
y left, z up, origin at the back-edge center of the tabletop.
Gripper base frame: x = approach direction, y = finger closing axis,
z = x cross y.
"""
import numpy as np
from scipy.optimize import least_squares

# (xyz offset from parent, rotation axis) for joint1..joint6
CHAIN = [
    ((0.0, 0.0, 0.0625), (0, 0, 1)),
    ((0.025, 0.0, 0.053), (0, 1, 0)),
    ((-0.26, 0.0, 0.0), (0, 1, 0)),
    ((0.2315, 0.0, 0.075), (0, 1, 0)),
    ((0.0825, 0.0025, 0.085), (0, 0, 1)),
    ((0.0395, 0.0, -0.0945), (1, 0, 0)),
]
# Platform presets.
#  quanta : Quanta X1 Pro (competition platform per the rules doc photo).
#           Arms at y=+/-0.266 on the lift carriage (SDK ex001_robot.urdf);
#           shoulder (arm base) height above the floor = 0.36 + lift, lift 0..0.78 m;
#           official joint limits from x2robot.com/en/product/quantum1.
#           `shoulder_h` = arm-base height above the tabletop (set via the lift;
#           for a 0.75 m table: shoulder_h = lift - 0.39).
#  desktop: fx001 desktop platform (SDK urdf/desktop), desktop-SDK joint limits.
PLATFORMS = {
    "quanta": dict(half=0.266, lower=np.radians([-160, 0, -160, -90, -90, -110]),
                   upper=np.radians([160, 210, 0, 90, 90, 110])),
    "desktop": dict(half=0.29, lower=np.array([-2.792, 0.0, -3.14, -1.57, -1.4, -1.745]),
                    upper=np.array([2.792, 3.44, 0.0, 1.57, 1.4, 1.745])),
}
DEFAULT_SHOULDER_H = 0.20  # best from lift_sweep.py: 0.20-0.25 m above tabletop (lift ~0.59-0.64 m for a 0.75 m table)
LOWER = UPPER = MOUNT = None


def configure(platform="quanta", shoulder_h=None):
    """Set the module-wide platform (joint limits + arm mounting)."""
    global LOWER, UPPER, MOUNT
    p = PLATFORMS[platform]
    h = (0.03 if platform == "desktop" else DEFAULT_SHOULDER_H) if shoulder_h is None else shoulder_h
    LOWER, UPPER = p["lower"].copy(), p["upper"].copy()
    MOUNT = {"left": np.array([0.0, p["half"], h]), "right": np.array([0.0, -p["half"], h])}


configure("quanta")
TCP = {"H": np.array([0.165, 0.0, 0.0]), "G": np.array([0.217, 0.0, -0.01])}
FINGER_REACH = {"H": 0.015, "G": 0.02}  # fingertip beyond TCP along approach (estimate)


def _rot(axis, q):
    x, y, z = axis
    c, s = np.cos(q), np.sin(q)
    if x:
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if y:
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def fk(q, arm, gripper):
    """Return (list of joint-origin positions, gripper-base R, gripper-base p, tcp p)."""
    R = np.eye(3)
    p = MOUNT[arm].copy()
    pts = [p.copy()]
    for (off, ax), qi in zip(CHAIN, q):
        p = p + R @ np.array(off)
        R = R @ _rot(ax, qi)
        pts.append(p.copy())
    tcp = p + R @ TCP[gripper]
    return pts, R, p, tcp


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _residual(q, arm, gripper, target, cons):
    _, R, _, tcp = fk(q, arm, gripper)
    r = list((tcp - target) / 0.002)  # 2 mm ~ 1 unit
    w = 1.0 / np.radians(2.0)          # 2 deg ~ 1 unit
    for kind, vec in cons:
        col = {"approach": 0, "finger": 1, "zaxis": 2}[kind]
        g = R[:, col]
        if kind == "approach":
            r += list((g - vec) * w)
        else:  # sign-free axis alignment
            r += list(np.cross(g, vec) * w)
    return np.array(r)


def collision_free(q, arm, gripper, table_clear=0.0):
    pts, R, p6, tcp = fk(q, arm, gripper)
    # arm centerline from joint3 onward must stay above table + ~link radius
    for a, b in zip(pts[3:-1], pts[4:]):
        for t in np.linspace(0, 1, 6):
            if (a + t * (b - a))[2] < 0.035:
                return False
    # gripper body: sample along approach, +/- 3 cm across its z axis
    L = np.linalg.norm(TCP[gripper]) + FINGER_REACH[gripper]
    for s in np.linspace(0.0, L, 8):
        for dz in (-0.03, 0.0, 0.03):
            pt = p6 + R[:, 0] * s + R[:, 2] * dz
            if pt[2] < table_clear - 0.002:
                return False
    return True


def _residual_soft(q, arm, gripper, target, desired, cons):
    _, R, _, tcp = fk(q, arm, gripper)
    r = list((tcp - target) / 0.002)
    w = 1.0 / np.radians(2.0)
    for kind, vec in cons:
        g = R[:, {"approach": 0, "finger": 1, "zaxis": 2}[kind]]
        r += list((g - vec) * w) if kind == "approach" else list(np.cross(g, vec) * w)
    r += list((R[:, 0] - desired) / np.radians(30.0))  # soft: prefer desired approach
    return np.array(r)


def min_tilt(arm, gripper, target, desired, cons=(), seeds=None, n_random=16, rng=None):
    """Smallest achievable angle between the approach axis and `desired`, with the
    TCP exactly at target, hard constraints `cons` met, and no table collision.
    Returns (feasible, tilt_deg, q, limit_margin_deg)."""
    rng = rng or np.random.default_rng(0)
    target = np.asarray(target, float)
    desired = _unit(desired)
    cons = [(k, _unit(v)) for k, v in cons]
    starts = list(seeds or []) + [rng.uniform(LOWER, UPPER) for _ in range(n_random)]
    best = (False, 999.0, None, 0.0)
    for q0 in starts:
        q0 = np.clip(q0, LOWER + 1e-6, UPPER - 1e-6)
        q = least_squares(_residual_soft, q0, args=(arm, gripper, target, desired, cons),
                          bounds=(LOWER, UPPER), max_nfev=300).x
        _, R, _, tcp = fk(q, arm, gripper)
        if np.linalg.norm(tcp - target) > 0.003:
            continue
        bad = False
        for kind, vec in cons:
            g = R[:, {"approach": 0, "finger": 1, "zaxis": 2}[kind]]
            d = np.dot(g, vec) if kind == "approach" else abs(np.dot(g, vec))
            bad |= np.degrees(np.arccos(np.clip(d, -1, 1))) > 3.0
        if bad or not collision_free(q, arm, gripper):
            continue
        tilt = float(np.degrees(np.arccos(np.clip(np.dot(R[:, 0], desired), -1, 1))))
        margin = float(np.degrees(np.min(np.minimum(q - LOWER, UPPER - q))))
        if tilt < best[1] - 0.5 or (abs(tilt - best[1]) <= 0.5 and margin > best[3]):
            best = (True, tilt, q, margin)
        if best[1] < 2.0 and best[3] > 10:
            break
    return best


def solve(arm, gripper, target, cons, seeds=None, n_random=12, rng=None):
    """Return (ok, q, info) for TCP at target with orientation constraints.

    cons: list of (kind, unit_vector); kind in approach|finger|zaxis.
    """
    rng = rng or np.random.default_rng(0)
    target = np.asarray(target, float)
    cons = [(k, _unit(v)) for k, v in cons]
    starts = list(seeds or [])
    starts += [rng.uniform(LOWER, UPPER) for _ in range(n_random)]
    best = None
    for q0 in starts:
        q0 = np.clip(q0, LOWER + 1e-6, UPPER - 1e-6)
        sol = least_squares(_residual, q0, args=(arm, gripper, target, cons),
                            bounds=(LOWER, UPPER), xtol=1e-9, ftol=1e-9, max_nfev=200)
        q = sol.x
        _, R, _, tcp = fk(q, arm, gripper)
        perr = np.linalg.norm(tcp - target)
        aerr = 0.0
        for kind, vec in cons:
            g = R[:, {"approach": 0, "finger": 1, "zaxis": 2}[kind]]
            d = np.dot(g, vec) if kind == "approach" else abs(np.dot(g, vec))
            aerr = max(aerr, np.degrees(np.arccos(np.clip(d, -1, 1))))
        ok = perr < 0.003 and aerr < 3.0 and collision_free(q, arm, gripper)
        margin = np.degrees(np.min(np.minimum(q - LOWER, UPPER - q)))
        cand = (ok, margin, -perr, q, perr, aerr)
        if best is None or cand[:3] > best[:3]:
            best = cand
        if ok and margin > 10:
            break
    ok, margin, _, q, perr, aerr = best
    return ok, q, {"pos_err_mm": perr * 1000, "ang_err_deg": aerr, "limit_margin_deg": margin}

"""Score an A-board case from its trajectory, following the organiser's per-case scoring table.

A trajectory is a list of frames, one per policy request (~1.07 s of sim time):
  {"i": frame index, "step": sim step,
   "objs": {name: [x, y, z, qx, qy, qz, qw]},
   "tips": {"left": [x, y, z], "right": [x, y, z]},     # midpoint between each gripper's fingertips
   "home": {"left": d, "right": d},                      # gripper-base distance from its reset pose (m)
   "towel": [[x, y, z], ...] or None,
   "events": [...]}                                      # referee disturbances applied after this frame

Pure Python + numpy so it runs inside the sim (live score) and offline (score_case.py).
"""
from __future__ import annotations

import math
import os

import numpy as np

from shida_cases import BOX_L, BOX_W, BOX_H, TZ

# frame used as the initial state (objects have settled, arms still at home): 2 chunks of 32 rows; scaled when the
# sim executes only WALLX_EXEC rows per policy call
SETTLE = 2 * 32 // max(1, int(os.environ.get("WALLX_EXEC", "32")))


def _p(fr, n):
    return np.asarray(fr["objs"][n][:3], dtype=float)


def _yaw(q):
    x, y, z, w = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _up(q):
    """z component of the object's local z axis in world."""
    x, y, z, w = q
    return 1 - 2 * (x * x + y * y)


def in_box(fr, n):
    b = fr["objs"]["box"]
    d = _p(fr, n) - np.asarray(b[:3])
    yaw = _yaw(b[3:])
    lx = math.cos(yaw) * d[0] + math.sin(yaw) * d[1]
    ly = -math.sin(yaw) * d[0] + math.cos(yaw) * d[1]
    return abs(lx) <= BOX_L / 2 - 0.01 and abs(ly) <= BOX_W / 2 - 0.01 and d[2] < BOX_H + 0.005


# ---------------------------------------------------------------- D5 towel folding (2026-11-25)
# towel nodes: grid of TOWEL_NX (along x, 0.30 m) x TOWEL_NY (along y, 0.40 m), node index = j * NX + i
TOWEL_NX, TOWEL_NY = 16, 21
TOWEL_FLAT = (0.30, 0.40)
FOLD_TOL = 0.03        # organiser: each fold's edges may be off by at most 30 mm


def _towel_nodes(fr, key="towel"):
    """key: "towel" (the white / only towel) or "towel2" (the pink one in the two-towel D5 cases)."""
    return np.asarray(fr.get(key) or [], dtype=float).reshape(-1, 3)


def _towel_corners(n):
    nx, ny = TOWEL_NX, TOWEL_NY
    return n[[0, nx - 1, (ny - 1) * nx, ny * nx - 1], :]     # (i0,j0) (i15,j0) (i0,j20) (i15,j20)


def towel_folds(fr, tol=FOLD_TOL, key="towel"):
    """0, 1 or 2 folds in half, judged from where the four corners are and with the towel lying (not held up).
    One fold: the corners meet in two pairs (either direction). Two folds: all four corners meet."""
    n = _towel_nodes(fr, key)
    # d5t1 run 2: a towel crumpled on the FLOOR had its corners in pairs and scored "folded"; only a towel on the
    # table top or in the box counts (every node above 0.70 m)
    if len(n) != TOWEL_NX * TOWEL_NY or (n[:, 2] > TZ + 0.10).any() or (n[:, 2] < 0.70).any():
        return 0
    c = _towel_corners(n)[:, :2]
    d = lambda a, b: float(np.linalg.norm(c[a] - c[b]))      # noqa: E731
    if float(np.linalg.norm(c - c.mean(axis=0), axis=1).max()) <= tol:
        return 2
    if (d(0, 1) <= tol and d(2, 3) <= tol) or (d(0, 2) <= tol and d(1, 3) <= tol):
        return 1
    return 0


def towel_spread(fr, frac=0.9, key="towel"):
    """Flat: all corner-to-corner distances at least frac of the flat towel's, lying on the table."""
    n = _towel_nodes(fr, key)
    if len(n) != TOWEL_NX * TOWEL_NY or (n[:, 2] > TZ + 0.04).any() or (n[:, 2] < 0.70).any():
        return False
    c = _towel_corners(n)[:, :2]
    w, h = TOWEL_FLAT
    want = {(0, 1): w, (2, 3): w, (0, 2): h, (1, 3): h, (0, 3): math.hypot(w, h), (1, 2): math.hypot(w, h)}
    return all(np.linalg.norm(c[a] - c[b]) >= frac * L for (a, b), L in want.items())


def towel_in_box(fr, share=0.85, key="towel"):
    n = _towel_nodes(fr, key)
    if len(n) == 0 or "box" not in fr["objs"]:
        return False
    b = fr["objs"]["box"]
    d = n - np.asarray(b[:3])
    yaw = _yaw(b[3:])
    lx = math.cos(yaw) * d[:, 0] + math.sin(yaw) * d[:, 1]
    ly = -math.sin(yaw) * d[:, 0] + math.cos(yaw) * d[:, 1]
    inside = (np.abs(lx) <= BOX_L / 2) & (np.abs(ly) <= BOX_W / 2) & (d[:, 2] < BOX_H + 0.03)
    return float(inside.mean()) >= share


def on_plate(fr, n, plate, r=0.07):
    p, q = _p(fr, n), _p(fr, plate)
    return float(np.linalg.norm(p[:2] - q[:2])) <= r and q[2] - 0.005 <= p[2] <= q[2] + 0.10


def upright(fr, n, min_cos=math.cos(math.radians(20))):
    return _up(fr["objs"][n][3:]) >= min_cos


def lifted_at(F, n, start=0, h=0.03):
    """First frame index >= start where object n is >= h above its initial height, else None."""
    z0 = _p(F[min(SETTLE, len(F) - 1)], n)[2]
    for fr in F[start:]:
        if _p(fr, n)[2] - z0 >= h:
            return fr["i"]
    return None


def moved(F, n, tol=0.02):
    a, b = _p(F[min(SETTLE, len(F) - 1)], n), _p(F[-1], n)
    return float(np.linalg.norm(a - b)) > tol


def layer_ok(fr, cube, k, below=None, plate="plate_pink"):
    p = _p(fr, cube)
    pl = _p(fr, plate)
    z = pl[2] + 0.003 + 0.0125 + 0.025 * k
    if abs(p[2] - z) > 0.009:
        return False
    if below is None:
        return float(np.linalg.norm(p[:2] - pl[:2])) <= 0.06
    return float(np.linalg.norm(p[:2] - _p(fr, below)[:2])) <= 0.016


def entry_frame(F, n, test):
    """First frame from which `test(frame, n)` holds and still holds at the end (None if not at the end)."""
    if not test(F[-1], n):
        return None
    k = len(F) - 1
    while k > 0 and test(F[k - 1], n):
        k -= 1
    return k


def towel_cover(fr, items, radius=0.05, z_above=0.04):
    nodes = np.asarray(fr.get("towel") or [], dtype=float).reshape(-1, 3)
    if len(nodes) == 0:
        return list(items)
    out = []
    for it in items:
        p = _p(fr, it)
        over = (np.linalg.norm(nodes[:, :2] - p[:2], axis=1) < radius) & (nodes[:, 2] < p[2] + z_above)
        if over.any():
            out.append(it)
    return out


def towel_on_table(fr):
    nodes = np.asarray(fr.get("towel") or [], dtype=float).reshape(-1, 3)
    return len(nodes) > 0 and bool((nodes[:, 2] > 0.70).all() and (nodes[:, 2] < TZ + 0.10).all())


def disturb_frame(F):
    for fr in F:
        if fr.get("events"):
            return fr["i"]
    return None


def correct_d2(fr, n):
    plate = {"battery": "plate_red", "bottle": "plate_blue", "card_box": "plate_blue", "tissue": "plate_yellow"}[n]
    return on_plate(fr, n, plate) and (n != "bottle" or upright(fr, n))


# ---------------------------------------------------------------------------------------------- rubric
def score(case: dict, F: list) -> dict:
    """Returns {"total": x, "max": 10, "items": [(label, got, pts), ...]}."""
    if len(F) <= SETTLE:
        return {"total": 0.0, "max": float(sum(r[0] for r in case["rubric"])), "items": []}
    last = F[-1]
    d = disturb_frame(F)
    items = []
    for r in case["rubric"]:
        pts, kind, args = r[0], r[1], r[2:]
        got = 0.0
        if kind == "lifted":
            got = pts if lifted_at(F, args[0]) is not None else 0
        elif kind == "lifted_only":
            t = lifted_at(F, args[0])
            others = [lifted_at(F, o) for o in args[1]]
            got = pts if t is not None and all(o is None or o > t for o in others) else 0
        elif kind == "in_box":
            got = pts if in_box(last, args[0]) else 0
        elif kind == "in_box_each":
            got = pts * sum(in_box(last, n) for n in args[0]) / len(args[0])
        elif kind == "not_in_box":
            got = pts if not in_box(last, args[0]) else 0
        elif kind == "unmoved":
            got = pts if not any(moved(F, n) for n in args[0]) else 0
        elif kind == "order_into_box":
            seq = args[0]
            t = {n: entry_frame(F, n, in_box) for n in seq}
            ok = 0
            for i, n in enumerate(seq):
                if t[n] is None:
                    continue
                before = all(t[m] is not None and t[m] <= t[n] for m in seq[:i])
                after = all(t[m] is None or t[m] >= t[n] for m in seq[i + 1:])
                ok += before and after
            got = pts * ok / len(seq)
        elif kind == "unstacked":
            got = pts * sum(lifted_at(F, n) is not None for n in args[0]) / len(args[0])
        elif kind == "lifted_after_disturb":
            got = pts if d is not None and lifted_at(F, args[0], start=d + 1) is not None else 0
        elif kind == "on_plate":
            got = pts if on_plate(last, args[0], args[1]) else 0
        elif kind == "upright_on_plate":
            got = pts if on_plate(last, args[0], args[1]) and upright(last, args[0]) else 0
        elif kind == "not_on_plate":
            got = pts if not on_plate(last, args[0], args[1], r=0.10) else 0
        elif kind == "first_two_placed_before_disturb":
            if d is not None:
                k = sum(correct_d2(F[d], n) for n in ("battery", "bottle", "card_box", "tissue"))
                got = 2.5 * min(2, k)
        elif kind == "rest_placed_after_disturb":
            if d is not None:
                rest = [n for n in ("battery", "bottle", "card_box", "tissue") if not correct_d2(F[d], n)]
                got = 2.5 * min(2, sum(correct_d2(last, n) for n in rest))
        elif kind == "stack_layer":
            cube, k = args[0], args[1]
            below = args[2] if len(args) > 2 else None
            got = pts if layer_ok(last, cube, k, below) else 0
        elif kind == "stack_order":
            seq = args[0]
            got = pts if all(layer_ok(last, c, k, seq[k - 1] if k else None) for k, c in enumerate(seq)) else 0
        elif kind == "layers_before_disturb":
            seq = case["disturb"]["order"]
            if d is not None:
                got = pts if all(layer_ok(F[d], c, k, seq[k - 1] if k else None) for k, c in enumerate(seq[:args[0]])) else 0
        elif kind in ("towel_fold1", "towel_fold2", "towel_spread", "towel_folded_in_box"):
            key = args[0] if args and isinstance(args[0], str) else "towel"
            if kind == "towel_fold1":
                got = pts if towel_folds(last, key=key) >= 1 else 0
            elif kind == "towel_fold2":
                got = pts if towel_folds(last, key=key) >= 2 else 0
            elif kind == "towel_spread":
                got = pts if any(towel_spread(fr, key=key) for fr in F[SETTLE:]) else 0
            else:
                got = pts if towel_folds(last, key=key) >= 2 and towel_in_box(last, key=key) else 0
        elif kind == "towel_two_corners":
            got = pts if any(_two_corner_lift(fr) for fr in F) else 0
        elif kind == "towel_clear":
            got = pts if not towel_cover(last, args[0]) else 0
        elif kind == "towel_on_side":
            items_all = [n for n in case["objects"] if n not in ("box", "towel", "card", "hand_towel")]
            got = pts if towel_on_table(last) and not towel_cover(last, items_all) else 0
        elif kind == "towel_clear_side":
            got = pts if towel_on_table(last) and not towel_cover(last, args[0]) else 0
        elif kind == "towel_clear_before_disturb":
            got = pts if d is not None else 0          # the referee only re-covers after a full uncover
        items.append((kind if not args or not isinstance(args[0], str) else f"{kind}:{args[0]}", round(float(got), 3), pts))
    return {"total": round(sum(g for _, g, _ in items), 3), "max": float(sum(r[0] for r in case["rubric"])), "items": items}


def _two_corner_lift(fr):
    nodes = np.asarray(fr.get("towel") or [], dtype=float).reshape(-1, 3)
    if len(nodes) == 0 or not fr.get("tips"):
        return False
    for arm in ("left", "right"):
        t = np.asarray(fr["tips"][arm])
        dist = np.linalg.norm(nodes - t, axis=1)
        k = int(np.argmin(dist))
        if dist[k] > 0.05 or nodes[k, 2] < TZ + 0.04:
            return False
    return True

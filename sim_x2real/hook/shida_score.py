"""Score a case from its trajectory using the rubric in the case catalog.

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

from shida_cases import BOX_L, BOX_W, BOX_H, BOX_WALL, D5_GRID, D5_SIZE, PUBLIC_A_D5_RETEST, TZ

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
    return abs(lx) <= BOX_L / 2 - 0.01 and abs(ly) <= BOX_W / 2 - 0.01 and 0 <= d[2] < BOX_H + 0.005


def _rotation(quaternion):
    cross = np.cross(quaternion[:3], np.eye(3)).T
    return np.eye(3) + 2 * (quaternion[3] * cross + cross @ cross)


def tape_inside_box(fr, name):
    """Check the entire Ø90 mm roll against the box floor, walls and rim."""
    box, tape = (np.asarray(fr["objs"][key]) for key in ("box", name))
    box_frame = _rotation(box[3:]).T
    center = box_frame @ (tape[:3] - box[:3])
    orientation = box_frame @ _rotation(tape[3:])
    half_width = 0.0125 if name == "tape_purple" else 0.010
    extent = 0.045 * np.linalg.norm(orientation[:, :2], axis=1) + half_width * abs(orientation[:, 2])
    signs = np.array([abs(center[0]), abs(center[1]), center[2]])
    bounds = np.array([BOX_L / 2 - BOX_WALL, BOX_W / 2 - BOX_WALL, BOX_H])
    return bool(np.all(signs + extent <= bounds + 0.002) and center[2] - extent[2] >= -0.002)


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
    """Count aligned pairs of opposite edges, within the organiser's tolerance."""
    n = _towel_nodes(fr, key)
    # d5t1 run 2: a towel crumpled on the FLOOR had its corners in pairs and scored "folded"; only a towel on the
    # table top or in the box counts (every node above 0.70 m)
    if len(n) != TOWEL_NX * TOWEL_NY or (n[:, 2] > TZ + 0.10).any() or (n[:, 2] < 0.70).any():
        return 0
    return sum(towel_fold_axes(n, tol))


def towel_fold_axes(nodes, tol=FOLD_TOL):
    grid = nodes.reshape(TOWEL_NY, TOWEL_NX, 3)
    return tuple(bool(np.linalg.norm(a - b, axis=1).max() <= tol)
                 for a, b in ((grid[:, 0], grid[:, -1]), (grid[0], grid[-1])))


def towel_grid(nodes):
    """Return (nx, ny) in the authored mesh order, or None if no full surface was recorded."""
    return next((dims for dims in ((TOWEL_NX, TOWEL_NY), D5_GRID)
                 if len(nodes) == math.prod(dims)), None)


def _d5_size(dims):
    return D5_SIZE if dims == D5_GRID else TOWEL_FLAT


def _d5_overlap(grid):
    return [float(np.quantile(np.linalg.norm(cloth - cloth[::-1], axis=2), 0.8))
            for cloth in (grid.transpose(1, 0, 2), grid)]


def d5_fold_axes(nodes):
    """Detect half-to-half overlap with the other dimension still spanning the towel."""
    dims = towel_grid(nodes)
    if dims is None:
        return False, False
    nx, ny = dims
    size = _d5_size(dims)
    grid = nodes.reshape(ny, nx, 3)
    return tuple(overlap <= size[axis] * 0.19
                 and float(np.median(np.linalg.norm(cloth[:, 0, :2] - cloth[:, -1, :2], axis=1))) >= size[1 - axis] * 0.68
                 for axis, (overlap, cloth) in enumerate(zip(_d5_overlap(grid), (grid.transpose(1, 0, 2), grid))))


def _d5_on_table(fr, key, nodes):
    return (towel_grid(nodes) is not None
            and nodes[:, 2].min() >= TZ - 0.025
            and nodes[:, 2].max() <= TZ + 0.095
            and float(np.median(nodes[:, 2])) <= TZ + 0.055
            and not towel_in_box(fr, share=0.35, key=key))


def d5_folded(fr, key):
    nodes = _towel_nodes(fr, key)
    return _d5_on_table(fr, key, nodes) and sum(d5_fold_axes(nodes)) == 1


def d5_double_folded(fr, key):
    nodes = _towel_nodes(fr, key)
    if not _d5_on_table(fr, key, nodes):
        return False
    dims = towel_grid(nodes)
    nx, ny = dims
    return all(gap <= size * 0.12
               for gap, size in zip(_d5_overlap(nodes.reshape(ny, nx, 3)), _d5_size(dims)))


def d5_released_in_box(fr, key, wall_margin=0.0):
    if not towel_in_box(fr, share=1.0, key=key, wall_margin=wall_margin):
        return False
    nodes = _towel_nodes(fr, key)
    return all(fr.get("gap", {}).get(arm, math.inf) > 0.045
               or np.linalg.norm(nodes - np.asarray(tip), axis=1).min() > 0.035
               for arm, tip in fr.get("tips", {}).items())


def d5_progress(case, frames, disturbed):
    """Track fold, referee recovery and released containment as separate observations."""
    folds, recovered, entries, starts = {}, {}, {}, {}
    target = (case.get("disturb") or {}).get("key")
    wall_margin = BOX_WALL if case.get("ruleset") == PUBLIC_A_D5_RETEST else 0.0
    for key in case["towel_order"]:
        initial = _towel_nodes(frames[SETTLE], key)
        fold_frames = [i for i in range(SETTLE, len(frames)) if d5_folded(frames[i], key)]
        folds[key] = bool(fold_frames)
        entries[key] = entry_frame(frames, key, lambda fr, name: d5_released_in_box(fr, name, wall_margin))
        starts[key] = next((i for i in range(SETTLE + 1, len(frames))
                            if (nodes := _towel_nodes(frames[i], key)).shape == initial.shape
                            and len(nodes) and np.linalg.norm(nodes - initial, axis=1).max() > 0.04), None)
        if key == target:
            opened = next((i for i in range(disturbed + 1, len(frames))
                           if (nodes := _towel_nodes(frames[i], key)).shape == initial.shape
                           and len(nodes) and not any(d5_fold_axes(nodes))
                           and not towel_in_box(frames[i], share=0.35, key=key)), None) if disturbed is not None else None
            successful_folds = [i for i in fold_frames if opened is not None and opened < i]
            recovered[key] = bool(successful_folds)
        else:
            successful_folds = fold_frames
        if entries[key] is not None:
            stored = entries[key]
            folded = next((i for i in reversed(successful_folds) if i < stored), None)
            if folded is None or any(d5_double_folded(fr, key) for fr in frames[folded + 1:stored]):
                entries[key] = None
    order = case["towel_order"]
    ordered = all(entries[key] is not None for key in order) and all(
        starts[b] is not None and entries[a] < starts[b] for a, b in zip(order, order[1:]))
    return folds, recovered, entries, ordered


def towel_spread(fr, frac=0.9, key="towel"):
    """Flat: all corner-to-corner distances at least frac of the flat towel's, lying on the table."""
    n = _towel_nodes(fr, key)
    if len(n) != TOWEL_NX * TOWEL_NY or (n[:, 2] > TZ + 0.04).any() or (n[:, 2] < 0.70).any():
        return False
    c = _towel_corners(n)[:, :2]
    w, h = TOWEL_FLAT
    want = {(0, 1): w, (2, 3): w, (0, 2): h, (1, 3): h, (0, 3): math.hypot(w, h), (1, 2): math.hypot(w, h)}
    return all(np.linalg.norm(c[a] - c[b]) >= frac * L for (a, b), L in want.items())


def towel_in_box(fr, share=0.85, key="towel", wall_margin=0.0):
    n = _towel_nodes(fr, key)
    if len(n) == 0 or "box" not in fr["objs"]:
        return False
    b = fr["objs"]["box"]
    d = n - np.asarray(b[:3])
    yaw = _yaw(b[3:])
    lx = math.cos(yaw) * d[:, 0] + math.sin(yaw) * d[:, 1]
    ly = -math.sin(yaw) * d[:, 0] + math.cos(yaw) * d[:, 1]
    inside = ((np.abs(lx) <= BOX_L / 2 - wall_margin) & (np.abs(ly) <= BOX_W / 2 - wall_margin)
              & (d[:, 2] >= -0.004) & (d[:, 2] <= BOX_H + 0.005))
    return float(inside.mean()) >= share


def towel_boxed(fr, key):
    return towel_folds(fr, key=key) == 2 and towel_in_box(fr, share=1.0, key=key)


def _held_towel_points(fr, points, max_distance=0.035):
    held = []
    if len(points) == 0:
        return held
    for arm, tip in fr.get("tips", {}).items():
        if fr.get("gap", {}).get(arm, math.inf) > 0.045:
            continue
        distances = np.linalg.norm(points - np.asarray(tip), axis=1)
        i = int(distances.argmin())
        if distances[i] <= max_distance and points[i, 2] >= TZ + 0.025:
            held.append(i)
    return held


def _towel_fold_progress(frames, key, flip=False):
    start = _towel_nodes(frames[0], key)
    if len(start) != TOWEL_NX * TOWEL_NY:
        return False
    initial = _towel_corners(start)[:, :2]
    edges = ({0, 1}, {2, 3}, {0, 2}, {1, 3})
    for fr in frames:
        nodes = _towel_nodes(fr, key)
        if len(nodes) != len(start):
            continue
        corners = _towel_corners(nodes)
        edge = set(_held_towel_points(fr, corners, max_distance=0.045))
        if edge not in edges:
            continue
        if not flip:
            return True
        a, b = sorted(edge), sorted(set(range(4)) - edge)
        delta = initial[b].mean(axis=0) - initial[a].mean(axis=0)
        width = float(np.linalg.norm(delta))
        if width > 0.10 and np.all((corners[a, :2] - initial[a]) @ (delta / width) >= 0.065) \
                and np.linalg.norm(corners[b, :2] - initial[b], axis=1).max() <= 0.07:
            return True
    return False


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


def pair_slot_ok(fr, seq, index):
    cube = seq[index]
    if cube not in fr["objs"] or "plate_pink" not in fr["objs"] or not upright(fr, cube):
        return False
    p, plate = _p(fr, cube), _p(fr, "plate_pink")
    if index % 2:
        return pair_slot_ok(fr, seq, index - 1) and layer_ok(fr, cube, 1, seq[index - 1])
    if not layer_ok(fr, cube, 0):
        return False
    if len(seq) <= 2:
        return True
    # Positive y is to the robot's left.
    if len(seq) <= 4:
        return (p[1] - plate[1]) * (1 if index == 0 else -1) >= 0.014
    if index == 2:
        return abs(p[1] - plate[1]) <= 0.014
    return (p[1] - plate[1]) * (1 if index == 0 else -1) >= 0.030


def pair_stable(frames, seq, index):
    """Observe three seconds of supported, released placement with the same position."""
    latest = frames[-1]
    cube = seq[index]
    for frame in reversed(frames):
        if not pair_slot_ok(frame, seq, index):
            return False
        if np.linalg.norm(_p(frame, cube) - _p(latest, cube)) > 0.005:
            return False
        if any(np.linalg.norm(np.asarray(tip) - _p(frame, cube)) < 0.034
               for tip in frame.get("tips", {}).values()):
            return False
        if latest["step"] - frame["step"] >= 90:
            return True
    return False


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
    nodes = _towel_nodes(fr)
    low = (0.295, -0.705, TZ - 0.015)
    high = (1.155, 0.705, TZ + 0.10)
    return len(nodes) > 0 and bool(np.all((nodes >= low) & (nodes <= high)))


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
    after_unfold = (case.get("disturb") or {}).get("kind") == "open_towel_fold"
    refolded = (after_unfold and d is not None and towel_folds(last) >= 1
                and any(towel_folds(f) == 0 for f in F[d + 1:-1]))
    cube_order = case.get("cube_order")
    towel_order = case.get("towel_order")
    if cube_order:
        settled = [pair_stable(F, cube_order, i) for i in range(len(cube_order))]
        entries = [entry_frame(F, i, lambda fr, j: pair_slot_ok(fr, cube_order, j))
                   for i in range(len(cube_order))]
        ordered = all(settled) and all(a <= b for a, b in zip(entries, entries[1:]))
        recovered_pair = (ordered and d is not None and entries[1] > d
                          and all(not pair_slot_ok(fr, cube_order, 2) for fr in F[:entries[1]]))
    if towel_order:
        folds, recovered, stored, towel_ordered = d5_progress(case, F, d)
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
        elif kind == "tape_inside_box":
            got = pts if tape_inside_box(last, args[0]) else 0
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
        elif kind == "cube_pair_slot":
            got = pts if settled[cube_order.index(args[0])] else 0
        elif kind == "cube_pair_order":
            got = pts if ordered else 0
        elif kind == "cube_pair_recovered":
            got = pts if recovered_pair else 0
        elif kind == "towel_single_fold":
            got = pts if folds[args[0]] else 0
        elif kind == "towel_single_stored":
            got = pts if stored[args[0]] is not None else 0
        elif kind == "towel_single_refold":
            got = pts if recovered[args[0]] else 0
        elif kind == "towel_release_order":
            got = pts if towel_ordered else 0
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
        elif kind in ("towel_fold1", "towel_fold2", "towel_once", "towel_spread", "towel_folded_in_box"):
            key = args[0] if args and isinstance(args[0], str) else "towel"
            if kind == "towel_fold1":
                got = pts if towel_folds(last, key=key) >= 1 else 0
            elif kind == "towel_fold2":
                got = pts if towel_folds(last, key=key) >= 2 and (not after_unfold or refolded) else 0
            elif kind == "towel_once":
                got = pts if towel_folds(last, key=key) == 1 else 0
            elif kind == "towel_spread":
                got = pts if any(towel_spread(fr, key=key) for fr in F[SETTLE:]) else 0
            else:
                got = pts if towel_boxed(last, key) and (not after_unfold or refolded) else 0
        elif kind in ("towel_fold_grip", "towel_fold_flip"):
            got = pts if _towel_fold_progress(F[SETTLE:], args[0], flip=kind == "towel_fold_flip") else 0
        elif kind == "towel_selected":
            key = args[0]
            got = pts if any(_held_towel_points(fr, _towel_nodes(fr, key)) for fr in F[SETTLE:]) else 0
        elif kind == "towel_unmoved":
            start = _towel_nodes(F[SETTLE], args[0])
            got = pts if len(start) and all(nodes.shape == start.shape and
                                           np.linalg.norm(nodes - start, axis=1).max() <= 0.025
                                           for nodes in (_towel_nodes(f, args[0]) for f in F[SETTLE:])) else 0
        elif kind == "towel_box_order":
            entries = [entry_frame(F, key, towel_boxed) for key in args[0]]
            got = pts if all(t is not None for t in entries) and all(a < b for a, b in zip(entries, entries[1:])) else 0
        elif kind == "towel_refold":
            got = pts if refolded else 0
        elif kind == "towel_two_corners":
            got = pts if any(_two_corner_lift(fr) for fr in F) else 0
        elif kind == "towel_clear":
            nodes = _towel_nodes(last)
            got = pts if len(nodes) and (nodes[:, 2] > 0.70).all() and not towel_cover(last, args[0]) else 0
        elif kind == "towel_on_side":
            items_all = [n for n in case["objects"] if n not in ("box", "towel", "card", "hand_towel")]
            got = pts if towel_on_table(last) and not towel_cover(last, items_all) else 0
        elif kind == "towel_clear_side":
            got = pts if towel_on_table(last) and not towel_cover(last, args[0]) else 0
        elif kind == "towel_clear_before_disturb":
            initial_clear = F[d] if d is not None else last
            got = pts if towel_on_table(initial_clear) and not towel_cover(initial_clear, args[0]) else 0
        elif kind == "towel_recovered":
            got = pts if d is not None and (len(F) - 1 > d) and towel_on_table(last) and not towel_cover(last, args[0]) else 0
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

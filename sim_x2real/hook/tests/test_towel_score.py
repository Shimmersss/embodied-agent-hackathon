"""D5 scoring on synthetic towel states (no sim): flat, folded once, folded twice, in the box, on the floor, lifted.
Grid as towel.usd: 16 nodes along x (0.30 m) x 21 along y (0.40 m), index = j * 16 + i."""
import sys
import numpy as np
sys.path.insert(0, __file__.rsplit("/tests/", 1)[0])
import shida_score as sc  # noqa: E402

TZ = sc.TZ
NX, NY = 16, 21


def flat(cx=0.46, cy=0.0):
    i, j = np.meshgrid(np.arange(NX), np.arange(NY))
    x = cx - 0.15 + i * 0.02
    y = cy - 0.20 + j * 0.02
    return np.stack([x.ravel(), y.ravel(), np.full(NX * NY, TZ + 0.003)], 1)


def fold_y(n, cy):
    """fold the +y half onto the -y half (about the line y = cy)"""
    n = n.copy()
    m = n[:, 1] > cy
    n[m, 1] = 2 * cy - n[m, 1]
    n[m, 2] += 0.006
    return n


def fold_x(n, cx):
    n = n.copy()
    m = n[:, 0] > cx
    n[m, 0] = 2 * cx - n[m, 0]
    n[m, 2] += 0.012
    return n


def fr(nodes, key="towel", box=(0.46, 0.0)):
    return {key: nodes.tolist(), "objs": {"box": [box[0], box[1], TZ, 0, 0, 0, 1]}}


f0 = flat()
f1 = fold_y(f0, 0.0)
f2 = fold_x(f1, 0.46)
misaligned = f1.copy()
misaligned[(NY - 1) * NX + NX // 2, 0] += 0.05
cases = [
    ("flat", fr(f0), True, 0, False),
    ("folded once", fr(f1), False, 1, False),
    ("misaligned edge midpoint", fr(misaligned), False, 0, False),
    ("folded twice", fr(f2), False, 2, False),
    ("folded twice, off the box", fr(f2, box=(0.46, 0.40)), False, 2, False),
    ("folded twice in the box", fr(f2 - np.r_[f2[:, :2].mean(0) - [0.46, 0.0], -0.004]), False, 2, True),
    ("folded twice, turned, in the box", fr((f2 - np.r_[f2[:, :2].mean(0), 0]) @ np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
                                            + [0.46, 0.0, 0.004]), False, 2, True),
    ("folded twice on the floor", fr(f2 - [0, 0, TZ - 0.02]), False, 0, False),
    ("flat, lifted 20 cm", fr(f0 + [0, 0, 0.20]), False, 0, False),
    ("pink towel folded once", fr(fold_y(flat(cy=-0.26), -0.26), key="towel2"), False, 1, False),
]
bad = 0
for name, f, spread, folds, inbox in cases:
    key = "towel2" if "towel2" in f else "towel"
    got = (sc.towel_spread(f, key=key), sc.towel_folds(f, key=key), sc.towel_in_box(f, key=key))
    ok = got == (spread, folds, inbox)
    bad += not ok
    print(f"{'OK ' if ok else 'BAD'} {name:28s} spread {got[0]!s:5} folds {got[1]} in_box {got[2]!s:5}  want {spread}, {folds}, {inbox}")
print("TOWEL SCORE OK" if not bad else f"{bad} WRONG")
assert not bad

"""Margin test for the loosened layouts (same method/thresholds as robustness.py)."""
import json
from multiprocessing import Pool
import numpy as np
import robustness as rb

DOWN, FWD = rb.DOWN, rb.FWD
JAR = rb.JAR
HOLD = np.array([0.37, 0.08, 0.12])
LID = HOLD + 0.065 * JAR
UP = (("zaxis", (0, 0, 1)),)

POSES = [
    ("D1", "right", "抓抽屉把手 (0.43,-0.08)", (0.43, -0.08, 0.06), "push", [(FWD, ())], True),
    ("D1", "right", "拉开抽屉 (0.33,-0.08)", (0.33, -0.08, 0.06), "push", [(FWD, ())], True),
    ("D1", "left", "取物区远角 (0.50, 0.35)", (0.50, 0.35, 0.02), "grasp", [(DOWN, ())], False),
    ("D1", "right", "取物区远端中线 (0.48, 0)", (0.48, 0.0, 0.02), "grasp", [(DOWN, ())], False),
    ("D2", "left", "侧抓罐身 (0.45, 0.12)", (0.45, 0.12, 0.05), "upright", [(FWD, UP), ((0, -1, 0), UP)], False),
    ("D2", "left", "持罐倾斜 35° @x0.37", tuple(HOLD), "upright",
     [(FWD, (("zaxis", tuple(JAR)),)), (DOWN, (("zaxis", tuple(JAR)),))], False),
    ("D2", "right", "沿罐轴拧盖 @x0.37", tuple(LID), "screw", [(tuple(-JAR), ())], False),
    ("D3", "left", "对折落点 (0.57, 0.17)", (0.57, 0.17, 0.03), "cloth", [(DOWN, ())], False),
    ("D3", "left", "二次对折抓前边 (0.57, 0.10)", (0.57, 0.10, 0.02), "cloth", [(DOWN, ())], False),
    ("D3", "left", "抓近侧左角 (0.23, 0.17)", (0.23, 0.17, 0.02), "cloth", [(DOWN, ())], False),
    ("D4", "right", "侧面 USB 水平插入 (0.325,-0.05)", (0.325, -0.05, 0.025), "insert",
     [(DOWN, (("finger", (0, 1, 0)),)), (FWD, ())], True),
]
rb.POSES = POSES  # job() reads rb.POSES


if __name__ == "__main__":
    jobs = []
    for i, P in enumerate(POSES):
        for g in "GH":
            jobs += [(i, g, dx, dy, 0.0) for dx in rb.OFFS for dy in rb.OFFS]
            if P[6]:
                jobs += [(i, g, 0.0, 0.0, -20.0), (i, g, 0.0, 0.0, 20.0)]
    with Pool(11) as pool:
        out = list(pool.imap_unordered(rb.job, jobs, chunksize=2))
    thr = dict(rb.THR, upright=90)
    json.dump({"poses": [p[:5] for p in POSES], "thr": thr, "results": out},
              open("robustness_v2_raw.json", "w"), ensure_ascii=False)
    print("done", flush=True)

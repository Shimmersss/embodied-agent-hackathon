"""Sensitivity of the final (loosened) layouts to the platform assumption.

Configs:
  A  desktop fx001: arms (0, ±0.29, 0.03), desktop-SDK joint limits   (current baseline)
  B  desktop fx001 geometry + official Quanta X1 Pro joint limits
  C  Quanta X1 Pro: arms ±0.266 (SDK ex001 urdf), official limits, shoulder base 3 cm above table
  D  same, base 15 cm above table (lift raised)
  E  same, base 30 cm above table
Official limits (x2robot.com/en/product/quantum1): J1 ±160, J2 0~210, J3 -160~0,
J4 ±90, J5 ±90, J6 ±110 deg.
Each pose is checked at nominal and at all dx,dy in {-5,0,+5} cm.
"""
import json
from multiprocessing import Pool
import numpy as np
import kin
import robustness as rb
V1_POSES = list(rb.POSES)
import robustness_v2 as rb2
rb.POSES = V1_POSES

OFFICIAL = (np.radians([-160, 0, -160, -90, -90, -110]), np.radians([160, 210, 0, 90, 90, 110]))
DESK = (kin.LOWER.copy(), kin.UPPER.copy())
CONFIGS = {
    "A": (0.29, 0.03, DESK),
    "B": (0.29, 0.03, OFFICIAL),
    "C": (0.266, 0.03, OFFICIAL),
    "D": (0.266, 0.15, OFFICIAL),
    "E": (0.266, 0.30, OFFICIAL),
}
# final layout = v2 poses + unchanged v1 poses
replaced = {"抓抽屉把手", "拉开抽屉 10cm", "取物区远角 (0.55, 0.35)", "取物区远端中线 (0.55, 0)",
            "侧抓罐身", "持罐倾斜 35°", "沿罐轴拧盖", "第一次对折落点 (0.62, 0.17)",
            "二次对折抓前边 (0.62, 0.10)", "抓近侧左角", "侧面 USB 水平插入 (0.375,-0.03)"}
POSES = [p for p in V1_POSES if p[2] not in replaced] + [p for p in rb2.POSES if "侧面 USB" not in p[2]]
THR = dict(rb.THR, upright=90)


def job(args):
    cfg, i, g, dx, dy = args
    half, h, (lo, up) = CONFIGS[cfg]
    kin.MOUNT["left"] = np.array([0.0, half, h])
    kin.MOUNT["right"] = np.array([0.0, -half, h])
    kin.LOWER, kin.UPPER = lo, up
    demo, arm, name, pos, kind, strategies, _ = POSES[i]
    b = rb.best_tilt(arm, g, (pos[0] + dx, pos[1] + dy, pos[2]), strategies)
    return cfg, i, g, dx, dy, None if b is None else round(b[0], 1)


if __name__ == "__main__":
    jobs = [(c, i, g, dx, dy) for c in CONFIGS for i in range(len(POSES)) for g in "GH"
            for dx in (-0.05, 0, 0.05) for dy in (-0.05, 0, 0.05)]
    with Pool(11) as pool:
        out = list(pool.imap_unordered(job, jobs, chunksize=4))
    res = {}
    for c, i, g, dx, dy, t in out:
        res.setdefault((c, i, g), []).append((dx, dy, t))
    summary = []
    for i, (demo, arm, name, pos, kind, _, _) in enumerate(POSES):
        row = {"demo": demo, "pose": name, "thr": THR[kind]}
        for c in CONFIGS:
            for g in "GH":
                pts = res[(c, i, g)]
                nom = [t for dx, dy, t in pts if dx == 0 and dy == 0][0]
                okn = nom is not None and nom <= THR[kind]
                ok5 = all(t is not None and t <= THR[kind] for _, _, t in pts)
                row[f"{c}{g}"] = "✔" if ok5 else ("△" if okn else "✘")
        summary.append(row)
    json.dump(summary, open("sensitivity_summary.json", "w"), ensure_ascii=False, indent=1)
    hdr = "  ".join(f"{c}{g}" for c in CONFIGS for g in "GH")
    print(f"{'pose':34s} {hdr}")
    for r in summary:
        print(f"{r['demo']} {r['pose']:31s} " + "  ".join(f"{r[c+g]:2s}" for c in CONFIGS for g in "GH"))

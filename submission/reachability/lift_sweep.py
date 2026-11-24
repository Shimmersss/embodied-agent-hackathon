"""Quanta X1 Pro: sweep shoulder height above the tabletop (set by the lift)
for the final demo layout. Each pose is checked at nominal and at every
dx, dy in {-5, 0, +5} cm (position-generalization margin).

Shoulder height h = arm-base height above the tabletop. For a 0.75 m table,
lift = h + 0.39 m (lift range 0..0.78 -> h in -0.39..+0.39).
"""
import json
from multiprocessing import Pool
import numpy as np
import kin
import robustness as rb

V1 = list(rb.POSES)
import robustness_v2 as rb2  # noqa: E402  (overwrites rb.POSES; restore below)
rb.POSES = V1

H_VALUES = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.39]
DOWN, FWD = rb.DOWN, rb.FWD
REPLACED = {"抓抽屉把手", "拉开抽屉 10cm", "取物区远角 (0.55, 0.35)", "取物区远端中线 (0.55, 0)",
            "侧抓罐身", "持罐倾斜 35°", "沿罐轴拧盖", "第一次对折落点 (0.62, 0.17)",
            "二次对折抓前边 (0.62, 0.10)", "抓近侧左角", "侧面 USB 水平插入 (0.375,-0.03)"}
POSES = [p for p in V1 if p[2] not in REPLACED] + \
        [p for p in rb2.POSES if "侧面 USB" not in p[2] and "二次对折" not in p[2]]
# drawer handle: allow grasping the bar from the front OR from above (both fine for a bar handle)
POSES = [(d, a, n, pos, "grasp", [(FWD, ()), (DOWN, ())], y) if "抽屉" in n else (d, a, n, pos, k, s, y)
         for d, a, n, pos, k, s, y in POSES]
THR = dict(rb.THR, upright=90)


def job(args):
    h, i, g, dx, dy = args
    kin.configure("quanta", shoulder_h=h)
    demo, arm, name, pos, kind, strategies, _ = POSES[i]
    b = rb.best_tilt(arm, g, (pos[0] + dx, pos[1] + dy, pos[2]), strategies)
    return h, i, g, dx, dy, None if b is None else round(b[0], 1)


if __name__ == "__main__":
    jobs = [(h, i, g, dx, dy) for h in H_VALUES for i in range(len(POSES)) for g in "GH"
            for dx in (-0.05, 0, 0.05) for dy in (-0.05, 0, 0.05)]
    with Pool(11) as pool:
        out = list(pool.imap_unordered(job, jobs, chunksize=4))
    res = {}
    for h, i, g, dx, dy, t in out:
        res.setdefault((h, i, g), []).append((dx, dy, t))
    table = []
    for i, (demo, arm, name, pos, kind, _, _) in enumerate(POSES):
        row = {"demo": demo, "pose": name, "pos": pos, "thr": THR[kind]}
        for h in H_VALUES:
            for g in "GH":
                pts = res[(h, i, g)]
                nom = [t for dx, dy, t in pts if dx == 0 and dy == 0][0]
                ok5 = all(t is not None and t <= THR[kind] for _, _, t in pts)
                okn = nom is not None and nom <= THR[kind]
                row[f"{h:.2f}{g}"] = "✔" if ok5 else ("△" if okn else "✘")
        table.append(row)
    json.dump({"h_values": H_VALUES, "rows": table}, open("lift_sweep.json", "w"), ensure_ascii=False, indent=1)
    print(f"{'h (m) →':38s}" + "".join(f"{h:^8.2f}" for h in H_VALUES))
    print(f"{'':38s}" + "".join(f"{'G  H':^8s}" for _ in H_VALUES))
    for r in sorted(table, key=lambda r: r["demo"]):
        print(f"{r['demo']} {r['pose']:34s}" + "".join(f"{r[f'{h:.2f}G']+'  '+r[f'{h:.2f}H']:^8s}" for h in H_VALUES))
    tot = {h: sum(r[f"{h:.2f}{g}"] == "✔" for r in table for g in "GH") for h in H_VALUES}
    print("全部通过(±5cm)的位姿数 / 总数", {h: f"{v}/{2*len(table)}" for h, v in tot.items()})

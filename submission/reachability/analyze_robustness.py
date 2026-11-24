"""Summarize robustness_raw.json into a margin verdict per pose and gripper."""
import json
from collections import defaultdict

d = json.load(open("robustness_raw.json"))
poses, thr = d["poses"], d["thr"]
R = defaultdict(dict)
for i, g, dx, dy, yaw, tilt, margin in d["results"]:
    R[(i, g)][(round(dx * 100), round(dy * 100), int(yaw))] = (tilt, margin)

DIRS = {(10, 0): "前移", (-10, 0): "后移", (0, 10): "左移", (0, -10): "右移"}
rows = []
for i, (demo, arm, name, pos, kind) in enumerate(poses):
    t = thr[kind]
    row = {"demo": demo, "arm": arm, "pose": name, "kind": kind, "thr": t}
    for g in "GH":
        res = R[(i, g)]
        ok = lambda k: k in res and res[k][0] is not None and res[k][0] <= t
        base = res.get((0, 0, 0), (None, None))
        safe = None
        for r in (0, 5, 10):
            keys = [(dx, dy, 0) for dx in (-10, -5, 0, 5, 10) for dy in (-10, -5, 0, 5, 10)
                    if max(abs(dx), abs(dy)) <= r]
            if all(ok(k) for k in keys):
                safe = r
        fails = [lab for (dx, dy), lab in DIRS.items() if not ok((dx, dy, 0))]
        yaw_keys = [k for k in res if k[2] != 0]
        yaw_ok = all(ok(k) for k in yaw_keys) if yaw_keys else None
        verdict = ("不过" if safe is None else "临界" if safe == 0 else "够用(±5cm)" if safe == 5
                   else "宽裕(±10cm)")
        if yaw_ok is False and safe is not None:
            verdict += "，转 20° 失败"
        row[g] = {"base_tilt": base[0], "joint_margin": base[1], "safe_cm": safe,
                  "fail_dirs_10cm": fails, "yaw20_ok": yaw_ok, "verdict": verdict}
    rows.append(row)

json.dump(rows, open("robustness_summary.json", "w"), ensure_ascii=False, indent=1)
for r in rows:
    s = lambda x: (f'{x["verdict"]:14s} 偏{x["base_tilt"]}° 关节余量{x["joint_margin"]}° '
                   f'10cm失败:{"/".join(x["fail_dirs_10cm"]) or "-"}')
    print(f'{r["demo"]} {r["pose"]:26s} 阈值{r["thr"]:>2}° | G {s(r["G"])} | H {s(r["H"])}')

"""Margin test for the (revised) demo layouts.

For every key pose, shift the target by dx, dy in {-10,-5,0,+5,+10} cm (and,
for direction-sensitive poses, rotate the desired approach by +/-20 deg about z)
and check whether the pose still passes its action-specific tilt threshold.

Thresholds (max allowed deviation from ideal approach):
  insert 3 deg | screw 10 deg | push/pull & upright 15 deg | grasp/place 30 deg | cloth 35 deg
"""
import json
from multiprocessing import Pool
import numpy as np
import kin

THR = {"insert": 3, "screw": 10, "push": 15, "upright": 15, "grasp": 30, "cloth": 35}
DOWN = (0, 0, -1)
FWD = (1, 0, 0)


def jar_axis(a_deg):
    a = np.radians(a_deg)
    return np.array([0.0, -np.sin(a), np.cos(a)])


JAR = jar_axis(35)
LID = np.array([0.40, 0.08, 0.12]) + 0.065 * JAR

# (demo, arm, name, pos, kind, [(desired, cons), ...], yaw_sensitive)
POSES = [
    ("D1", "right", "抓抽屉把手", (0.43, 0.0, 0.06), "push", [(FWD, ())], True),
    ("D1", "right", "拉开抽屉 10cm", (0.33, 0.0, 0.06), "push", [(FWD, ())], True),
    ("D1", "left", "取物区远角 (0.55, 0.35)", (0.55, 0.35, 0.02), "grasp", [(DOWN, ())], False),
    ("D1", "right", "取物区远端中线 (0.55, 0)", (0.55, 0.0, 0.02), "grasp", [(DOWN, ())], False),
    ("D1", "left", "取物区近角 (0.20, 0.35)", (0.20, 0.35, 0.02), "grasp", [(DOWN, ())], False),
    ("D1", "left", "投放到抽屉上方", (0.38, 0.0, 0.19), "grasp", [(DOWN, ())], False),
    ("D2", "left", "侧抓罐身", (0.40, 0.12, 0.05), "upright",
     [(FWD, (("zaxis", (0, 0, 1)),)), ((0, -1, 0), (("zaxis", (0, 0, 1)),))], False),
    ("D2", "left", "持罐倾斜 35°", (0.40, 0.08, 0.12), "upright",
     [(FWD, (("zaxis", tuple(JAR)),)), (DOWN, (("zaxis", tuple(JAR)),))], False),
    ("D2", "right", "沿罐轴拧盖", tuple(LID), "screw", [(tuple(-JAR), ())], False),
    ("D2", "left", "倾倒 120°", (0.40, 0.0, 0.175), "upright",
     [(FWD, (("zaxis", tuple(jar_axis(120))),)), (DOWN, (("zaxis", tuple(jar_axis(120))),))], False),
    ("D3", "left", "抓近侧左角", (0.28, 0.17, 0.02), "cloth", [(DOWN, ())], False),
    ("D3", "left", "提起悬垂 z=0.40", (0.45, 0.16, 0.40), "cloth", [(DOWN, ()), (FWD, ())], False),
    ("D3", "left", "第一次对折落点 (0.62, 0.17)", (0.62, 0.17, 0.03), "cloth", [(DOWN, ())], False),
    ("D3", "left", "二次对折抓前边 (0.62, 0.10)", (0.62, 0.10, 0.02), "cloth", [(DOWN, ())], False),
    ("D3", "left", "水平放入前方收纳篮", (0.70, 0.085, 0.18), "push", [(FWD, ())], True),
    ("D4", "right", "俯抓插头", (0.35, -0.20, 0.02), "grasp", [(DOWN, ())], False),
    ("D4", "left", "压入理线夹", (0.35, 0.15, 0.02), "grasp", [(DOWN, ())], False),
    ("D4", "right", "朝上 USB 竖直插入 (0.30,-0.15)", (0.30, -0.15, 0.065), "insert",
     [(DOWN, (("finger", (1, 0, 0)),))], False),
    ("D4", "right", "侧面 USB 水平插入 (0.375,-0.03)", (0.375, -0.03, 0.025), "insert",
     [(DOWN, (("finger", (0, 1, 0)),)), (FWD, ())], True),
    ("D5", "right", "托盘中抓工具", (0.40, -0.28, 0.03), "grasp", [(DOWN, ())], False),
    ("D5", "left", "空中交接接杆", (0.45, 0.07, 0.25), "grasp", [(DOWN, ()), (FWD, ())], False),
    ("D5", "left", "递给人 x=0.70", (0.70, 0.10, 0.25), "push", [(FWD, ()), (DOWN, ())], True),
    ("D5", "right", "竖插工具架", (0.35, -0.35, 0.21), "upright",
     [(FWD, (("zaxis", (0, 0, 1)),)), ((0, 1, 0), (("zaxis", (0, 0, 1)),))], False),
]
OFFS = [-0.10, -0.05, 0.0, 0.05, 0.10]


def rotz(v, deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    v = np.asarray(v, float)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]])


def best_tilt(arm, g, pos, strategies, yaw=0.0):
    best = None
    for desired, cons in strategies:
        d = rotz(desired, yaw)
        cons2 = tuple((k, tuple(rotz(v, yaw)) if k == "finger" else v) for k, v in cons)
        ok, tilt, q, margin = kin.min_tilt(arm, g, pos, d, cons2, n_random=14,
                                           rng=np.random.default_rng(7))
        if ok and (best is None or tilt < best[0]):
            best = (tilt, margin)
    return best


def job(args):
    i, g, dx, dy, yaw = args
    demo, arm, name, pos, kind, strategies, _ = POSES[i]
    p = (pos[0] + dx, pos[1] + dy, pos[2])
    b = best_tilt(arm, g, p, strategies, yaw)
    return i, g, dx, dy, yaw, (None if b is None else round(b[0], 1)), (None if b is None else round(b[1], 1))


if __name__ == "__main__":
    jobs = []
    for i, P in enumerate(POSES):
        for g in "GH":
            for dx in OFFS:
                for dy in OFFS:
                    jobs.append((i, g, dx, dy, 0.0))
            if P[6]:
                jobs += [(i, g, 0.0, 0.0, -20.0), (i, g, 0.0, 0.0, 20.0)]
    out = []
    with Pool(11) as pool:
        for k, r in enumerate(pool.imap_unordered(job, jobs, chunksize=2)):
            out.append(r)
            if k % 200 == 0:
                print(f"{k}/{len(jobs)}", flush=True)
    json.dump({"poses": [p[:5] for p in POSES], "thr": THR, "results": out},
              open("robustness_raw.json", "w"), ensure_ascii=False)
    print("done", flush=True)

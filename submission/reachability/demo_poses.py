"""Key-pose reachability for the 5 submitted demos, G and H grippers.

Each pose has one or more strategies (desired approach + hard constraints).
Reported value = smallest achievable tilt (deg) of the approach axis from the
desired direction, TCP exactly at the point, no arm/table collision.
Layout coordinates are proposals (table frame: x forward, y left, z up, m).
Table-level grasps use TCP z = 0.02 (fingertips touching the tabletop).
"""
import json
import numpy as np
import kin

DOWN = ((0, 0, -1), ())
FWD = ((1, 0, 0), ())


def side_upright(toward):  # side grasp of an upright cylinder: approach horizontal, gripper z vertical
    return (toward, (("zaxis", (0, 0, 1)),))


def pour(deg, toward):  # jar axis (= gripper z) tilted `deg` from vertical toward -y
    a = np.radians(deg)
    return (toward, (("zaxis", (0.0, -np.sin(a), np.cos(a))),))


POSES = [
    # ---------------- D1 desk tidy (organizer at x 0.45-0.65, y 0) -----------
    ("D1", "right", "抓抽屉把手（未拉开）", (0.43, 0.0, 0.06), [FWD, DOWN]),
    ("D1", "right", "抽屉拉开 10 cm", (0.33, 0.0, 0.06), [FWD, DOWN]),
    ("D1", "left", "取物区左前角 (0.60, 0.35)", (0.60, 0.35, 0.02), [DOWN]),
    ("D1", "left", "取物区左后角 (0.22, 0.35)", (0.22, 0.35, 0.02), [DOWN]),
    ("D1", "right", "取物区右前角 (0.60, -0.35)", (0.60, -0.35, 0.02), [DOWN]),
    ("D1", "right", "取物区中线前 (0.55, 0)", (0.55, 0.0, 0.02), [DOWN]),
    ("D1", "left", "投放到抽屉上方 (0.38, 0, 0.19)", (0.38, 0.0, 0.19), [DOWN]),
    ("D1", "right", "推回抽屉", (0.45, 0.0, 0.06), [FWD]),
    # ---------------- D2 jar & beans (jar y=0.12, cup y=-0.08) ---------------
    ("D2", "left", "侧抓罐身", (0.40, 0.12, 0.05), [side_upright((1, 0, 0)), side_upright((0, -1, 0))]),
    ("D2", "left", "抬起并固定罐子", (0.40, 0.08, 0.12), [side_upright((1, 0, 0)), side_upright((0, -1, 0))]),
    ("D2", "right", "俯抓瓶盖 (z=0.185)", (0.40, 0.08, 0.185), [DOWN]),
    ("D2", "right", "瓶盖放到托盘", (0.30, -0.30, 0.02), [DOWN]),
    ("D2", "left", "倾倒 90°（罐口朝 -y）", (0.40, 0.01, 0.15), [pour(90, (1, 0, 0)), pour(90, (0, 0, -1))]),
    ("D2", "left", "倾倒 120°", (0.40, 0.0, 0.175), [pour(120, (1, 0, 0)), pour(120, (0, 0, -1))]),
    # ---------------- D3 towel (34x34 cm, centered x 0.45) --------------------
    ("D3", "left", "抓近侧左角", (0.28, 0.17, 0.02), [DOWN]),
    ("D3", "right", "抓近侧右角", (0.28, -0.17, 0.02), [DOWN]),
    ("D3", "left", "双臂提起悬垂（z=0.40）", (0.45, 0.16, 0.40), [DOWN, FWD]),
    ("D3", "right", "双臂提起悬垂（z=0.40）", (0.45, -0.16, 0.40), [DOWN, FWD]),
    ("D3", "left", "对折落点（远侧左角）", (0.62, 0.17, 0.03), [DOWN]),
    ("D3", "right", "对折落点（远侧右角）", (0.62, -0.17, 0.03), [DOWN]),
    ("D3", "left", "二次对折：抓左边中点", (0.535, 0.17, 0.02), [DOWN]),
    ("D3", "left", "二次对折：放到右侧（跨中线）", (0.535, -0.16, 0.03), [DOWN]),
    ("D3", "left", "放入前方收纳篮", (0.70, 0.085, 0.18), [DOWN]),
    ("D3", "right", "放入前方收纳篮", (0.70, -0.085, 0.18), [DOWN]),
    # ---------------- D4 USB (strip at x 0.45, y 0, top z 0.04) ---------------
    ("D4", "right", "俯抓桌面上的插头", (0.35, -0.20, 0.02), [DOWN]),
    ("D4", "left", "线缆压入理线夹", (0.35, 0.15, 0.02), [DOWN]),
    ("D4", "right", "朝上 USB 口：插到位（须竖直）", (0.45, -0.03, 0.065), [((0, 0, -1), (("finger", (1, 0, 0)),))]),
    ("D4", "right", "朝前 USB 口：插到位（插头水平朝 +x）", (0.375, -0.03, 0.025),
     [((0, 0, -1), (("finger", (0, 1, 0)),)), ((1, 0, 0), ())]),
    # ---------------- D5 tool handover ----------------------------------------
    ("D5", "right", "托盘中俯抓工具手柄", (0.40, -0.28, 0.03), [DOWN]),
    ("D5", "right", "空中交接：右手持柄", (0.45, -0.05, 0.25), [DOWN, FWD]),
    ("D5", "left", "空中交接：左手接杆", (0.45, 0.07, 0.25), [DOWN, FWD]),
    ("D5", "left", "递给人（x=0.70）", (0.70, 0.10, 0.25), [FWD, DOWN]),
    ("D5", "left", "递给人（x=0.80）", (0.80, 0.10, 0.25), [FWD, DOWN]),
    ("D5", "right", "从人手接回（x=0.70）", (0.70, -0.10, 0.25), [FWD, DOWN]),
    ("D5", "right", "竖插工具架（插到位）", (0.35, -0.35, 0.21), [side_upright((1, 0, 0)), side_upright((0, -1, 0))]),
]


def grade(t):
    if t is None:
        return "不可达"
    return "可垂直/正对" if t <= 10 else "可行（需倾斜）" if t <= 30 else "勉强" if t <= 45 else "不可行"


def run():
    rows = []
    for demo, arm, name, pos, strategies in POSES:
        r = {"demo": demo, "arm": arm, "pose": name, "pos": pos}
        for g in ("G", "H"):
            best = (False, 999.0, None, 0.0, -1)
            for si, (desired, cons) in enumerate(strategies):
                ok, tilt, q, margin = kin.min_tilt(arm, g, pos, desired, cons, n_random=40,
                                                   rng=np.random.default_rng(1))
                if ok and tilt < best[1]:
                    best = (ok, tilt, q, margin, si)
            ok, tilt, q, margin, si = best
            r[g] = {"ok": ok, "tilt_deg": round(tilt, 1) if ok else None, "strategy": si,
                    "grade": grade(tilt if ok else None), "margin_deg": round(margin, 1),
                    "q_deg": np.degrees(q).round(1).tolist() if ok else None}
        rows.append(r)
        f = lambda d: f'{d["grade"]:8s}{"" if d["tilt_deg"] is None else f"{d['tilt_deg']:5.1f}°"}'
        print(f'{demo} {arm:5s} {name:30s} G: {f(r["G"]):18s} H: {f(r["H"])}', flush=True)
    # D2 lid unscrewing: which finger-axis angles are available near top-down
    roll = {}
    for g in ("G", "H"):
        res = []
        for th in range(-90, 91, 15):
            v = (np.cos(np.radians(th)), np.sin(np.radians(th)), 0)
            ok, tilt, _, _ = kin.min_tilt("right", g, (0.40, 0.08, 0.185), (0, 0, -1),
                                          (("finger", v),), n_random=30, rng=np.random.default_rng(2))
            res.append((th, round(tilt, 1) if ok else None))
        roll[g] = res
        print("D2 lid: finger angle -> min tilt", g, res, flush=True)
    json.dump({"poses": rows, "lid_roll": roll}, open("demo_results.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    run()

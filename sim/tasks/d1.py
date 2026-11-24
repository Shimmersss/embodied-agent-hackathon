"""D1 按色序拣选胶带装盒 — read the card, pick the four ribbon rolls in that order into the brown box."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from qx import scene as S, vision as V
from qx.task import Task, T, OPEN
from qx.robot import rot_topdown

CN = {"tape_red": "红色", "tape_black": "黑色", "tape_dirty_yellow": "土黄色", "tape_purple": "紫色"}
TAPES = {"tape_red": (0.46, 0.25), "tape_purple": (0.60, 0.23),
         "tape_black": (0.46, -0.25), "tape_dirty_yellow": (0.60, -0.24)}
BOX = (0.53, 0.0)


def build():
    objs = "".join(S.tape(n, p, width=0.025 if n == "tape_purple" else 0.02, yaw=0.4 * i)
                   for i, (n, p) in enumerate(TAPES.items()))
    objs += S.storage_box(BOX, yaw=np.pi / 2) + S.color_card("tape", (0.80, 0.42))
    return objs


def run(out):
    try:
        return _run(out)
    finally:
        if _T.get("t") is not None and not _T.get("saved"):
            _T["t"].save(out.replace(".mp4", "_partial.mp4"))


_T = {}


def _run(out):
    t = Task(build(), "D1 按色序拣选胶带装盒 | 头部相机第一视角")
    t.caption("M1 观察位：识别提示纸色条顺序与桌面物体")
    _T["t"] = t
    t.r.wait(1.0)
    obs, inst = t.observe(list(TAPES) + ["box"])
    bars = V.read_card(t.m, obs)
    order, _ = V.match_colors(bars, {k: inst[k] for k in TAPES})
    t.log(action="read_card", bars=[V.color_name(b) for b in bars], order=order)
    t.caption("识别顺序：" + " → ".join(CN[n] for n in order))
    t.r.wait(1.5)
    box_c = inst["box"]["center"]
    slots = {"left": [np.array([box_c[0], box_c[1] + 0.055])], "right": [np.array([box_c[0], box_c[1] - 0.055])]}
    placed = []
    for k, name in enumerate(order):
        _, inst = t.observe([name])                         # re-locate the current target
        c = inst[name]["center"]
        side = "left" if c[1] > 0 else "right"
        arm = "左臂" if side == "left" else "右臂"
        h = 0.025 if name == "tape_purple" else 0.02
        t.caption(f"第{k + 1}个：M3 {arm}对准{CN[name]}胶带")
        ok = t.pick(side, name, c, yaw=0.0, grasp_z=T + 0.016)
        tries = 0
        while not ok and tries < 2:                          # correction: re-observe and retry
            tries += 1
            t.caption(f"未夹稳，重新识别后再抓（第{tries}次）")
            t.release(side)
            _, inst = t.observe([name]); c = inst[name]["center"]
            ok = t.pick(side, name, c, yaw=0.0, grasp_z=T + 0.016)
        t.caption(f"第{k + 1}个：G1 夹住{CN[name]}胶带，M2 抬起越过盒壁")
        t.lift(side, 0.14)
        slot = slots[side][0]
        t.carry(side, slot, T + 0.17)
        t.caption(f"第{k + 1}个：F1 盒内下降，触底即停")
        bid = t.m.body(name).id
        t.lower_until_contact(side, bid, z_min=T + 0.012, fast_to=T + 0.016 + 0.004 + 0.03 * (len(placed) >= 2) + 0.03)
        t.caption(f"第{k + 1}个：P2 松开夹爪，{CN[name]}胶带放入盒中")
        t.release(side, dz=0.14)
        placed.append(name)
        t.log(action="placed", obj=name, side=side)
        t.go_home([side], 1.2)
    t.caption("复检：确认胶带均在盒内，机械臂复位")
    t.r.wait(1.5)
    # ---------------------------------------------------------------- verify
    bx = t.d.xpos[t.m.body("box").id]
    res = {}
    for n in TAPES:
        p = t.d.xpos[t.m.body(n).id]
        inside = abs(p[0] - bx[0]) < 0.086 and abs(p[1] - bx[1]) < 0.121 and p[2] < T + 0.075
        res[n] = dict(pos=np.round(p, 3).tolist(), in_box=bool(inside))
    card_truth = ["tape_red", "tape_black", "tape_dirty_yellow", "tape_purple"]
    report = dict(task="D1", card_read=order, card_truth=card_truth, pick_order=placed,
                  order_correct=placed == card_truth, objects=res,
                  success=placed == card_truth and all(v["in_box"] for v in res.values()),
                  sim_time=round(t.d.time, 1), events=t.events)
    t.caption("完成：4 个胶带按色序放入收纳盒" if report["success"] else "未完成")
    t.r.wait(1.0)
    t.save(out)
    _T["saved"] = True
    return report


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "videos/D1_tape_sequence.mp4"
    rep = run(out)
    json.dump(rep, open(out.replace(".mp4", ".json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k != "events"}, ensure_ascii=False, indent=1))

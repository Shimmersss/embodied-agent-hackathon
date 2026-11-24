"""D3 按色序堆叠小方块 — read the card; first cube onto the pink plate, each next cube on top of the previous."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from qx import scene as S, vision as V
from qx.task import Task, T
from qx.robot import rot_topdown

CN = {"cube_red": "红色", "cube_yellow": "黄色", "cube_green": "绿色", "cube_blue": "蓝色"}
CUBES = {"cube_red": (0.46, 0.21, 0.5), "cube_yellow": (0.59, 0.22, -0.3),
         "cube_green": (0.46, -0.21, 0.2), "cube_blue": (0.59, -0.21, 0.7)}
PLATE = (0.53, 0.0)
A = 0.025


def build():
    objs = "".join(S.cube(n, p[:2], yaw=p[2]) for n, p in CUBES.items())
    return objs + S.plate("plate_pink", PLATE) + S.color_card("cube", (0.80, 0.42))


def wrap90(a):
    return (a + np.pi / 4) % (np.pi / 2) - np.pi / 4


def run(out):
    try:
        return _run(out)
    finally:
        if _T.get("t") is not None and not _T.get("saved"):
            _T["t"].save(out.replace(".mp4", "_partial.mp4"))


_T = {}


def _run(out):
    t = Task(build(), "D3 按色序堆叠小方块 | 头部相机第一视角")
    t.caption("M1 观察位：识别提示纸色条顺序与小方块、粉色盘子")
    _T["t"] = t
    t.r.wait(1.0)
    obs, inst = t.observe(list(CUBES) + ["plate_pink"])
    bars = V.read_card(t.m, obs)
    order, _ = V.match_colors(bars, {k: inst[k] for k in CUBES})
    t.log(action="read_card", bars=[V.color_name(b) for b in bars], order=order)
    t.caption("堆叠顺序（自下而上）：" + " → ".join(CN[n] for n in order))
    t.r.wait(1.5)
    plate_c = inst["plate_pink"]["center"]
    stack = []
    for k, name in enumerate(order):
        obs, cur = t.observe([name] + stack[-1:])
        c = cur[name]["center"]
        yaw = V.rect_yaw(cur[name], obs)
        side = "left" if c[1] > 0 else "right"
        arm = "左臂" if side == "left" else "右臂"
        t.caption(f"第{k + 1}块：M3 {arm}对准{CN[name]}方块")
        ok = t.pick(side, name, c, yaw, grasp_z=T + 0.016, open_w=0.055)
        tries = 0
        while not ok and tries < 2:
            tries += 1
            t.caption("未夹稳，重新识别后再抓")
            t.release(side, open_w=0.055)
            obs, cur = t.observe([name]); c = cur[name]["center"]; yaw = V.rect_yaw(cur[name], obs)
            ok = t.pick(side, name, c, yaw, grasp_z=T + 0.016, open_w=0.055)
        t.caption(f"第{k + 1}块：G1 夹住{CN[name]}方块并抬起")
        t.lift(side, 0.12 + A * k)
        if k == 0:
            tgt, tyaw, txt = plate_c[:2], 0.0, "粉色盘子中央"
        else:
            top = stack[-1]
            tc = cur[top]["center"]
            tgt, tyaw, txt = tc[:2], V.rect_yaw(cur[top], obs), f"{CN[top]}方块正上方"
        p, R = t.r.tcp_pose(side)
        # held cube faces are aligned with the closing axis -> turn closing axis to the tower's face yaw
        Rt = t.r.best_R(side, [tgt[0], tgt[1], p[2]], rot_topdown(tyaw))
        t.caption(f"第{k + 1}块：M3 移至{txt}，对准中心与朝向")
        t.carry(side, tgt, p[2], R=Rt)
        surface = T + 0.002 + A * k
        t.caption(f"第{k + 1}块：F1 缓慢下降，接触即停")
        t.lower_until_contact(side, t.m.body(name).id, z_min=surface + 0.010, speed=0.03,
                              fast_to=surface + 0.0125 + 0.003 + 0.025)
        t.caption(f"第{k + 1}块：{'P2 放入盘中' if k == 0 else 'P3 叠放在上一块上面'}")
        t.r.grip(side, 0.045, 0.5)
        t.lift(side, 0.10, 0.8)
        stack.append(name)
        t.log(action="stacked", obj=name, level=k + 1)
        t.go_home([side], 1.2)
    t.caption("复检：相机检查堆叠顺序与对齐，机械臂复位")
    t.r.wait(2.0)
    pc = t.d.xpos[t.m.body("plate_pink").id]
    res, ok_all, prev = {}, True, None
    for k, n in enumerate(order):
        p = t.d.xpos[t.m.body(n).id]
        lvl_ok = abs(p[2] - (T + 0.002 + A * k + A / 2)) < 0.006
        off = float(np.linalg.norm(p[:2] - (pc[:2] if prev is None else prev[:2])))
        res[n] = dict(level=k + 1, pos=np.round(p, 4).tolist(), height_ok=bool(lvl_ok),
                      offset_to_below_mm=round(off * 1000, 1))
        ok_all &= lvl_ok and (off < 0.005 if prev is not None else off < 0.03)
        prev = p
    truth = ["cube_red", "cube_yellow", "cube_green", "cube_blue"]
    rep = dict(task="D3", card_read=order, card_truth=truth, stack_bottom_to_top=stack,
               objects=res, success=bool(ok_all and stack == truth), sim_time=round(t.d.time, 1), events=t.events)
    t.caption("完成：4 块按色序堆叠在粉色盘子上" if rep["success"] else "未完成")
    t.r.wait(1.0)
    t.save(out)
    _T["saved"] = True
    return rep


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "videos/D3_cube_stacking.mp4"
    rep = run(out)
    json.dump(rep, open(out.replace(".mp4", ".json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k != "events"}, ensure_ascii=False, indent=1))

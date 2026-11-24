"""D2 桌面垃圾分类 — classify battery / bottle / card box / tissue and put each on the plate of its colour."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from qx import scene as S, vision as V
from qx.task import Task, T, OPEN

ITEMS = {"bottle": (0.45, 0.30), "card_box": (0.46, 0.10), "battery": (0.45, -0.10), "tissue": (0.46, -0.28)}
PLATES = {"plate_blue": (0.58, 0.26), "plate_red": (0.60, 0.0), "plate_yellow": (0.58, -0.26)}
CAT_CN = {"recyclable": "可回收垃圾", "hazardous": "有害垃圾", "other": "其他垃圾"}
OBJ_CN = {"bottle": "饮料瓶", "card_box": "纸牌盒", "battery": "电池", "tissue": "小包纸巾"}
PLATE_CN = {"blue": "蓝色", "red": "红色", "yellow": "黄色"}


def build():
    return (S.bottle(ITEMS["bottle"]) + S.card_box(ITEMS["card_box"], yaw=0.5) + S.battery(ITEMS["battery"], yaw=-0.6)
            + S.tissue(ITEMS["tissue"], yaw=0.3) + "".join(S.plate(n, p) for n, p in PLATES.items()))


def classify(i):
    """Rule-based recogniser from what the head camera measures (height, footprint, colour)."""
    h = i["top"] - T
    big, small = i["size"]
    bright = float(np.mean(i["color"]))
    name = V.color_name(i["color"])
    if h > 0.10:
        return "bottle", "recyclable"
    if bright < 0.25 and h > 0.025:
        return "battery", "hazardous"
    if name == "blue":
        return "tissue", "other"
    return "card_box", "recyclable"


def plate_category(i):
    n = V.color_name(i["color"])
    return {"blue": "recyclable", "red": "hazardous", "yellow": "other"}.get(n), n


def run(out):
    try:
        return _run(out)
    finally:
        if _T.get("t") is not None and not _T.get("saved"):
            _T["t"].save(out.replace(".mp4", "_partial.mp4"))


_T = {}


def _run(out):
    t = Task(build(), "D2 桌面垃圾分类 | 头部相机第一视角")
    t.caption("M1 观察位：识别桌面物品类别与三个盘子")
    _T["t"] = t
    t.r.wait(1.0)
    obs, inst = t.observe(list(ITEMS) + list(PLATES))
    plates = {}
    for p in PLATES:
        cat, col = plate_category(inst[p])
        plates[cat] = dict(body=p, center=inst[p]["center"], color=col)
    recog = {}
    for n in ITEMS:
        kind, cat = classify(inst[n])
        recog[n] = dict(kind=kind, cat=cat)
    t.log(action="recognise", items={n: v["kind"] + "/" + v["cat"] for n, v in recog.items()},
          plates={c: v["color"] for c, v in plates.items()})
    t.caption("识别：" + "，".join(f"{OBJ_CN[v['kind']]}→{CAT_CN[v['cat']]}" for v in recog.values()))
    t.r.wait(2.0)
    # placement offsets on a plate (two recyclables share the blue plate)
    # two recyclables share the blue plate: bottle on the far half, card box across the near half
    offs = {"bottle": np.array([0.035, 0.0]), "card_box": np.array([-0.031, 0.0])}
    order = sorted(ITEMS, key=lambda n: -abs(inst[n]["center"][1]))   # outer items first
    placed = []
    for n in order:
        _, cur = t.observe([n])
        i = cur[n]
        kind, cat = recog[n]["kind"], recog[n]["cat"]
        plate = plates[cat]
        side = "left" if i["center"][1] > 0 else "right"
        arm = "左臂" if side == "left" else "右臂"
        pc = PLATE_CN[plate["color"]]
        if kind == "bottle":
            yaw, gz, ow = 0.0, i["top"] - 0.022, 0.075
        elif kind == "battery":
            yaw, gz, ow = i["yaw_major"] + np.pi / 2, T + 0.017, 0.065
        else:
            yaw, gz, ow = i["yaw_major"] + np.pi / 2, T + 0.015, OPEN
        t.caption(f"M3 {arm}对准{OBJ_CN[kind]}（{CAT_CN[cat]}）")
        g = "G2" if kind == "battery" else "G1"
        ok = t.pick(side, n, i["center"], yaw, gz, open_w=ow)
        tries = 0
        while not ok and tries < 2:
            tries += 1
            t.caption("夹持未确认，重新识别后再抓")
            t.release(side)
            _, cur = t.observe([n]); i = cur[n]
            ok = t.pick(side, n, i["center"], yaw, gz, open_w=ow)
        t.caption(f"{g} 抓取{OBJ_CN[kind]}，移向{pc}盘子")
        p, _ = t.r.tcp_pose(side)
        t.lift(side, max(T + 0.21 - p[2], 0.04))       # carry above the 14.5 cm bottle
        target = plate["center"][:2] + offs.get(kind, 0)
        p, _ = t.r.tcp_pose(side)
        if kind in ("card_box", "tissue"):          # turn flat items so the long side lies along y
            from qx.robot import rot_topdown
            t.carry(side, target, p[2], R=t.r.best_R(side, [target[0], target[1], p[2]], rot_topdown(0.0)))
        else:
            t.carry(side, target, p[2])
        t.caption(f"F1 下降至{pc}盘面，接触即停")
        p, _ = t.r.tcp_pose(side)
        bottom = p[2] - (gz - T)                                  # held object's bottom height
        t.lower_until_contact(side, t.m.body(n).id, z_min=T + 0.005, fast_to=p[2] - (bottom - T) + 0.03)
        t.caption(f"P2 松开：{OBJ_CN[kind]}放入{pc}盘子（{CAT_CN[cat]}）")
        t.release(side, open_w=min(ow, 0.075), dz=0.10)
        placed.append(n)
        t.go_home([side], 1.2)
    t.caption("复检：桌面物品已全部分类")
    t.r.wait(1.5)
    truth = {"bottle": "plate_blue", "card_box": "plate_blue", "battery": "plate_red", "tissue": "plate_yellow"}
    res, ok_all = {}, True
    for n, pl in truth.items():
        p = t.d.xpos[t.m.body(n).id]; c = t.d.xpos[t.m.body(pl).id]
        on = np.linalg.norm(p[:2] - c[:2]) < 0.085
        others = [q for q in PLATES if q != pl and np.linalg.norm(p[:2] - t.d.xpos[t.m.body(q).id][:2]) < 0.085]
        upright = True
        if n == "bottle":
            zax = t.d.xmat[t.m.body(n).id].reshape(3, 3)[:, 2]
            upright = bool(zax[2] > 0.95)
        res[n] = dict(expected=pl, pos=np.round(p, 3).tolist(), on_correct_plate=bool(on and not others),
                      upright=upright)
        ok_all &= bool(on and not others) and upright
    rep = dict(task="D2", recognised={n: v["kind"] + "/" + v["cat"] for n, v in recog.items()},
               objects=res, success=ok_all, sim_time=round(t.d.time, 1), events=t.events)
    t.caption("完成：4 件垃圾全部放入正确颜色的盘子" if ok_all else "未完成")
    t.r.wait(1.0)
    t.save(out)
    _T["saved"] = True
    return rep


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "videos/D2_waste_sorting.mp4"
    rep = run(out)
    json.dump(rep, open(out.replace(".mp4", ".json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k != "events"}, ensure_ascii=False, indent=1))

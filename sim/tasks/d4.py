"""D4 掀开毛巾取物收纳 — both arms lift the towel off the items, then the items go into the brown box."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from qx import scene as S, vision as V
from qx.task import Task, T, OPEN
from qx.robot import rot_topdown
from qx.cloth import ClothHands, equality_xml

ITEMS = {"tape_red": (0.53, 0.10, 0.0), "battery": (0.53, 0.025, 0.05),
         "tissue": (0.53, -0.05, 0.08), "card_box": (0.53, -0.125, -0.05)}
CN = {"battery": "电池", "tissue": "小包纸巾", "tape_red": "红色胶带", "card_box": "纸牌盒"}
BOX = (0.50, -0.36)
NEAR = 0.38                     # towel near edge (x)
SLOTS = {"tape_red": ((BOX[0] - 0.055, BOX[1]), 0.0), "card_box": ((BOX[0] + 0.065, BOX[1] + 0.028), np.pi / 2),
         "tissue": ((BOX[0] + 0.065, BOX[1] - 0.042), np.pi / 2), "battery": ((BOX[0] - 0.055, BOX[1]), np.pi / 2)}


def build():
    objs = (S.battery(ITEMS["battery"][:2], yaw=ITEMS["battery"][2]) + S.tissue(ITEMS["tissue"][:2], yaw=ITEMS["tissue"][2])
            + S.tape("tape_red", ITEMS["tape_red"][:2]) + S.card_box(ITEMS["card_box"][:2], yaw=ITEMS["card_box"][2])
            + S.storage_box(BOX))
    tw, (nx, ny) = S.towel("towel_white", (NEAR + 0.36, 0.0), dims=(0.72, 0.34), z=0.05)
    return objs + tw, (nx, ny)


def run(out):
    try:
        return _run(out)
    finally:
        if _T.get("t") is not None and not _T.get("saved"):
            _T["t"].save(out.replace(".mp4", "_partial.mp4"))


_T = {}


def _run(out):
    objs, (nx, ny) = build()
    t = Task(objs, "D4 掀开毛巾取物收纳 | 头部相机第一视角", extra_top=equality_xml(any_vertex="towel_white_0"),
             settle=2.5)
    _T["t"] = t
    ch = ClothHands(t, {"towel_white": (nx, ny)})
    t.caption("M1 观察位：识别毛巾覆盖区域与毛巾近侧两角、收纳盒")
    t.r.wait(1.0)
    obs, inst = t.observe(["box"])
    V_ = ch.verts("towel_white")
    cL, cR = V_[ch.vid("towel_white", 0, ny - 1)].copy(), V_[ch.vid("towel_white", 0, 0)].copy()
    t.log(action="corners", left=np.round(cL, 3).tolist(), right=np.round(cR, 3).tolist())
    # ---- uncover --------------------------------------------------------------------------
    t.caption("M3 双臂对准毛巾近侧两个角")
    RL, RR = rot_topdown(0.0), rot_topdown(0.0)
    t.r.move({"left": (cL + [0.0, -0.01, 0.10], RL), "right": (cR + [0.0, 0.01, 0.10], RR)}, 1.6)
    t.caption("F1 双臂下探至桌面，接触即停，夹住布角")
    t.r.move({"left": (np.array([cL[0], cL[1] - 0.01, T + 0.013]), RL),
              "right": (np.array([cR[0], cR[1] + 0.01, T + 0.013]), RR)}, 1.0)
    t.r.grip("left", 0.0, 0.3); t.r.grip("right", 0.0, 0.3)
    nl, nr = ch.attach("left", "towel_white"), ch.attach("right", "towel_white")
    t.log(action="cloth_grasp", left=nl, right=nr)
    t.caption("D1 双臂提起布角，向上并朝远侧掀起毛巾（先竖直提起，避免拖动下方物品）")
    pl, _ = t.r.tcp_pose("left"); pr, _ = t.r.tcp_pose("right")
    yl, yr = pl[1], pr[1]
    def both(x, z, tilt, dur):
        R = rot_topdown(0.0, np.radians(tilt), (1, 0))
        t.r.move({"left": (np.array([x, yl, T + z]), R), "right": (np.array([x, yr, T + z]), R)}, dur)
    both(0.42, 0.20, 0, 1.6)
    both(0.50, 0.36, 15, 1.6)
    both(0.58, 0.45, 25, 1.4)
    t.caption("C1 双臂同持毛巾，越过物品移至桌面远侧空白区域")
    both(0.72, 0.45, 40, 1.6)
    both(0.82, 0.25, 50, 1.6)
    t.caption("P2 下放并松开毛巾")
    both(0.83, 0.06, 50, 1.4)
    ch.detach("left"); ch.detach("right")
    t.r.grip("left", OPEN, 0.3); t.r.grip("right", OPEN, 0.3)
    pl, Rl = t.r.tcp_pose("left"); pr, Rr = t.r.tcp_pose("right")
    t.r.move({"left": (pl + [-0.06, 0, 0.12], Rl), "right": (pr + [-0.06, 0, 0.12], Rr)}, 1.0)
    t.go_home(duration=1.5)
    # check: no towel vertex still lies over an item
    V_ = ch.verts("towel_white")
    covered = []
    for n in ITEMS:
        p = t.d.xpos[t.m.body(n).id]
        over = np.sum((np.linalg.norm(V_[:, :2] - p[:2], axis=1) < 0.04) & (V_[:, 2] > T + 0.005))
        if over:
            covered.append(n)
    t.log(action="uncover_check", still_covered=covered)
    # ---- items into the box ---------------------------------------------------------------
    t.caption("识别露出的物品：" + "、".join(CN[n] for n in ITEMS))
    t.r.wait(1.0)
    placed = []
    for n in ["tape_red", "battery", "tissue", "card_box"]:       # outside-in: open fingers never hit a neighbour
        obs, cur = t.observe([n])
        i = cur[n]
        if n == "tape_red":
            yaw, gz, ow, g = 0.0, T + 0.016, OPEN, "G1"
        elif n == "battery":
            yaw, gz, ow, g = i["yaw_major"] + np.pi / 2, T + 0.017, 0.05, "G2"
        elif n == "tissue":
            yaw, gz, ow, g = i["yaw_major"] + np.pi / 2, T + 0.015, 0.07, "G1"
        else:
            yaw, gz, ow, g = i["yaw_major"] + np.pi / 2, T + 0.015, 0.085, "G1"
        t.caption(f"M3 右臂对准{CN[n]}")
        ok = t.pick("right", n, i["center"], yaw, gz, open_w=ow)
        if not ok:
            t.caption("未夹稳，重新识别后再抓")
            t.release("right"); obs, cur = t.observe([n]); i = cur[n]
            ok = t.pick("right", n, i["center"], yaw, gz, open_w=ow)
        t.caption(f"{g} 抓取{CN[n]}，M2 抬起越过盒壁")
        p, _ = t.r.tcp_pose("right")
        t.lift("right", T + 0.17 - p[2])
        (sx, sy), syaw = SLOTS[n]
        p, _ = t.r.tcp_pose("right")
        t.carry("right", (sx, sy), p[2], R=t.r.best_R("right", [sx, sy, p[2]], rot_topdown(syaw)))
        t.caption(f"P2 下降放入收纳盒，松开{CN[n]}")
        t.lower_until_contact("right", t.m.body(n).id, z_min=T + 0.008, fast_to=T + 0.06 + (gz - T))
        t.release("right", open_w=ow, dz=0.12)
        placed.append(n)
    t.go_home(["right"], 1.4)
    t.caption("复检：物品已全部放入收纳盒，毛巾不再覆盖物品")
    t.r.wait(1.5)
    bx = t.d.xpos[t.m.body("box").id]
    res = {}
    for n in ITEMS:
        p = t.d.xpos[t.m.body(n).id]
        res[n] = dict(pos=np.round(p, 3).tolist(),
                      in_box=bool(abs(p[0] - bx[0]) < 0.121 and abs(p[1] - bx[1]) < 0.086 and p[2] < T + 0.075))
    V_ = ch.verts("towel_white")
    towel_on_box = int(np.sum((np.abs(V_[:, 0] - bx[0]) < 0.125) & (np.abs(V_[:, 1] - bx[1]) < 0.09)))
    rep = dict(task="D4", uncovered=not covered, still_covered_after_uncover=covered, objects=res,
               towel_vertices_over_box=towel_on_box,
               success=bool(not covered and all(v["in_box"] for v in res.values()) and towel_on_box == 0),
               sim_time=round(t.d.time, 1), events=t.events)
    t.caption("完成：毛巾已掀开，4 件物品全部放入收纳盒" if rep["success"] else "未完成")
    t.r.wait(1.0)
    t.save(out)
    _T["saved"] = True
    return rep


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "videos/D4_uncover_and_store.mp4"
    rep = run(out)
    json.dump(rep, open(out.replace(".mp4", ".json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k != "events"}, ensure_ascii=False, indent=1))

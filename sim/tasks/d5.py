"""D5 按色序折叠毛巾并收纳 — read the card; for each towel: spread it flat, fold twice, put it in the box."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from qx import vision as V
from qx.task import Task, T, OPEN
from qx.cloth import ClothHands
import d5_scene as D

CN = {"towel_white": "白色", "towel_pink": "粉色"}
OTHER = {"left": "right", "right": "left"}
NEAR, FAR, HALF = 0.35, 0.68, 0.34          # spread zone: x NEAR..FAR, hands at y = +-HALF


def run(out):
    try:
        return _run(out)
    finally:
        if _T.get("t") is not None and not _T.get("saved"):
            _T["t"].save(out.replace(".mp4", "_partial.mp4"))


_T = {}


def _run(out):
    objs, world, top, dims = D.build()
    t = Task(objs, "D5 按色序折叠毛巾并收纳 | 头部相机第一视角", extra_world=world, extra_top=top,
             presim=D.crumple, settle=0.5)
    _T["t"] = t
    ch = ClothHands(t, dims)
    r = t.r

    def go(targets, dur, yaw=0.0):
        r.move({s: (np.asarray(p, float), r.pose_for(s, p, yaw)) for s, p in targets.items()}, dur, sym=False)

    def grab_ids(side, name, ids, p, yaw=0.0):
        p = np.asarray(p, float)
        go({side: p + [0, 0, 0.08]}, 1.3, yaw)
        go({side: p}, 0.8, yaw)
        r.grip(side, 0.0, 0.3)
        return ch.attach_ids(side, name, ids)

    def let_go(side, up=0.08):
        ch.detach(side)
        r.grip(side, OPEN, 0.3)
        p, R = r.tcp_pose(side)
        r.move({side: (p + [0, 0, up], R)}, 0.7, sym=False, strict=False)

    t.caption("M1 观察位：识别提示纸色条顺序、两条毛巾与收纳盒")
    r.wait(1.0)
    obs = t.cam.capture(t.d)
    towels = V.flex_instances(t.m, obs, list(dims))
    bars = V.read_card(t.m, obs)
    order, _ = V.match_colors(bars, towels)
    t.log(action="read_card", bars=[V.color_name(b) for b in bars], order=order)
    t.caption("操作顺序：" + " → ".join(CN[n] + "毛巾" for n in order))
    r.wait(1.5)
    _, inst = t.observe(["box"])
    box_c = inst["box"]["center"]
    results = {}
    if os.environ.get("D5_ONLY_FIRST"):
        order_run = order[:1]
    else:
        order_run = order
    for k, name in enumerate(order_run):
        nx, ny = dims[name]
        cn = CN[name]
        Vv = ch.verts(name)
        side = "left" if Vv[:, 1].mean() > 0 else "right"
        oth = OTHER[side]
        # ---- 1. find a corner: the highest reachable corner of the heap ---------------------
        # choose the corner the heap-side arm can reach whose partner (same long edge) lies closest to the
        # middle of the table, so the other arm can reach it after the first corner is lifted
        def reachable(s, p):
            try:
                r.pose_for(s, p); return True
            except RuntimeError:
                return False
        cands = [c for c in ch.corners(name).values()
                 if reachable(side, [Vv[c, 0], Vv[c, 1], max(Vv[c, 2], T + 0.012)])]
        direct = [c for c in cands if reachable(oth, [Vv[ch.pair(name, c), 0], Vv[ch.pair(name, c), 1],
                                                     max(Vv[ch.pair(name, c), 2], T + 0.012)])]
        c1 = min(direct or cands, key=lambda c: np.linalg.norm(Vv[ch.pair(name, c), :2] - [0.55, 0.0]) - 0.5 * Vv[c, 2])
        c2 = ch.pair(name, c1)
        p1 = Vv[c1].copy()
        t.caption(f"第{k + 1}条（{cn}）：M3 从揉皱毛巾中找到布角，{'左' if side == 'left' else '右'}臂对准")
        t.caption(f"第{k + 1}条（{cn}）：F1 下探接触后夹住布角")
        grab_ids(side, name, [c1] + ch.neighbours(name, c1)[1:3], [p1[0], p1[1], max(p1[2], T + 0.012)])
        t.caption(f"第{k + 1}条（{cn}）：提起布角，使毛巾悬垂")
        sgn = 1 if side == "left" else -1
        holds = [np.array([0.55, 0.06 * sgn, T + 0.45]), np.array([0.50, -0.06 * sgn, T + 0.42]),
                 np.array([0.45, -0.12 * sgn, T + 0.38]), np.array([0.42, -0.20 * sgn, T + 0.38]),
                 np.array([0.40, -0.25 * sgn, T + 0.33])]
        go({side: holds[0] + [0.05, 0, -0.1]}, 1.6)
        go({side: holds[0]}, 1.2)
        r.wait(1.2)
        # ---- 2. the other corner of the same long edge, picked by the other arm -------------
        swapped = False
        for hold in holds[1:3] + [None]:
            p2 = ch.verts(name)[c2].copy()
            p2c = np.array([p2[0], p2[1], max(p2[2], T + 0.012)])
            if reachable(oth, p2c) and reachable(oth, p2c + [0, 0, 0.08]):
                break
            if hold is None:
                # re-grasp: put the first corner down in the middle (reachable by the other arm), take the second
                # corner with the same arm, then the other arm picks up the first corner
                if not (reachable(side, p2c) and reachable(side, p2c + [0, 0, 0.08])):
                    raise RuntimeError(f"partner corner unreachable at {np.round(p2, 3)}")
                t.caption(f"第{k + 1}条（{cn}）：另一个角在本侧，先把已夹的角放到中间，再换手")
                mid_p = np.array([0.50, -0.08 * sgn, T + 0.03])
                go({side: mid_p + [0, 0, 0.10]}, 1.6)
                go({side: mid_p}, 1.0)
                let_go(side, 0.08)
                p2 = ch.verts(name)[c2].copy()
                p2c = np.array([p2[0], p2[1], max(p2[2], T + 0.012)])
                t.caption(f"第{k + 1}条（{cn}）：夹住同一长边的另一个角")
                grab_ids(side, name, [c2] + ch.neighbours(name, c2)[1:3], p2c)
                go({side: [0.55, 0.15 * sgn, T + 0.35]}, 1.4)
                p1n = ch.verts(name)[c1].copy()
                t.caption(f"第{k + 1}条（{cn}）：另一侧臂接住放在中间的布角")
                grab_ids(oth, name, [c1] + ch.neighbours(name, c1)[1:3], [p1n[0], p1n[1], max(p1n[2], T + 0.012)])
                swapped = True
                break
            t.caption(f"第{k + 1}条（{cn}）：调整提起位置，使另一个角进入可达范围")
            go({side: hold}, 1.4)
            r.wait(1.0)
        if not swapped:
            t.caption(f"第{k + 1}条（{cn}）：另一侧臂找到同一长边的另一个角并夹住")
            grab_ids(oth, name, [c2] + ch.neighbours(name, c2)[1:3], p2c)
        t.log(action="corners", towel=name, c1=int(c1), c2=int(c2), p1=np.round(p1, 3).tolist(), p2=np.round(p2, 3).tolist())
        # ---- 3. spread: lift, pull apart, lay flat from far to near --------------------------
        t.caption(f"第{k + 1}条（{cn}）：C1 双臂提起毛巾并向两侧拉开，使其悬垂展开")
        ys = {side: HALF if side == "left" else -HALF, oth: HALF if oth == "left" else -HALF}
        go({side: [0.56, ys[side] * 0.6, T + 0.42], oth: [0.56, ys[oth] * 0.6, T + 0.42]}, 1.6)
        go({s: [0.58, ys[s], T + 0.40] for s in ys}, 1.4)
        r.wait(0.8)
        go({s: [FAR, ys[s], T + 0.38] for s in ys}, 1.4)
        t.caption(f"第{k + 1}条（{cn}）：D3 铺平：边下降边向机器人方向平移")
        go({s: [0.52, ys[s], T + 0.16] for s in ys}, 1.6)
        go({s: [NEAR, ys[s], T + 0.02] for s in ys}, 1.6)
        r.wait(0.8)
        Vv = ch.verts(name)
        if np.ptp(Vv[:, 0]) * np.ptp(Vv[:, 1]) < 0.8 * 0.34 * 0.72:          # not flat enough: lift and lay again
            t.caption(f"第{k + 1}条（{cn}）：铺平不充分，重新提起抖开后再铺")
            go({s: [0.58, ys[s], T + 0.42] for s in ys}, 1.6)
            go({s: [0.58, ys[s] * 0.85, T + 0.36] for s in ys}, 0.5)
            go({s: [0.58, ys[s], T + 0.42] for s in ys}, 0.5)
            r.wait(0.8)
            go({s: [FAR, ys[s], T + 0.38] for s in ys}, 1.2)
            go({s: [0.52, ys[s], T + 0.16] for s in ys}, 1.6)
            go({s: [NEAR, ys[s], T + 0.02] for s in ys}, 1.6)
            r.wait(0.8)
            Vv = ch.verts(name)
        flat_area = np.ptp(Vv[:, 0]) * np.ptp(Vv[:, 1])
        t.log(action="spread", towel=name, extent=[round(float(np.ptp(Vv[:, 0])), 3), round(float(np.ptp(Vv[:, 1])), 3)],
              area_ratio=round(float(flat_area / (0.34 * 0.72)), 2))
        # ---- 4. fold 1: near corners onto far corners ----------------------------------------
        t.caption(f"第{k + 1}条（{cn}）：D3 第一次对折：近侧两角放到远侧两角上")
        go({s: [0.55, ys[s], T + 0.20] for s in ys}, 1.5)
        go({s: [FAR - 0.01, ys[s], T + 0.03] for s in ys}, 1.4)
        let_go("left"); let_go("right")
        r.wait(0.6)
        # ---- 5. fold 2: left end over the right end (hand-over in the middle) ----------------
        Vv = ch.verts(name)
        G = Vv.reshape(nx, ny, 3)
        iy_end = 0 if G[:, 0, 1].mean() > G[:, -1, 1].mean() else ny - 1      # the end lying on the left (+y)
        xm = float(np.median(G[:, iy_end, 0]))
        ymax = float(G[:, iy_end, 1].mean())
        # both layers of the folded strip: near half (ix < nx/2, now on top) and far half (bottom)
        top_l = sorted(range(0, nx // 2), key=lambda ix: abs(G[ix, iy_end, 0] - xm))[:4]
        bot_l = sorted(range(nx // 2 + 1, nx), key=lambda ix: abs(G[ix, iy_end, 0] - xm))[:4]
        ends = [ix * ny + iy_end for ix in top_l + bot_l]
        iy_other = ny - 1 - iy_end
        y_right = float(G[:, iy_other, 1].mean())
        t.caption(f"第{k + 1}条（{cn}）：D3 第二次对折：左臂夹住左端（两层），向右翻折至中部")
        grab_ids("left", name, ends, [xm, ymax - 0.015, T + 0.014])
        go({"left": [xm, ymax - 0.03, T + 0.12]}, 0.9)                      # lift the end ...
        go({"left": [xm, 0.5 * (ymax + 0.03), T + 0.22]}, 1.3)               # ... arc over ...
        go({"left": [xm, 0.03, T + 0.03]}, 1.4)                              # ... and lay it in the middle
        let_go("left", 0.12)
        go({"left": [0.45, 0.30, T + 0.25]}, 1.2)
        t.caption(f"第{k + 1}条（{cn}）：右臂在中部重新夹住该端（两层），继续翻折至右端")
        pe = ch.verts(name)[ends].mean(0)
        grab_ids("right", name, ends, [pe[0], pe[1], T + 0.016])
        go({"right": [xm, pe[1] - 0.05, T + 0.16]}, 1.0)
        go({"right": [xm, 0.5 * (pe[1] + y_right), T + 0.20]}, 1.2)
        go({"right": [xm, y_right + 0.02, T + 0.03]}, 1.4)
        let_go("right")
        r.wait(0.8)
        Vv = ch.verts(name)
        folded = [round(float(np.ptp(Vv[:, 0])), 3), round(float(np.ptp(Vv[:, 1])), 3)]
        t.log(action="folded", towel=name, extent_xy=folded)
        # ---- 6. both arms lift the folded towel into the box --------------------------------
        t.caption(f"第{k + 1}条（{cn}）：C1 双臂夹住折好的毛巾两侧提起")
        G = Vv.reshape(nx, ny, 3)
        # after fold 2 the right (-y) end holds both towel ends (4 layers); the left end is the fold line
        mid = ny // 2
        def layer_ids(iys, k_each):
            ids = []
            for iy in iys:
                xm_ = float(np.median(G[:, iy, 0]))
                for half in (range(0, nx // 2), range(nx // 2 + 1, nx)):
                    ids += [ix * ny + iy for ix in sorted(half, key=lambda ix: abs(G[ix, iy, 0] - xm_))[:k_each]]
            return ids
        right_ids = layer_ids([0, ny - 1], 2)
        left_ids = layer_ids([mid - 1, mid], 2)
        pr_ = Vv[right_ids].mean(0); pl_ = Vv[left_ids].mean(0)
        xc = 0.5 * (pr_[0] + pl_[0])
        for s, pp, ids in (("left", pl_, left_ids), ("right", pr_, right_ids)):
            p = np.array([pp[0], pp[1], T + 0.014])
            go({s: p + [0, 0, 0.10]}, 1.2)
            go({s: p}, 0.6)
            r.grip(s, 0.0, 0.25)
            ch.attach_ids(s, name, ids)
        t.log(action="lift_folded", held_left=len(ch.held["left"]), held_right=len(ch.held["right"]))
        pl0, _ = r.tcp_pose("left"); pr0, _ = r.tcp_pose("right")
        go({"left": [pl0[0], pl0[1], T + 0.42], "right": [pr0[0], pr0[1], T + 0.42]}, 1.6)
        t.caption(f"第{k + 1}条（{cn}）：M2 抬高越过盒壁，移到收纳盒上方")
        go({"left": [0.75, box_c[1] + 0.07, T + 0.40], "right": [0.75, box_c[1] - 0.07, T + 0.40]}, 1.6)
        go({"left": [box_c[0], box_c[1] + 0.07, T + 0.33], "right": [box_c[0], box_c[1] - 0.07, T + 0.33]}, 1.2)
        t.caption(f"第{k + 1}条（{cn}）：P2 下降并松开，毛巾放入收纳盒")
        go({"left": [box_c[0], box_c[1] + 0.06, T + 0.05 + 0.02 * k], "right": [box_c[0], box_c[1] - 0.06, T + 0.05 + 0.02 * k]}, 2.2)
        r.wait(0.5)
        let_go("left", 0.15); let_go("right", 0.15)
        r.wait(1.0)
        t.go_home(duration=1.6)
        Vv = ch.verts(name)
        bx = t.d.xpos[t.m.body("box").id]
        inside = np.mean((np.abs(Vv[:, 0] - bx[0]) < 0.088) & (np.abs(Vv[:, 1] - bx[1]) < 0.124) & (Vv[:, 2] < T + 0.12))
        results[name] = dict(folded_extent_xy=folded, frac_vertices_in_box=round(float(inside), 3))
        t.log(action="in_box", towel=name, frac=round(float(inside), 3))
    t.caption("复检：两条毛巾均已折好放入收纳盒，机械臂复位")
    r.wait(1.5)
    bx = t.d.xpos[t.m.body("box").id]
    Rb = t.d.xmat[t.m.body("box").id].reshape(3, 3)
    for name in results:
        Vv = ch.verts(name)
        loc = (Vv - bx) @ Rb                                 # box frame: x = long side (25 cm), y = short side (18 cm)
        foot = (np.abs(loc[:, 0]) < 0.125 + 0.01) & (np.abs(loc[:, 1]) < 0.09 + 0.01) & (loc[:, 2] < 0.30)
        results[name]["frac_vertices_in_box_footprint"] = round(float(np.mean(foot)), 3)
        results[name]["frac_vertices_below_rim"] = round(float(np.mean(foot & (loc[:, 2] < 0.075))), 3)
    np.savez(out.replace(".mp4", "_final_cloth.npz"), **{n: ch.verts(n) for n in results}, box=bx)
    truth = ["towel_white", "towel_pink"]
    ok = order == truth and all(v["frac_vertices_in_box_footprint"] >= 0.85 for v in results.values())
    rep = dict(task="D5", card_read=order, card_truth=truth, towels=results, success=bool(ok),
               sim_time=round(t.d.time, 1), events=t.events)
    t.caption("完成：两条毛巾按色序铺平、对折两次并放入收纳盒" if ok else "未完成")
    r.wait(1.0)
    t.save(out)
    _T["saved"] = True
    return rep


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "videos/D5_towel_folding.mp4"
    rep = run(out)
    json.dump(rep, open(out.replace(".mp4", ".json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k != "events"}, ensure_ascii=False, indent=1))

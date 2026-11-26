"""D5 submission scene: read the card, fold each flat towel once, then box it."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np

from qx import scene as S, vision as V
from qx.cloth import ClothHands, equality_xml
from qx.task import OPEN, T, Task

CN = {"towel_white": "白色", "towel_pink": "粉色"}
TOWELS = {"towel_white": (0.48, 0.0), "towel_pink": (0.84, 0.0)}
BOX = (0.55, 0.50)
CARD = (0.60, -0.48)
SIDES = ("right", "left")


def run(out):
    objs = S.storage_box(BOX, yaw=np.pi / 2) + S.color_card("towel", CARD)
    dims = {}
    for name, xy in TOWELS.items():
        cloth, dims[name] = S.towel(name, xy, spacing=0.036, radius=0.0025)
        objs += cloth
    t = Task(objs, "D5 按色序对折一次并入盒 | 头部相机第一视角",
             extra_top=equality_xml(any_vertex="towel_white_0"))
    r = t.r
    ch = ClothHands(t, dims)

    def go(positions, duration, yaw=0.0):
        targets = {s: (np.asarray(p, float), r.pose_for(s, p, yaw)) for s, p in positions.items()}
        r.move(targets, duration, sym=False)

    def grab(name, groups):
        vertices = ch.verts(name)
        targets = {s: vertices[ids].mean(axis=0) for s, ids in groups.items()}
        go({s: p + [0, 0, 0.07] for s, p in targets.items()}, 1.2)
        go({s: p + [0, 0, 0.006] for s, p in targets.items()}, 0.7)
        for side, ids in groups.items():
            r.grip(side, 0.0, 0.22)
            ch.attach_ids(side, name, ids)
        return {s: ch.pinch_point(s) for s in groups}

    def release(sides):
        for side in sides:
            ch.detach(side)
        for side in sides:
            r.grip(side, OPEN, 0.25)
        go({s: ch.pinch_point(s) + [0, 0, 0.08] for s in sides}, 0.8)

    def in_box(name):
        b = t.m.body("box").id
        loc = (ch.verts(name) - t.d.xpos[b]) @ t.d.xmat[b].reshape(3, 3)
        foot = (np.abs(loc[:, 0]) <= 0.123) & (np.abs(loc[:, 1]) <= 0.088)
        inside = foot & (loc[:, 2] <= 0.077) & (loc[:, 2] >= 0.0)
        return float(foot.mean()), float(inside.mean())

    order, results = [], {}
    failure = None
    try:
        t.caption("M1 读取色卡，从上到下决定毛巾顺序")
        r.wait(1)
        obs = t.cam.capture(t.d)
        bars = V.read_card(t.m, obs)
        order, _ = V.match_colors(bars, V.flex_instances(t.m, obs, list(dims)))
        t.log(action="read_card", bars=[V.color_name(c) for c in bars], order=order)
        if len(order) != len(TOWELS):
            raise RuntimeError(f"Could not identify both towels: {order}")
        t.caption("操作顺序：" + " → ".join(CN[n] + "毛巾" for n in order))
        r.wait(1)
        for name in order:
            cn = CN[name]
            nx, ny = dims[name]
            near = [1, ny - 2]
            far = [(nx - 1) * ny + i for i in near]
            groups = dict(zip(SIDES, [[i] for i in near]))
            t.caption(f"{cn}毛巾：双臂对准近侧两角")
            grips = grab(name, groups)
            if ch.verts(name)[:, 0].mean() > 0.70:
                t.caption(f"{cn}毛巾：将平铺毛巾移入可达区")
                go({s: p + [-0.36, 0, 0.008] for s, p in grips.items()}, 2.5)
                r.wait(0.55)
                grips = {s: ch.pinch_point(s) for s in SIDES}
            out_edge = dict(zip(SIDES, ch.verts(name)[far].copy()))
            t.caption(f"{cn}毛巾：D3 提起近侧边，向远侧对折一次")
            go({s: (grips[s] + out_edge[s]) / 2 + [0, 0, 0.16] for s in SIDES}, 1.4)
            go({s: p + [0, 0, 0.016] for s, p in out_edge.items()}, 1.5)
            release(SIDES)
            r.wait(0.8)
            folded = ch.verts(name).copy()
            distances = np.linalg.norm(folded[near] - folded[far], axis=1)
            results[name] = {"fold_actions": 1, "folded_extent_xy_m": np.round(np.ptp(folded[:, :2], axis=0), 3).tolist(),
                             "fold_corresponding_points_m": np.round(distances, 3).tolist()}
            t.log(action="fold_once", towel=name, extent_xy=results[name]["folded_extent_xy_m"])
            t.go_home(duration=1)

            t.caption(f"{cn}毛巾：夹住折好的两层，提向收纳盒")
            center_column = ny // 2 + 2
            inner = nx // 4
            ids = [inner * ny + center_column, (nx - 1 - inner) * ny + center_column]
            p = grab(name, {"left": ids})["left"]
            go({"left": p + [0, 0, 0.42]}, 1.6)
            bx = t.d.xpos[t.m.body("box").id].copy()
            go({"left": bx + [0, 0, 0.43]}, 1.7)
            t.caption(f"{cn}毛巾：P2 送入收纳盒并松爪")
            go({"left": bx + [0, 0, 0.13]}, 1.9)
            r.wait(0.4)
            release(("left",))
            t.go_home(duration=1)
            r.wait(0.55)
            foot, inside = in_box(name)
            t.log(action="released_into_box", towel=name, footprint_fraction=round(foot, 3),
                  in_box_fraction=round(inside, 3))
            if inside < 1.0 and name != order[-1]:
                raise RuntimeError(f"Cannot advance to the next towel before confirming {name} is in the box")
    except (RuntimeError, KeyError, ValueError, IndexError) as exc:
        failure = str(exc)
        t.log(action="execution_error", detail=failure)
        print(failure)

    r.wait(1.0)
    for name in results:
        foot, inside = in_box(name)
        results[name].update(box_footprint_fraction=round(foot, 3), in_box_fraction=round(inside, 3))
    truth = list(TOWELS)
    ok = (not failure and order == truth and list(results) == order
          and all(x["in_box_fraction"] == 1.0 for x in results.values()))
    t.caption("复核：检查松爪后毛巾的位置")
    r.wait(1.0)
    t.save(out)
    return dict(task="D5", card_read=order, card_truth=truth, towels=results, success=bool(ok),
                failure=failure, sim_time=round(t.d.time, 1), events=t.events)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "videos/D5_towel_folding.mp4"
    rep = run(out)
    with open(out.replace(".mp4", ".json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k != "events"}, ensure_ascii=False, indent=1))

"""Summarize paired real-WALL-X trials using simulator truth only for offline measurement."""
from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "agent"))
from rgbd_grasp import grasp_target, rotation


def jsonlines(path):
    with path.open() as fh:
        return [json.loads(line) for line in fh]


def object_key(target, frame):
    if target.endswith(" cube"):
        return "cube_" + target.split()[0]
    if target.endswith(" tape roll"):
        color = target.removesuffix(" tape roll")
        return "tape_" + {"earth-yellow": "dirty_yellow", "yellow": "dirty_yellow"}.get(color, color)
    if target.endswith("towel"):
        return "towel2" if target == "pink towel" and frame.get("towel2") else "towel"
    return {"drink bottle": "bottle", "card box": "card_box"}.get(target, target)


def contact(frame, key, tip):
    if key.startswith("towel"):
        nodes = np.asarray(frame.get(key) or [])
        if not nodes.size:
            return None
        return nodes[np.argmin(np.linalg.norm(nodes - tip, axis=1))]
    if key not in frame["objs"]:
        return None
    obj = np.asarray(frame["objs"][key])
    center = obj[:3].copy()
    if key.startswith("tape_"):
        basis = rotation(obj[3:])
        if basis is not None:
            local = basis.T @ (tip - center)
            norm = np.linalg.norm(local[:2])
            radial = local[:2] / norm if norm > 1e-6 else np.array([1., 0.])
            local[:2] = radial * np.clip(norm, 0.029, 0.045)
            half = 0.0125 if key == "tape_purple" else 0.010
            local[2] = np.clip(local[2], -half, half)
            center += basis @ local
    elif key == "bottle":
        basis = rotation(obj[3:])
        if basis is not None:
            center += basis[:, 2] * np.clip(basis[:, 2] @ (tip - center), 0.020, 0.130)
    return center


def height(frame, key, local_xy):
    if key.startswith("towel"):
        nodes = np.asarray(frame.get(key) or [])
        if not nodes.size:
            return float("nan")
        nearby = np.linalg.norm(nodes[:, :2] - local_xy, axis=1) < 0.050
        return float(np.max(nodes[nearby, 2])) if nearby.any() else float("nan")
    return frame["objs"][key][2]


def events(frames, mapping):
    active = {}
    result = []
    for i, f in enumerate(frames):
        move = mapping[i]
        for arm, gap in f["gap"].items():
            peak = active.get(arm, gap)
            active[arm] = max(gap, peak)
            if move is None or gap > 0.060 or peak - gap < 0.013:
                continue
            active[arm] = gap
            target = move["target"]
            key = object_key(target, f)
            if arm not in f["tips"]:
                continue
            tip = np.asarray(f["tips"][arm])
            point = contact(f, key, tip)
            if point is None:
                continue
            disp = tip - point
            hs = [height(ff, key, point[:2]) for ff in frames[i:i + 18]]
            possible_lift = [h - hs[0] for h in hs if np.isfinite(h)]
            # Pair the measured sampled close with the latest model command and report both.
            grip = (move.get(arm) or {}).get("last", [None] * 7)[6]
            result.append({"i": i, "secs": f["wall_elapsed_s"], "arm": arm, "target": target, "key": key,
                           "cmd": move["instruction"], "delta_cm": np.round(disp * 100, 1).tolist(),
                           "distance_cm": round(float(np.linalg.norm(disp) * 100), 1),
                           "gap_mm": round(1000 * gap, 1), "raw_last_grip": grip,
                           "lift_cm": round(max(possible_lift, default=0) * 100, 1)})
    return result


def read_trial(path):
    score = json.loads((path / "score.json").read_text())
    trial = jsonlines(path / "traj.jsonl")
    log = jsonlines(path / "wallx_log.jsonl")
    agent = jsonlines(path / "agent_log.jsonl")
    chunks = [x for x in log if x.get("event") == "chunk"]
    motion = score.get("motion_start_episode_s")
    stop = score.get("wall_stop_s")
    if motion is None or stop is None:
        raise ValueError("motion clock missing")
    t0 = score["t"] - stop - motion
    case = path.name.split("_", 1)[0]
    known = [{**x, "target": grasp_target(x["instruction"], case[:2])} for x in chunks]
    cut = [x["t"] for x in known]
    mapping = []
    for frame in trial:
        i = bisect_right(cut, t0 + frame["episode_elapsed_s"] + 0.020) - 1
        b = known[i] if i >= 0 else None
        mapping.append(b if b and b["target"] else None)
    close = events(trial, mapping)
    counts = Counter(x["event"] for x in agent if x["event"].startswith("rgbd_"))
    adjusted = [x for x in agent if x["event"] == "rgbd_pregrasp_adjusted"]
    finals = trial[-1]["objs"]
    steady = trial[min(7, len(trial) - 1)]["objs"]
    misplaced = {k: round(max(np.linalg.norm(np.asarray(ff["objs"][k][:3]) - steady[k][:3]) for ff in trial[7:]) * 100, 1)
                 for k in finals if k != "card" and len(trial) > 7}
    first_moved = next((
        {"secs": ff["wall_elapsed_s"], "object": key, "distance_cm": round(float(distance) * 100, 1)}
        for ff in trial[8:] for key in misplaced
        if (distance := np.linalg.norm(np.asarray(ff["objs"][key][:3]) - steady[key][:3])) > 0.02
    ), None)
    samples = {key: max((max(zz[2] for zz in ff[key]) for ff in trial if ff.get(key)), default=0.75)
               for key in ("towel", "towel2")}
    drops = [x for x in close if x["lift_cm"] >= 2.5]
    late_open = {}
    for arm in ("left", "right"):
        states = [x[arm] for x in chunks]
        late_open[arm] = {"measured_peak": max((x["state"][6] for x in states), default=None),
                          "tail_open": sum(x["first"][6] < .17 <= x["last"][6] for x in states),
                          "known_after_prefix": sum((x.get("first_open_row") or 0) >= 8 for x in states)}
    return {"dir": path.name, "score": score["total"], "max": score["max"],
            "items": score["items"], "done": score["done"], "seconds": score["wall_elapsed_s"],
            "chunks": len(chunks), "step_stride": sorted({b["step"] - a["step"] for a, b in zip(trial, trial[1:])}),
            "first": close[:1], "nearest": min(close, key=lambda x: x["distance_cm"], default=None),
            "later_lifts": drops[:4], "counts": dict(counts), "adjustment": adjusted[:2],
            "props_max_travel_cm": misplaced, "first_moved": first_moved,
            "towel_peak_m": samples, "late_open": late_open}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+", type=Path)
    args = parser.parse_args()
    for path in args.cases:
        print(json.dumps(read_trial(path), ensure_ascii=False))


if __name__ == "__main__":
    main()

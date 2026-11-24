"""Build a labelled image benchmark for the agent's step checker from the sim runs.

Sources (both are sim renders of the same scenes, so they are equally valid for judging images):
* real-WALLX agent runs: every step check saved frames/<n_req>_s<i>_<status>.jpg (left wrist | head | right wrist);
* oracle runs (mock WALLX): frames/<n_req>_s<i>_end.jpg at the end of every playbook step (mostly successes).
The sim recorded every object pose at every request (traj.jsonl); the scorer's geometric tests
(hook/shida_score.py) say whether the command was really achieved at that moment -> binary label "done".

  whole task text (vla / direct / hybrid / super) -> every score item met at that frame
  "pick up <obj>"                                 -> <obj> >= 3 cm above its start height
  ... <obj> into the box                          -> in_box(<obj>)
  ... <obj> onto the <colour> plate               -> on_plate(<obj>, plate_<colour>)  (cubes: first layer on the plate)
  stack / on top of the <colour> cube             -> <obj> sits on that cube (xy <= 1.6 cm, one cube higher)
  hand-over spot, return home, towel, stand upright -> skipped
usage (4090): python build_bench.py <out_dir> [case dir glob ...]
"""
import glob
import json
import math
import os
import re
import shutil
import sys

import numpy as np

sys.path.insert(0, "/home/chase/LZX/shida/hook")
import shida_score as sc         # noqa: E402
from shida_cases import CASES    # noqa: E402

CHECK = ("done", "in_progress", "failed", "progressing", "stuck", "disturbed")
COLOUR = {"red": ["red", "pink"], "pink": ["pink"], "black": ["black"], "purple": ["purple"], "orange": ["orange"], "green": ["green"],
          "blue": ["blue"], "yellow": ["yellow"], "dirty_yellow": ["dirty yellow", "dirty-yellow", "earth-yellow",
                                                                     "earth yellow", "ochre", "mustard"]}
PLAIN = {"card_box": ["playing-card box", "playing card box", "card box", "card-box"], "battery": ["battery"],
         "bottle": ["bottle"], "tissue": ["tissue"]}


def phrases(key, objs):
    t, _, col = key.partition("_")
    if key in PLAIN:
        return PLAIN[key]
    if t == "plate" and col in COLOUR:
        return [f"{c} plate" for c in ([col] if col == "red" else COLOUR[col])]
    if t in ("tape", "cube") and col in COLOUR:
        out = [f"{c} {t}" for c in COLOUR[col]]
        if t == "tape" and sum(k.startswith("tape_") for k in objs) == 1:
            out += ["tape"]                       # the only roll in the scene
        return out
    return []


def mentions(text, objs, prefix=None):
    """Objects mentioned in the text, ordered by first position."""
    low = text.lower()
    found = []
    for key in objs:
        if prefix and not key.startswith(prefix):
            continue
        pos = [low.find(p) for p in phrases(key, objs) if low.find(p) >= 0]
        if pos:
            found.append((min(pos), key))
    return [k for _, k in sorted(found)]


def label(case_id, F, k, instruction, task):
    if k >= len(F) or k < 0:
        return None, None
    fr = F[k]
    objs = fr["objs"]
    inst = re.sub(r"^(try again|try once more|again|attempt \d+):\s*", "", instruction.strip(), flags=re.I)
    low = inst.lower()
    if low == task.strip().lower():
        s = sc.score(CASES[case_id], F[:k + 1])
        return bool(s["total"] >= s["max"] - 1e-6), "task"
    if any(w in low for w in ("home position", "hand-over", "towel", "upright", "fold")):
        return None, None
    movable = [m for m in mentions(inst, objs) if not m.startswith("plate")]
    if not movable:
        return None, None
    obj = movable[0]
    z0 = sc._p(F[min(sc.SETTLE, len(F) - 1)], obj)[2]
    if low.startswith("pick up"):
        return bool(sc._p(fr, obj)[2] - z0 >= 0.03), "pick"
    if re.search(r"into the (brown )?(storage )?box", low):
        return bool(sc.in_box(fr, obj)), "box"
    if "on top of" in low or low.startswith("stack"):
        below = [m for m in movable[1:] if m.startswith("cube_")]
        if not below:
            return None, None
        p, q = sc._p(fr, obj), sc._p(fr, below[0])
        return bool(np.linalg.norm(p[:2] - q[:2]) <= 0.016 and abs(p[2] - q[2] - 0.025) <= 0.009), "stack"
    plates = [m for m in mentions(inst, objs, "plate_")]
    if "plate" in low and plates:
        if obj.startswith("cube_"):
            return bool(sc.layer_ok(fr, obj, 0, plate=plates[0])), "plate"
        return bool(sc.on_plate(fr, obj, plates[0])), "plate"
    return None, None


def samples_for(d):
    """(instruction, frame file, recorded status) for every check / step-end frame of one run."""
    log = [json.loads(l) for l in open(os.path.join(d, "agent_log.jsonl"))]
    task = next((x.get("task") for x in log if x.get("event") == "episode"), "")
    files = sorted(os.listdir(os.path.join(d, "frames")))
    plan = next((x for x in log if x.get("event") == "plan"), {})
    if plan.get("oracle"):
        if any(x.get("event") == "oracle_disturb" for x in log):
            return task, []
        steps = [s["instruction"] for s in plan.get("steps", [])]
        out = []
        for f in files:
            m = re.match(r"\d{4}_s(\d+)_end\.jpg$", f)
            if m and int(m.group(1)) < len(steps):
                out.append((steps[int(m.group(1))], f, "end"))
        return task or CASES[os.path.basename(d).split("_")[0]].get("task", ""), out
    verifies = [x for x in log if x.get("event") == "verify" and "status" in x]
    frames = [f for f in files if re.match(r"\d{4}_s\d+_(%s)\.jpg$" % "|".join(CHECK), f)]
    if len(frames) != len(verifies):
        print(f"skip {os.path.basename(d)}: {len(frames)} frames vs {len(verifies)} checks")
        return task, []
    return task, [(v["instruction"], f, v["status"]) for v, f in zip(verifies, frames) if f.endswith(f"_{v['status']}.jpg")]


def main():
    out = sys.argv[1]
    pats = sys.argv[2:] or ["/home/chase/LZX/shida/state/cases/*"]
    os.makedirs(os.path.join(out, "images"), exist_ok=True)
    n = 0
    with open(os.path.join(out, "samples.jsonl"), "w") as fo:
        for d in sorted(set(sum((glob.glob(p) for p in pats), []))):
            run = os.path.basename(d)
            case_id = run.split("_", 1)[0]
            if case_id not in CASES or not os.path.isdir(os.path.join(d, "frames")):
                continue
            try:
                F = [json.loads(l) for l in open(os.path.join(d, "traj.jsonl"))]
                task, items = samples_for(d)
            except (OSError, ValueError, KeyError) as exc:
                print(f"skip {run}: {exc!r}")
                continue
            source = "wallx" if os.path.exists(os.path.join(d, "wallx_log.jsonl")) else "oracle"
            for instruction, f, status in items:
                try:
                    lab, kind = label(case_id, F, int(f[:4]) - 1, instruction, task)
                except (KeyError, IndexError):
                    lab = None
                if lab is None:
                    continue
                sid = f"{run}_{f[:-4]}"
                shutil.copy(os.path.join(d, "frames", f), os.path.join(out, "images", sid + ".jpg"))
                fo.write(json.dumps({"id": sid, "run": run, "case": case_id, "source": source, "task": task,
                                     "instruction": instruction, "kind": kind, "label_done": lab,
                                     "recorded_status": status, "image": f"images/{sid}.jpg"}) + "\n")
                n += 1
    print("samples", n)


if __name__ == "__main__":
    main()

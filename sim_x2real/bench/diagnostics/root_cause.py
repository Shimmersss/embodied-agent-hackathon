"""Root cause of a failed run: what the agent sent, what WALLX did with each target, what the objects did.

usage (4090, in shida/state/cases): python root_cause.py <case folder> [...]
For every graspable object: closest fingertip distance, gripper closings within 6 cm of it, how far it was pushed
without being lifted, highest lift, where it ended. Then a cause per object:
  not_reached   fingertips never within 4 cm      -> WALLX did not get there (precision / did not try)
  missed        closings near it, never lifted    -> closed beside it
  pushed_away   moved > 5 cm without a lift       -> knocked by the approach
  dropped       lifted >= 3 cm, not where it should be at the end
  placed        scored
and the agent side: number of commands, longest command (words), rephrases / corrections.
"""
import json
import os
import sys

import numpy as np

GRASPABLE = ("tape", "cube", "battery", "bottle", "tissue")


def load_jsonl(p):
    out = []
    if os.path.exists(p):
        for line in open(p):
            try:
                out.append(json.loads(line))
            except Exception:
                pass
    return out


for d in sys.argv[1:]:
    F = load_jsonl(d + "/traj.jsonl")
    W = [x for x in load_jsonl(d + "/wallx_log.jsonl") if x.get("event") == "chunk"]
    A = load_jsonl(d + "/onsite/agent_log.jsonl") or load_jsonl(d + "/agent_log.jsonl")   # on-site runs: the harness's agent
    score = json.load(open(d + "/score.json")) if os.path.exists(d + "/score.json") else {}
    if not F:
        print("==", d, "no trajectory"); continue
    names = [n for n in F[0]["objs"] if n.split("_")[0] in GRASPABLE or n == "card_box"]
    print("== %s  score %s/%s" % (os.path.basename(d), score.get("total"), score.get("max")))
    sends = [x["instruction"] for x in A if x.get("event") == "send"]
    uniq = list(dict.fromkeys(sends))
    longest = max((len(s.split()) for s in uniq), default=0)
    ev = {e: sum(1 for x in A if x.get("event") == e) for e in ("rephrase", "corrective", "recover", "item_done", "reopen")}
    print("  agent: %d distinct commands, longest %d words, %s" % (len(uniq), longest, ev))
    for s in uniq[:6]:
        print("    >", s[:110])
    closings = []
    for k in range(1, min(len(W), len(F))):
        for arm in ("left", "right"):
            if arm in W[k] and arm in W[k - 1] and W[k - 1][arm]["state"][6] > 0.3 and W[k][arm]["state"][6] < 0.15:
                t = (F[k].get("tips") or {}).get(arm)
                if t is not None:
                    closings.append((k, np.asarray(t, float)))
    for n in names:
        p0 = np.asarray(F[min(3, len(F) - 1)]["objs"][n][:3])
        traj = np.array([f["objs"][n][:3] for f in F])
        lift = float(traj[:, 2].max() - p0[2])
        push = float(np.linalg.norm(traj[:, :2] - p0[:2], axis=1).max())
        tips = [np.linalg.norm(np.asarray(t) - np.asarray(f["objs"][n][:3])) for f in F for t in (f.get("tips") or {}).values()]
        near = min(tips) if tips else 9
        n_close = sum(1 for k, t in closings if np.linalg.norm(t - np.asarray(F[k]["objs"][n][:3])) < 0.06)
        end = traj[-1]
        in_target = False
        try:
            sys.path.insert(0, "/home/chase/LZX/shida/hook")
            import shida_score as sc
            in_target = ("box" in F[-1]["objs"] and sc.in_box(F[-1], n)) or any(
                sc.on_plate(F[-1], n, p) for p in F[-1]["objs"] if p.startswith("plate"))
        except Exception:
            pass
        if in_target:
            cause = "placed"
        elif lift >= 0.03:
            cause = "dropped / lifted"
        elif push > 0.05:
            cause = "pushed_away"
        elif n_close:
            cause = "missed"
        elif near > 0.04:
            cause = "not_reached"
        else:
            cause = "touched, no grasp"
        if end[2] < 0.70:
            cause += " (fell off the table)"
        print("  %-18s nearest %.1f cm | closings near %d | pushed %.1f cm | lifted %.1f cm | -> %s" % (
            n, near * 100, n_close, push * 100, lift * 100, cause))
    if "towel" in F[0]["objs"] or F[0].get("towel"):
        nodes0 = np.asarray(F[3].get("towel") or [], float).reshape(-1, 3)
        nodes1 = np.asarray(F[-1].get("towel") or [], float).reshape(-1, 3)
        if len(nodes0) and len(nodes1):
            print("  towel: max node lift %.1f cm, mean move %.1f cm" % (
                max(np.asarray(f.get("towel") or [[0, 0, 0]], float)[:, 2].max() for f in F) * 100 - nodes0[:, 2].max() * 100,
                float(np.linalg.norm(nodes1[:, :2] - nodes0[:, :2], axis=1).mean()) * 100))

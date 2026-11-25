"""Dropped after lifting: did the object slip out of a closed gripper (sim grasp physics) or did the gripper open
(the policy released it)? For every lift >= 3 cm: the frame it starts falling, the nearest arm's gripper opening
just before and at the fall, and the fingertip distance."""
import json
import sys

import numpy as np

for d in sys.argv[1:]:
    W = []
    for l in open(d + "/wallx_log.jsonl"):
        try: W.append(json.loads(l))
        except Exception: pass
    ch = [x for x in W if x.get("event") == "chunk"]
    F = [json.loads(l) for l in open(d + "/traj.jsonl")]
    names = [n for n in F[0]["objs"] if n.split("_")[0] in ("tape", "cube", "battery", "bottle", "tissue") or n == "card_box"]
    print("==", d)
    for n in names:
        z = np.array([f["objs"][n][2] for f in F]); z0 = z[3]
        k = 3
        while k < len(z) - 1:
            if z[k] - z0 >= 0.03:                                   # lifted: follow until it falls
                top = k
                while top + 1 < len(z) and z[top + 1] >= z[top] - 0.01:
                    top += 1
                if top + 1 >= len(z):
                    break
                fall = top + 1
                p = np.asarray(F[fall]["objs"][n][:3])
                arm, dist = min(((a, float(np.linalg.norm(np.asarray(t) - p))) for a, t in (F[top].get("tips") or {}).items()),
                                key=lambda x: x[1])
                g_before = ch[top][arm]["state"][6] if top < len(ch) else None
                g_fall = ch[fall][arm]["state"][6] if fall < len(ch) else None
                cmd = ch[top][arm]["last"][6] if top < len(ch) else None
                verdict = "SLIP (gripper still closed)" if g_fall is not None and g_fall < 0.2 else "RELEASED (gripper opened)"
                print("  %-12s lifted %.1f cm, falls at frame %d | %s gripper opening before %.2f at fall %.2f (commanded %.2f) | tip %.1f cm -> %s" % (
                    n, (z[top] - z0) * 100, fall, arm, g_before or -1, g_fall or -1, cmd if cmd is not None else -1, dist * 100, verdict))
                k = fall + 3
            else:
                k += 1

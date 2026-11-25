"""Why do grasps fail? Per run: arm tracking (WALLX's commanded end pose of chunk k vs the measured pose at request k+1),
how close the fingertips got to each object, gripper closings near objects, and what the object did."""
import json, sys
import numpy as np

d = sys.argv[1]
W = []
for l in open(d + "/wallx_log.jsonl"):
    try: W.append(json.loads(l))
    except Exception: pass
ch = [x for x in W if x.get("event") == "chunk"]
err = {"left": [], "right": []}
gerr = {"left": [], "right": []}
for a, b in zip(ch, ch[1:]):
    for arm in ("left", "right"):
        if arm in a and arm in b:
            cmd = np.asarray(a[arm]["last"], float); got = np.asarray(b[arm]["state"], float)
            err[arm].append(float(np.linalg.norm(cmd[:3] - got[:3])))
            gerr[arm].append(abs(float(cmd[6] - got[6])))
F = [json.loads(l) for l in open(d + "/traj.jsonl")]
objs = [n for n in F[0]["objs"] if n.split("_")[0] in ("tape", "cube", "battery", "bottle", "card", "tissue") and n != "card"]
print("==", d.split("/")[-1], "requests", len(ch))
for arm in ("left", "right"):
    e = np.array(err[arm]) * 100
    print("  %s arm tracking error cm: median %.1f  p90 %.1f  max %.1f | gripper error median %.2f" % (
        arm, np.median(e), np.percentile(e, 90), e.max(), np.median(gerr[arm])))
for n in objs:
    p0 = np.asarray(F[3]["objs"][n][:3]); best = (9, None, None)
    moved = max(float(np.linalg.norm(np.asarray(f["objs"][n][:2]) - p0[:2])) for f in F)
    lift = max(f["objs"][n][2] for f in F) - p0[2]
    for f in F:
        for arm, t in (f.get("tips") or {}).items():
            dist = float(np.linalg.norm(np.asarray(t) - np.asarray(f["objs"][n][:3])))
            if dist < best[0]:
                best = (dist, arm, f["i"])
    print("  %-18s closest fingertip %.1f cm (%s, frame %s) | pushed max %.1f cm | lifted max %.1f cm" % (
        n, best[0] * 100, best[1], best[2], moved * 100, lift * 100))

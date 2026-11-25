"""Reported EE position (what the bridge tells WALLX: HOME + sim offset, lift frame -> world) vs the actual fingertip
midpoint in the sim, per arm, per request. The fingertip sits ahead of the EE reference point, so a difference is
expected, but it should be the same for both arms; a left/right difference points to a wrong HOME."""
import json, sys
import numpy as np
from scipy.spatial.transform import Rotation as R
HOME = {"left": np.array([0.34902, 0.266, 0.181]), "right": np.array([0.34902, -0.266, 0.181])}
LIFT = np.array([-0.0389, 0.0, 0.3585 + 0.379])
d = sys.argv[1]
W = []
for l in open(d + "/wallx_log.jsonl"):
    try: W.append(json.loads(l))
    except Exception: pass
ch = [x for x in W if x.get("event") == "chunk"]
F = [json.loads(l) for l in open(d + "/traj.jsonl")]
out = {"left": [], "right": [], "left_local": [], "right_local": []}
for k in range(min(len(ch), len(F))):
    root = np.asarray(F[k]["root"][:3])
    for arm in ("left", "right"):
        if arm not in ch[k] or arm not in (F[k].get("tips") or {}):
            continue
        s = np.asarray(ch[k][arm]["state"], float)
        rep = root + LIFT + HOME[arm] + s[:3]
        diff = np.asarray(F[k]["tips"][arm]) - rep
        out[arm].append(diff)
        out[arm + "_local"].append(R.from_euler("xyz", s[3:6]).inv().apply(diff))   # in the EE's own frame
for arm in ("left", "right"):
    a = np.array(out[arm]) * 100; b = np.array(out[arm + "_local"]) * 100
    print("%s %-5s n=%d  tip - reported (world) median [%+.1f %+.1f %+.1f] cm, spread %.1f | in EE frame median [%+.1f %+.1f %+.1f] spread %.1f" % (
        d[:4], arm, len(a), *np.median(a, 0), np.median(np.linalg.norm(a - np.median(a, 0), axis=1)),
        *np.median(b, 0), np.median(np.linalg.norm(b - np.median(b, 0), axis=1))))

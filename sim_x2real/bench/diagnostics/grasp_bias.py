"""At every gripper closing (opening falls from > 0.3 to < 0.15 between requests), where was that arm's fingertip
relative to the nearest graspable object? A consistent offset = a systematic sim/real mismatch (camera, frame)."""
import json, sys
import numpy as np

rows = []
for d in sys.argv[1:]:
    W = []
    for l in open(d + "/wallx_log.jsonl"):
        try: W.append(json.loads(l))
        except Exception: pass
    ch = [x for x in W if x.get("event") == "chunk"]
    F = [json.loads(l) for l in open(d + "/traj.jsonl")]
    names = [n for n in F[0]["objs"] if n.split("_")[0] in ("tape", "cube", "battery", "bottle", "tissue") or n == "card_box"]
    for k in range(1, min(len(ch), len(F) - 1)):
        for arm in ("left", "right"):
            if arm not in ch[k] or arm not in ch[k - 1]:
                continue
            g0, g1 = ch[k - 1][arm]["state"][6], ch[k][arm]["state"][6]
            if g0 > 0.3 and g1 < 0.15:
                fr = F[k]
                t = np.asarray((fr.get("tips") or {}).get(arm, [np.nan] * 3), float)
                best = min(((np.linalg.norm(t - np.asarray(fr["objs"][n][:3])), n) for n in names), default=(None, None))
                if best[1] is None:
                    continue
                off = t - np.asarray(fr["objs"][best[1]][:3])
                rows.append((d.split("/")[-1][:4], arm, best[1], off))
print("closings", len(rows))

near = [r for r in rows if np.linalg.norm(r[3]) < 0.15]
print("closings within 15 cm of an object:", len(near))
for r in near:
    print("  near %s %-5s %-17s dx %+5.1f dy %+5.1f dz %+5.1f" % (r[0], r[1], r[2], *(r[3] * 100)))
rows = near
if rows:
    o = np.array([r[3] for r in rows]) * 100
    print("median offset cm: dx %+.1f dy %+.1f dz %+.1f | mean |d| %.1f" % (np.median(o[:, 0]), np.median(o[:, 1]), np.median(o[:, 2]), np.mean(np.linalg.norm(o, axis=1))))
    for arm in ("left", "right"):
        a = np.array([r[3] for r in rows if r[1] == arm]) * 100
        if len(a):
            print("  %s (%d): median dx %+.1f dy %+.1f dz %+.1f" % (arm, len(a), np.median(a[:, 0]), np.median(a[:, 1]), np.median(a[:, 2])))

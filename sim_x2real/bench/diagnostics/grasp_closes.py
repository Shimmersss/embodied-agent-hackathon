import json, glob, math, statistics as S
tags = ["r10", "v8struct-1", "g26s1", "g26d1", "v9-1", "v9-2", "v9-3", "v9grip5-1", "v9grip5-2", "v6struct-1", "v7agent-1"]
allev = []
for t in tags:
    for d in sorted(glob.glob("d[1-4]*_" + t)):
        fr = [json.loads(l) for l in open(d + "/traj.jsonl")]
        if not fr or "gap" not in fr[0]:
            continue
        o0 = fr[0]["objs"]
        mov = [k for k in o0 if not k.startswith(("plate", "box", "table", "towel", "storage", "mat", "card")) or k == "card_box"]
        for a in ("left", "right"):
            prev = None
            for f in fr:
                g = (f.get("gap") or {}).get(a)
                if g is None:
                    continue
                if prev is not None and prev > 0.03 and g < prev - 0.015:      # closing
                    tp = f["tips"][a]
                    best = min(((math.dist(tp[:2], f["objs"][k][:2]), k) for k in mov if k in f["objs"]), default=None)
                    if best:
                        k = best[1]; p = f["objs"][k]
                        # lift afterwards
                        j = f["i"]; z0 = p[2]
                        lift = max((ff["objs"][k][2] - z0 for ff in fr if j <= ff["i"] <= j + 30 and k in ff["objs"]), default=0)
                        allev.append((d, a, k, round((tp[0] - p[0]) * 100, 1), round((tp[1] - p[1]) * 100, 1),
                                      round((tp[2] - p[2]) * 100, 1), round(lift * 100, 1)))
                prev = g
print("closing events", len(allev))
for e in allev:
    print(*e)
for a in ("left", "right"):
    ev = [e for e in allev if e[1] == a and math.hypot(e[3], e[4]) < 15]
    if ev:
        print(a, "n", len(ev), "median dx", S.median(e[3] for e in ev), "dy", S.median(e[4] for e in ev), "dz", S.median(e[5] for e in ev),
              "lifted>3cm", sum(e[6] > 3 for e in ev))

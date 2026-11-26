import json, glob, math
tags = ["r10", "v6struct-1", "v7agent-1", "v8struct-1", "g26s1", "g26d1", "v9-1", "v9-2", "v9-3", "v9grip5-1"]
for t in tags:
    for d in sorted(glob.glob("d*_" + t)):
        try:
            s = json.load(open(d + "/score.json"))
        except Exception:
            continue
        fr = [json.loads(l) for l in open(d + "/traj.jsonl")]
        o0 = fr[0]["objs"]
        mov = [k for k in o0 if not k.startswith(("plate", "box", "table", "towel", "storage", "mat"))]
        best = {}
        for k in mov:
            z0 = o0[k][2]; mind = 9; lift = 0
            for f in fr:
                p = f["objs"].get(k)
                if not p:
                    continue
                lift = max(lift, p[2] - z0)
                for a in ("left", "right"):
                    tp = (f.get("tips") or {}).get(a)
                    if tp:
                        mind = min(mind, math.dist(tp, p[:3]))
            best[k] = (round(mind * 100, 1), round(lift * 100, 1))
        r = sum(v[0] < 5 for v in best.values()); l = sum(v[1] > 3 for v in best.values())
        det = " ".join(f"{k.split('_', 1)[-1]}:{v[0]}/{v[1]}" for k, v in best.items())
        print(f"{d:24s} {s.get('total'):>6} n={len(fr):3d} objs={len(best)} reach={r} lift={l}  {det}"[:200])

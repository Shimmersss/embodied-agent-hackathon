"""Summarise A-board case runs: python3 case_table.py <tag> [<tag> ...]  (reads shida/state/cases/<case>_<tag>/)."""
import glob
import json
import os
import sys

ROOT = os.environ.get("CASES_DIR", "/home/chase/LZX/shida/state/cases")
rows = {}
for tag in sys.argv[1:]:
    for d in sorted(glob.glob(f"{ROOT}/*_{tag}")):
        case = os.path.basename(d)[: -len(tag) - 1]
        try:
            s = json.load(open(f"{d}/score.json"))
        except Exception:
            rows[case] = (tag, None, None, None, "no score")
            continue
        sim_s = (s.get("step") or 0) / 30.0
        n_llm = rec = 0
        try:
            for line in open(f"{d}/agent_log.jsonl"):
                e = json.loads(line)
                if e["event"] == "plan_complete":
                    n_llm = e.get("llm_calls", 0)
                rec += e["event"] == "recover"
        except Exception:
            pass
        lost = [f"{k} {g}/{p}" for k, g, p in s["items"] if g < p]
        rows[case] = (tag, s["total"], round(sim_s), rec, "; ".join(lost) or "-")
tot = 0
print(f"{'case':6} {'tag':5} {'score':>6} {'sim_s':>6} {'recov':>5}  lost points")
for case in sorted(rows):
    tag, sc, sim_s, rec, lost = rows[case]
    tot += sc or 0
    print(f"{case:6} {tag:5} {str(sc):>6} {str(sim_s):>6} {str(rec):>5}  {lost}")
print(f"total {tot} / {10 * len(rows)}")

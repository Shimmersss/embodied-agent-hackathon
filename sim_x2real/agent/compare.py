"""Compare agent variants on the same cases.

usage: python3 compare.py <tag-prefix> [cases...]     e.g. python3 compare.py v1 d1c1 d2c1 d3c1
Reads shida/state/cases/<case>_<tag>/ for every tag starting with the prefix.
"""
import glob
import json
import os
import sys

ROOT = "/home/chase/LZX/shida/state/cases"


def load(path):
    try:
        with open(path) as f:
            return [json.loads(line) for line in f if line.strip()]
    except OSError:
        return []


def main():
    prefix, cases = sys.argv[1], sys.argv[2:]
    tags = sorted({os.path.basename(d).split("_", 1)[1] for d in glob.glob(f"{ROOT}/*_{prefix}*")})
    if not cases:
        cases = sorted({os.path.basename(d).split("_", 1)[0] for d in glob.glob(f"{ROOT}/*_{prefix}*")})
    print(f"{'variant':<12}" + "".join(f"{c:>26}" for c in cases) + f"{'total':>8}")
    for tag in tags:
        row, tot = f"{tag:<12}", 0.0
        for c in cases:
            d = f"{ROOT}/{c}_{tag}"
            try:
                s = json.load(open(f"{d}/score.json"))
                sc = s["total"]
            except Exception:
                row += f"{'-':>26}"
                continue
            tot += sc
            log = load(f"{d}/agent_log.jsonl")
            n = lambda e: sum(1 for x in log if x.get("event") == e)
            fin = [x for x in log if x.get("event") == "plan_complete"]
            wall = fin[-1].get("wall") if fin else None
            calls = fin[-1].get("llm_calls") if fin else None
            cell = f"{sc:g} L{n('local_retry')} R{n('recover')} S{n('sensor_fail')} c{calls if calls is not None else '?'} {('%dm' % (wall / 60)) if wall else 'TO'}"
            row += f"{cell:>26}"
        print(row + f"{tot:>8g}")
    print("\nL = local retries, R = DeepSeek re-plans, S = empty grasps caught by the gripper sensor, "
          "c = DeepSeek calls, m = wall minutes (TO = hit the time cap)")


if __name__ == "__main__":
    main()

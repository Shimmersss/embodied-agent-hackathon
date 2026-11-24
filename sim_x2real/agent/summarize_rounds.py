"""Average repeated runs per configuration (round 5 and later).

usage: python3 summarize_rounds.py <tag-prefix> [cases...]       e.g. python3 summarize_rounds.py v5 d3c1 d1c3
Tags look like <prefix><config>-<repeat> (v5ds-super-1, v5gpt-vla-2, v5direct-3); runs with the same config are
pooled. Per config and case: scores of every repeat, mean, LLM calls per run (checks + plans + others), requests
sent to WALLX, requests that ran while the agent was thinking, recoveries.
"""
import collections
import glob
import json
import os
import re
import sys

ROOT = "/home/chase/LZX/shida/state/cases"
LLM_EVENTS = ("verify", "plan", "recover", "final_check", "card")


def load(path):
    try:
        with open(path) as f:
            return [json.loads(line) for line in f if line.strip()]
    except OSError:
        return []


def run_stats(d):
    s = json.load(open(f"{d}/score.json"))
    log = load(f"{d}/agent_log.jsonl")
    ev = collections.Counter(x.get("event") for x in log)
    fin = [x for x in log if x.get("event") == "plan_complete"]
    bg = [x for x in log if x.get("event") == "background_done"]
    return {"score": s["total"], "max": s["max"], "frames": s.get("frame"), "done": bool(fin),
            "llm": sum(ev[e] for e in LLM_EVENTS),
            "thinking": bg[-1]["requests_while_thinking"] if bg else None,
            "recover": ev["recover"], "retry": ev["local_retry"]}


def main():
    prefix, cases = sys.argv[1], sys.argv[2:]
    runs = collections.defaultdict(list)          # (config, case) -> stats
    for d in sorted(glob.glob(f"{ROOT}/*_{prefix}*")):
        case, tag = os.path.basename(d).split("_", 1)
        if cases and case not in cases:
            continue
        m = re.match(rf"{re.escape(prefix)}(.+?)-(\d+)$", tag)
        if not m:
            continue
        try:
            runs[(m.group(1), case)].append(run_stats(d))
        except (OSError, KeyError, ValueError):
            pass
    cases = cases or sorted({c for _, c in runs})
    configs = sorted({k for k, _ in runs})
    print("| config | case | scores | mean | WALLX requests | while thinking | LLM calls / run | recoveries / run |")
    print("|---|---|---|---|---|---|---|---|")
    for cfg in configs:
        for c in cases:
            rs = runs.get((cfg, c))
            if not rs:
                continue
            mean = sum(r["score"] for r in rs) / len(rs)
            avg = lambda k: round(sum((r[k] or 0) for r in rs) / len(rs), 1)  # noqa: E731
            sc = " / ".join(f"{r['score']:g}" + ("✓" if r["done"] else "") for r in rs)
            print(f"| {cfg} | {c} | {sc} (max {rs[0]['max']:g}) | {mean:.1f} | {avg('frames')} | {avg('thinking')} | "
                  f"{avg('llm')} | {avg('recover') + avg('retry'):.1f} |")
    print("\n✓ = the agent declared the task finished before the time cap")


if __name__ == "__main__":
    main()

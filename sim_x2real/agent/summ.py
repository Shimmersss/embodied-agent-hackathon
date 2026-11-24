import json, sys, glob
D = sys.argv[1]
for l in open(f"{D}/agent_log.jsonl"):
    e = json.loads(l)
    ev = e["event"]
    if ev in ("send", "plan_complete", "agent_error", "give_up_step"):
        print({k: v for k, v in e.items() if k != "t"})
    elif ev == "card":
        print("card", e.get("bars"), e.get("found"), e.get("error"))
    elif ev == "plan":
        print("PLAN card_order", e.get("card_order"), [s["instruction"] for s in e["steps"]])
    elif ev == "recover":
        print("RECOVER", e["n"], "|", e["reason"][:160], "->", [s["instruction"] for s in e["steps"]][:3])
    elif ev == "verify":
        print("  verify", e["step"], e["chunk"], e["idle"], e["status"], "|", (e.get("seen") or "")[:150])
try:
    for l in open(f"{D}/mock_log.jsonl"):
        e = json.loads(l)
        if e["event"] in ("inject", "atomic_pick_end", "atomic_unparsed", "atomic_bad_target", "clamped"):
            print("MOCK", {k: v for k, v in e.items() if k != "t"})
except FileNotFoundError:
    pass
for l in open(glob.glob(f"{D}/evaluation_report.jsonl")[0]):
    r = json.loads(l)
    if r["record_type"] == "episode":
        print("SCORE", r["score"], "/", r["max_possible_score"], r["outcome"], r.get("failed_stage"), "dur", r["duration_s"], "wall", r["wall_duration_s"])

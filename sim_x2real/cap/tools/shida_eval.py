#!/usr/bin/env python3
"""Evaluate a task program on an A-board case in the X2Real simulator (runs on the 4090 over ssh).

  python3 tools/shida_eval.py run <case> [--program programs/d1.py]   -> prints a run id (queued, returns at once)
  python3 tools/shida_eval.py wait <run_id> [--max 540]                -> waits up to --max seconds, prints status
  python3 tools/shida_eval.py report <run_id>                          -> score, lost points, step log, frames
  python3 tools/shida_eval.py cases                                    -> list the 24 cases with instructions

A case takes 5-15 minutes of wall time. Only one simulation runs at a time; runs queue up.
The report never contains simulator ground truth beyond the official score items.
"""
import argparse
import json
import os
import subprocess
import sys
import time

HOST = ["ssh", "-p", "6022", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "chase@www.shimmer.help"]
SCP = ["scp", "-q", "-P", "6022", "-o", "BatchMode=yes"]
REMOTE = "/home/chase/LZX/shida"
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sh(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def remote(script):
    r = sh(HOST + [script])
    if r.returncode != 0 and r.stderr.strip():
        print(r.stderr.strip()[-600:], file=sys.stderr)
    return r.stdout


def cmd_run(a):
    demo = a.case[:2]
    prog = a.program or f"programs/{demo}.py"
    remote(f"mkdir -p {REMOTE}/agent/cap/programs {REMOTE}/state/cap_runs")
    r = sh(SCP + [os.path.join(HERE, "skills.py"), f"chase@www.shimmer.help:{REMOTE}/agent/cap/"])
    r2 = sh(SCP + [os.path.join(HERE, prog), f"chase@www.shimmer.help:{REMOTE}/agent/cap/programs/"])
    r3 = sh(SCP + [os.path.join(HERE, "tools", "run_prog.sh"), f"chase@www.shimmer.help:{REMOTE}/agent/cap/"])
    if r.returncode or r2.returncode or r3.returncode:
        sys.exit("upload failed: " + (r.stderr + r2.stderr + r3.stderr)[-400:])
    rid = time.strftime("%m%d_%H%M%S") + "_" + a.case
    rp = f"{REMOTE}/agent/cap/programs/{os.path.basename(prog)}"
    remote(f"chmod +x {REMOTE}/agent/cap/run_prog.sh; cd /home/chase/LZX; "
           f"(nohup {REMOTE}/agent/cap/run_prog.sh {rid} {a.case} {rp} > /dev/null 2>&1 &); echo ok")
    print(rid)


def status(rid):
    return remote(f"cat {REMOTE}/state/cap_runs/{rid}/status 2>/dev/null || echo unknown").strip()


def cmd_wait(a):
    t0 = time.time()
    while time.time() - t0 < a.max:
        s = status(a.run_id)
        if s in ("finished", "unknown"):
            break
        time.sleep(20)
    s = status(a.run_id)
    extra = remote(f"cat {REMOTE}/state/cap_runs/{a.run_id}/score.json 2>/dev/null | head -c 400")
    print(s, extra)


def cmd_report(a):
    d = f"{REMOTE}/state/cap_runs/{a.run_id}"
    out = os.path.join(HERE, "results", a.run_id)
    os.makedirs(os.path.join(out, "frames"), exist_ok=True)
    sh(SCP + [f"chase@www.shimmer.help:{d}/score.json", f"chase@www.shimmer.help:{d}/agent_log.jsonl", out])
    frames = remote(f"ls {d}/frames 2>/dev/null | tail -12").split()
    for f in frames:
        sh(SCP + [f"chase@www.shimmer.help:{d}/frames/{f}", os.path.join(out, "frames")])
    err = remote(f"grep -m3 -E '\\[ERROR\\]|Traceback' {d}/sim.log 2>/dev/null | cut -c1-300")
    print(f"== run {a.run_id}  (files in {out})")
    try:
        s = json.load(open(os.path.join(out, "score.json")))
        print(f"score {s['total']} / {s['max']}   sim frames {s['frame']}   disturbed={s.get('disturbed')}")
        for k, g, p in s["items"]:
            print(f"   {'OK  ' if g >= p else 'LOST'} {k}: {g}/{p}")
    except Exception as exc:
        print("no score:", exc)
    if err.strip():
        print("simulator errors:\n" + err)
    try:
        for line in open(os.path.join(out, "agent_log.jsonl")):
            e = json.loads(line)
            ev = e.get("event")
            if ev == "send":
                print(f"[t={e.get('t_sim')}] WALLX <- {e['instruction']}")
            elif ev == "wallx_end":
                print(f"     done: chunks={e['chunks']} moved={e['moved']} settled={e['settled']}")
            elif ev in ("see", "holding", "card"):
                ans = e.get("answer") if ev != "card" else {"bars": e.get("bars")}
                q = e.get("question", e.get("obj", ""))
                print(f"     {ev}: {str(q)[:90]} -> {json.dumps(ans, ensure_ascii=False)[:220]}")
            elif ev in ("program", "program_error", "program_done"):
                print(f"   {ev}: {json.dumps({k: v for k, v in e.items() if k not in ('event', 't')}, ensure_ascii=False)[:600]}")
    except FileNotFoundError:
        print("no agent log")
    print("frames:", ", ".join(sorted(os.listdir(os.path.join(out, "frames")))))


def cmd_cases(a):
    sys.path.insert(0, os.path.join(HERE, "..", "hook"))
    import shida_cases
    for k, c in shida_cases.CASES.items():
        print(k, "|", c["instr"], "| disturbance:", (c.get("disturb") or {}).get("kind"),
              "| score:", "; ".join(f"{r[1]} {r[0]}" for r in c["rubric"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run"); r.add_argument("case"); r.add_argument("--program")
    w = sp.add_parser("wait"); w.add_argument("run_id"); w.add_argument("--max", type=int, default=540)
    rp = sp.add_parser("report"); rp.add_argument("run_id")
    sp.add_parser("cases")
    a = p.parse_args()
    {"run": cmd_run, "wait": cmd_wait, "report": cmd_report, "cases": cmd_cases}[a.cmd](a)

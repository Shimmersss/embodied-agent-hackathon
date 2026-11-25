"""Non-grasp audit, step 3: does the agent read every case right from its first view?

For each case, the head / wrist images of the home pose (agent/probe_view.sh, head pitch 0.24) go through the struct
agent's own parse() with real DeepSeek (card reading, object list, exclusions, D2/D4/D5 steps). The plan is printed
next to the case's ground truth (shida_cases: instruction, objects, rubric) so a wrong order / missing object /
wrong exclusion shows. No WALLX, no sim.
usage (4090): python perception_audit.py <probe root> <case> [<case> ...]   (images: <root>/<case>_p0.24_audit/img/)
"""
import base64
import json
import os
import sys
import tempfile

sys.path.insert(0, "/home/chase/LZX/shida/agent")
sys.path.insert(0, "/home/chase/LZX/shida/hook")
os.environ.update(AGENT_VARIANT="struct", AGENT_STRUCT_DEMOS="all", AGENT_DIR=tempfile.mkdtemp())
import agent_proxy as ap        # noqa: E402
import agent_struct as st       # noqa: E402
import shida_cases as cs        # noqa: E402

os.makedirs(os.path.join(ap.STATE_DIR, "frames"), exist_ok=True)   # the card reader saves its crop there

ap.Agent._save = lambda self, views, tag: None
EVENTS = []
_log = ap.log
ap.log = lambda **kw: (EVENTS.append(kw), _log(**kw))[1]   # keep the card / plan events per case
root = sys.argv[1]
out = []
for case in sys.argv[2:]:
    img = os.path.join(root, f"{case}_p0.24_audit", "img")
    views = {}
    for cam in ("camera_front", "camera_left", "camera_right"):
        p = os.path.join(img, f"03_{cam}.jpg")
        if os.path.exists(p):
            views[cam] = base64.b64encode(open(p, "rb").read()).decode()
    if "camera_front" not in views:
        print(case, "NO IMAGES"); continue
    c = cs.CASES[case]
    EVENTS.clear()
    a = st.StructAgent()
    a.task = c["instr"]
    a.demo = st.demo_of(a.task)
    try:
        a.parse(views)
        plan = [(x["c"], None) for x in a.items]
    except Exception as exc:
        plan = f"ERROR {exc!r}"
    row = {"case": case, "instr": c["instr"], "objects": [k for k in c["objects"] if k not in ("table",)],
           "rubric": [r[1:] for r in c["rubric"]], "demo": a.demo,
           "plan": [p[0] for p in plan] if isinstance(plan, list) else plan,
           "exclude": getattr(a, "exclude", None), "ordered": getattr(a, "ordered", None),
           "card": [e.get("bars") for e in EVENTS if e.get("event") == "card"],
           "fills": [e for e in EVENTS if e.get("event") in ("card_fill", "card_d5_fallback", "parse_fix")]}
    out.append(row)
    print(json.dumps(row, ensure_ascii=False, default=str), flush=True)
json.dump(out, open(os.path.join(root, "perception_audit.json"), "w"), ensure_ascii=False, indent=1, default=str)

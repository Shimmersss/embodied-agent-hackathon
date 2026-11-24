"""Offline dry run of a program with a scripted fake API (no robot): python3 tools/dryrun.py d1 "<task>" """
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import skills

demo, task = sys.argv[1], sys.argv[2]
sent = []


class Done(Exception):
    pass


def wallx(i, **k):
    sent.append(i)
    return {"chunks": 10, "moved": True, "settled": True}


def see(q, cams=("head",), keys=None):
    ql = q.lower()
    if "parse the robot task" in ql:
        t = task.lower()
        out = {"objects": [], "use_card": "card" in t, "only": "only" in t, "do_not_move": [], "destination": ""}
        if "only the purple" in t: out["objects"] = ["purple tape roll"]
        if "red cube onto" in t: out["objects"] = ["red cube", "yellow cube"]
        if "green and blue" in t: out["objects"] = ["green cube", "blue cube"]
        if "only the battery" in t: out["objects"] = ["battery"]
        if "hazardous" in t and "only" in t: out["objects"] = ["battery"]
        return out
    if "where is the" in ql:
        thing = ql.split("where is the", 1)[1].split(":")[0]
        side = "left" if any(k in thing for k in ("box", "blue plate")) else ("centre" if "pink" in thing or "red plate" in thing else "right")
        return {"side": side}
    if ql.startswith("list every"):
        return {"objects": [{"name": n, "side": "right", "stacked_on": None} for n in ("red tape roll", "black tape roll", "earth-yellow tape roll", "purple tape roll")]}
    if "which of these items" in ql:
        return {"items": ["playing-card box", "drink bottle", "battery", "tissue pack"], "bottle_lying": False}
    return {"answer_true": True, "reason": "fake"}


api = {"task": task, "wallx": wallx, "home": lambda: wallx("Return both arms to the home position."), "see": see,
       "check": lambda c, cams=("head",): (True, "fake"), "holding": lambda a, o: True,
       "read_card": lambda: ["red", "black", "earth yellow", "purple"] if demo == "d1" else ["red", "yellow", "green", "blue"],
       "arms": lambda: {}, "elapsed": lambda: 0.0, "time_left": lambda: 400.0, "HOME": "Return both arms to the home position.",
       "log": lambda **k: None, "done": lambda complete=True: (_ for _ in ()).throw(Done())}
skills.bind(api)
api.update({k: getattr(skills, k) for k in skills.__all__})
src = open(f"programs/{demo}.py").read()
exec(compile(src, demo, "exec"), api)
try:
    api["main"]()
except Done:
    pass
print(f"{demo}: {len(sent)} sub-instructions")
for s in sent:
    print("  ", s)

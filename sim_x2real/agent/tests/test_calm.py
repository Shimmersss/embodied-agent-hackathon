"""Offline check of round-5 changes: Background worker, CALM rules in super and vla (fake DeepSeek)."""
import importlib
import os
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.environ.get("AGENT_SRC", "/home/chase/LZX/shida/agent"))
TASK = "Put the red cube onto the pink plate, then stack the yellow cube on top of it."


class FakeLLM:
    calls, seconds = 0, 0.0

    def __init__(self, script, delay=0.0):
        self.script = list(script)
        self.systems = []
        self.delay = delay

    def ask_json(self, system, content, **kw):
        self.calls += 1
        time.sleep(self.delay)
        if "task-understanding module" in system:
            self.systems.append("understand")
            return {"steps": [{"instruction": "put the red cube onto the pink plate", "done_when": "red on plate"}]}
        if "execution monitor" in system or "progress" in system.lower() and "status" in system:
            self.systems.append("check")
            st = self.script.pop(0) if self.script else "progressing"
            return {"status": st, "seen": f"fake {st}", "reason": f"fake {st}"}
        if "alternative" in system:
            self.systems.append("rephrase")
            return {"instruction": "put the small red cube onto the pink plate", "done_when": "red on plate"}
        if "finished its task" in system:
            self.systems.append("final")
            return {"complete": True, "seen": "done"}
        self.systems.append("other")
        return {"complete": True, "status": "done"}


def state():
    z = np.r_[np.zeros(6), 0.0]
    return {"follow1_pos": z, "follow2_pos": z}


def load(variant, script, delay=0.0, **env):
    os.environ.update(AGENT_VARIANT=variant, AGENT_DIR=tempfile.mkdtemp(), AGENT_WARMUP_CHUNKS="1", AGENT_DONE_FILE="",
                      AGENT_VERIFY_EVERY="2", AGENT_MIN_CHUNKS="1", SHIDA_CASE="d3c1", AGENT_NO_HOME="1",
                      AGENT_PATIENCE="50", AGENT_STEP_BUDGET="40", **{"AGENT_CALM": "1", "AGENT_FAST_WAIT": "0.3", **env})
    import agent_proxy
    importlib.reload(agent_proxy)
    import agent_super
    importlib.reload(agent_super)
    agent_proxy.Agent._save = lambda self, views, tag: None
    fake = FakeLLM(script, delay)
    agent_proxy.DeepSeek = lambda *a, **k: fake
    return agent_proxy, agent_proxy.make_agent(), fake


def drive(a, n):
    sent = []
    for _ in range(n):
        inst = a.instruction_for({"instruction": TASK, "views": {}, "state": state()}, False)
        if not sent or sent[-1] != inst:
            sent.append(inst)
    return sent


# 1. super, calm: plans the whole task text without any LLM call; a single "stuck" changes nothing
ap, a, fake = load("super", ["stuck", "progressing", "stuck", "progressing", "failed", "progressing"])
sent = drive(a, 14)
print("super single bad looks:", sent, fake.systems)
assert sent == [TASK] and "understand" not in fake.systems and "rephrase" not in fake.systems
assert fake.systems.count("check") >= 6

# 2. super, calm: two stuck in a row -> tier 1 (resend, no LLM); two more -> rephrase
ap, a, fake = load("super", ["stuck", "stuck", "stuck", "stuck"])
sent = drive(a, 12)
print("super confirmed stuck:", sent, fake.systems)
assert fake.systems[:5] == ["check", "check", "check", "check", "rephrase"], fake.systems
assert sent[-1] == "put the small red cube onto the pink plate"

# 3. super, calm: two disturbed in a row -> re-plan (understand)
ap, a, fake = load("super", ["disturbed", "disturbed"])
drive(a, 8)
print("super disturbed:", fake.systems)
assert fake.systems[:3] == ["check", "check", "understand"]

# 4. super, calm: patience budget for the whole-task command (50 here) even when every look says progressing
ap, a, fake = load("super", ["progressing"] * 100)
drive(a, 60)
print("super patience: recoveries", a.recoveries, "chunks", a.chunks)
assert a.recoveries == 1

# 5. super, not calm: one stuck acts at once and the first plan asks DeepSeek (old behaviour)
ap, a, fake = load("super", ["stuck"], AGENT_CALM="0")
drive(a, 6)
print("super old:", fake.systems)
assert fake.systems[0] == "understand" and a.recoveries == 1

# 6. vla, calm: one failed verdict does not retry; two in a row do (local retry)
ap, a, fake = load("vla", ["failed", "in_progress", "failed", "failed"])
drive(a, 12)
print("vla:", fake.systems, "attempts", a.steps[0].get("_attempts"))
assert a.steps[0].get("_attempts") == 1

# 7. Background: the robot keeps the current instruction while the agent thinks; counters catch up
ap, a, fake = load("super", ["progressing"] * 20, delay=0.5, AGENT_FAST_WAIT="0.05")
bg = ap.Background(a, wait=0.05)
seen = []
t0 = time.time()
for k in range(40):
    seen.append(bg.instruction_for({"instruction": TASK, "views": {}, "state": state()}, False))
    time.sleep(0.05)                      # one WALLX round trip
print("background: requests", len(seen), "while thinking", bg.total_skipped, "agent chunks", a.chunks,
      "checks", fake.systems.count("check"), "wall", round(time.time() - t0, 1))
assert set(seen) == {TASK} and bg.total_skipped > 10
assert a.chunks + bg.skipped >= 35         # every request counted for the step, thinking time included
assert ap.HOME not in seen

# 8. one "done" look is not enough (false done on a stack seen at an angle); two in a row finish (super and vla)
ap, a, fake = load("super", ["done", "progressing", "done", "done"])
drive(a, 30)
print("super done confirm:", fake.systems, "done", a.done)
assert fake.systems[:4] == ["check"] * 4 and fake.systems[4] == "final" and a.done
ap, a, fake = load("super", ["done", "progressing", "progressing", "progressing"])
drive(a, 12)
assert not a.done and "final" not in fake.systems
ap, a, fake = load("vla", ["done", "in_progress", "done"])
drive(a, 12)
assert not any(h.get("result") == "done" for h in a.history)
ap, a, fake = load("vla", ["done", "in_progress", "done", "done"])
drive(a, 12)
print("vla done confirm:", a.history[:1])
assert a.history and a.history[0]["result"] == "done"
print("CALM OK")

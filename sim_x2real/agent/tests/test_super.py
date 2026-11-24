"""Offline check of the super agent and the direct baseline (fake DeepSeek, fake arm states)."""
import importlib
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.environ.get("AGENT_SRC", "/home/chase/LZX/shida/agent"))
TASK = "Put the red cube onto the pink plate, then stack the yellow cube on top of it."


class FakeLLM:
    calls, seconds = 0, 0.0

    def __init__(self, monitor_script):
        self.monitor_script = list(monitor_script)
        self.systems = []

    def ask_json(self, system, content, **kw):
        self.calls += 1
        if "task-understanding module" in system:
            self.systems.append("understand")
            return {"scene": "two cubes", "do_not_touch": ["orange cube"], "goal_state": "yellow on red on plate",
                    "steps": [{"instruction": "put the red cube onto the pink plate", "done_when": "red on plate"},
                              {"instruction": "stack the yellow cube on top of the red cube", "done_when": "yellow on red"}]}
        if "execution monitor" in system:
            self.systems.append("monitor")
            st = self.monitor_script.pop(0) if self.monitor_script else "progressing"
            return {"status": st, "seen": f"fake {st}", "reason": f"fake {st}"}
        if "alternative" in system:
            self.systems.append("rephrase")
            return {"instruction": "put the small red cube on the left onto the pink plate", "done_when": "red on plate"}
        if "finished its task" in system:
            self.systems.append("final")
            return {"complete": True, "seen": "done"}
        raise AssertionError("unexpected prompt: " + system[:60])


def state():
    z = np.r_[np.zeros(6), 0.0]
    return {"follow1_pos": z, "follow2_pos": z}


def run(variant, monitor_script, n):
    os.environ.update(AGENT_VARIANT=variant, AGENT_DIR=tempfile.mkdtemp(), AGENT_WARMUP_CHUNKS="1", AGENT_DONE_FILE="",
                      AGENT_VERIFY_EVERY="2", AGENT_MIN_CHUNKS="1", SHIDA_CASE="d3c1")
    import agent_proxy
    importlib.reload(agent_proxy)
    import agent_super
    importlib.reload(agent_super)
    agent_proxy.Agent._save = lambda self, views, tag: None
    fake = FakeLLM(monitor_script)
    agent_proxy.DeepSeek = lambda *a, **k: fake
    a = agent_proxy.make_agent()
    sent = []
    for _ in range(n):
        inst = a.instruction_for({"instruction": TASK, "views": {}, "state": state()}, False)
        if not sent or sent[-1] != inst:
            sent.append(inst)
    return a, sent, fake


# 1. normal run: progressing is never interrupted; two commands; final check -> done; no home commands while working
a, sent, fake = run("super", ["progressing", "progressing", "done", "progressing", "done"], 30)
print("normal:", sent, "done", a.done, fake.systems)
assert a.done and sent[:2] == ["put the red cube onto the pink plate", "stack the yellow cube on top of the red cube"]
assert sent[-1] == "Return both arms to the home position." and sent.count("Return both arms to the home position.") == 1

# 2. stuck -> resend (same), stuck -> rephrase, stuck -> re-plan (understand again)
a, sent, fake = run("super", ["stuck", "stuck", "stuck"], 14)
print("stuck tiers:", sent, fake.systems)
assert fake.systems[:5] == ["understand", "monitor", "monitor", "rephrase", "monitor"] and fake.systems[5] == "understand"
assert "put the small red cube on the left onto the pink plate" in sent

# 3. disturbed -> immediate re-plan
a, sent, fake = run("super", ["disturbed"], 6)
print("disturbed:", fake.systems)
assert fake.systems[:3] == ["understand", "monitor", "understand"]

# 4. direct: the task text, always, no LLM
a, sent, fake = run("direct", [], 10)
print("direct:", sent, fake.calls)
assert sent == [TASK] and fake.calls == 0
print("SUPER OK")

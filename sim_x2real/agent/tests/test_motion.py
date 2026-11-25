"""'Arms stopped' from the measured arm state (agent_proxy.motion, onsite OnsiteAgent._measure).

Run from onsite/: AGENT_SRC=<sim_x2real/agent> python ../sim_x2real/agent/tests/test_motion.py
"""
import os
import sys

import numpy as np

os.environ.update(AGENT_IDLE_CHUNKS="3", AGENT_DIR="/tmp")
sys.path.insert(0, os.environ.get("AGENT_SRC", "/home/chase/LZX/shida/agent"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../../../onsite")
import agent_proxy as ap        # noqa: E402
import onsite_harness as oh     # noqa: E402


def st(x=0.0, g=0.5, noise=0.0, rng=np.random.default_rng(0)):
    n = lambda: rng.uniform(-noise, noise, 3)                         # noqa: E731
    return {"follow1_pos": np.r_[np.array([x, 0.1, 0.0]) + n(), 0, 0, 0, g],
            "follow2_pos": np.r_[np.array([x, -0.1, 0.0]) + n(), 0, 0, 0, g]}


o = oh.OnsiteAgent.__new__(oh.OnsiteAgent)
o.ap, o.prev_state, o.still_run, o.idle, o.agent = ap, None, 0, False, None
seq = []
for s in [st()] * 4:                                   # not moving: idle after 3 still requests
    o._measure(s)
    seq.append(o.idle)
assert seq == [False, False, False, True], seq
o._measure(st(x=0.02))                                 # 2 cm move: moving again
assert not o.idle and o.still_run == 0
for _ in range(4):                                     # 1 mm encoder noise only: still
    o._measure(st(x=0.02, noise=0.001))
assert o.idle, o.still_run
o._measure(st(x=0.02, g=0.3))                          # gripper closing: moving
assert not o.idle
assert ap.motion(st(), st(x=0.005))[0] > ap.STILL_POS
print("MOTION OK")

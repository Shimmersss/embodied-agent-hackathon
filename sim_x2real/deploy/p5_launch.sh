#!/bin/bash
# Copied from the 4090 (/home/chase/LZX/logs/p5_launch.sh) on 2026-11-30 before the environment was deleted. Paths are the original ones.
cd /home/chase/LZX
until grep -q ALL_DONE logs/run_case_p3.out; do sleep 20; done
sleep 5
for p in $(fuser shida/state/sim_a.lock 2>/dev/null); do ps -o args= -p $p | grep -qE "mock_wallx|agent_proxy|policy-space" && kill $p; done
AGENT_ORACLE=1 bash shida/agent/run_case.sh p5 d4c1 d4c3 d4c2

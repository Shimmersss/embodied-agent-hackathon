#!/bin/bash
# usage: wait_deepseek_then_run.sh <jobs file>
# Waits until a DeepSeek call succeeds (checks every 5 min; the account ran out of credit on 2026-11-25),
# then starts two queue workers on the job file. Never prints the key.
cd /home/chase/LZX
Q=$1
until x2real/.venv/manaenv/bin/python - <<'PY' >/dev/null 2>&1
import sys; sys.path.insert(0, "shida/agent")
from deepseek import DeepSeek
DeepSeek("deepseek-flash").chat("Reply ok.", "ok?", max_tokens=100, retries=1)
PY
do
  echo "$(date +%H:%M) DeepSeek not available yet"
  sleep 300
done
echo "$(date +%H:%M) DeepSeek OK: starting workers"
for w in 1 2; do (nohup shida/agent/queue.sh $Q > logs/run_v7_w$w.out 2>&1 < /dev/null &); sleep 30; done
echo "workers started"

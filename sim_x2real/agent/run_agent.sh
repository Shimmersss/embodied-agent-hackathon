#!/bin/bash
# usage: run_agent.sh <tag> d1 d2 ...   (env as in restart_agent_services.sh)
cd /home/chase/LZX
TAG=$1; shift
for d in "$@"; do
  export AGENT_DIR=/home/chase/LZX/shida/state/agent_${d}_${TAG}
  shida/agent/restart_agent_services.sh >/dev/null
  rm -rf outputs/shida_$d; rm -f shida/state/world.json
  timeout 5400 shida/hook/run_shida.sh $d > logs/agent_${d}_${TAG}.log 2>&1
  cp shida/state/mock_log.jsonl $AGENT_DIR/mock_log.jsonl
  cp logs/agent.log $AGENT_DIR/agent_stdout.log
  cp outputs/shida_$d/*/evaluation_report.jsonl $AGENT_DIR/ 2>/dev/null
  cp outputs/shida_$d/*/videos/combined/episode_*.mp4 $AGENT_DIR/ 2>/dev/null
  echo "$d done: $(grep RUN_EXIT logs/agent_${d}_${TAG}.log)"
done
echo ALL_DONE

#!/bin/bash
# usage: run_all.sh <tag> d3 d1 d2 ...
cd /home/chase/LZX
TAG=$1; shift
for d in "$@"; do
  SHIDA_DEBUG=1 shida/mock_wallx/restart_services.sh >/dev/null
  rm -rf outputs/shida_$d; rm -f shida/state/world.json
  timeout 4200 shida/hook/run_shida.sh $d > logs/${d}_${TAG}.log 2>&1
  cp shida/state/mock_log.jsonl logs/mock_${d}_${TAG}.jsonl
  echo "$d done: $(grep RUN_EXIT logs/${d}_${TAG}.log)"
done
echo ALL_DONE

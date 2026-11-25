#!/bin/bash
# Sim worker: pops jobs "<tag> <case> <variant> <ds|gpt>" from a job file until it is empty.
# usage: queue.sh <jobs file, e.g. shida/state/q6/jobs.txt>      (run 2 workers: one per sim slot)
# Same settings for every run: real WALLX, 260 requests = the real robot's 8 minutes (organiser: 8 min per case; in sync
# mode each 1.08 s chunk is followed by ~0.8 s of inference, so 8 min hold ~255 chunks; 2026-11-25), on-site agent rules.
# Job variant "onsite" runs the on-site end-to-end path instead (onsite_sim.sh, agent struct).
# Job line: <tag> <case> <variant> <ds|gpt> [ENV=VAL,ENV=VAL]  (e.g. SHIDA_GRIP_EFFORT=5)
cd /home/chase/LZX
Q=${1:-shida/state/q5/jobs.txt}
export SHIDA_BACKEND=real CASE_TIMEOUT=2400 SHIDA_MAX_FRAMES=${SHIDA_MAX_FRAMES:-260} AGENT_PUT_SENSOR=0 AGENT_NO_HOME=1 SHIDA_SLOTS="a b"
while true; do
  job=$(flock $Q.lock bash -c "head -n1 $Q; sed -i 1d $Q")
  [ -z "$job" ] && break
  set -- $job
  (
    export AGENT_VARIANT=$3
    if [ -n "$5" ]; then for kv in ${5//,/ }; do export "$kv"; done; fi     # optional 5th field: ENV=VAL,ENV=VAL
    if [ "$3" = struct5 ]; then export AGENT_VARIANT=struct AGENT_STRUCT_DEMOS=all; fi   # struct on all five Demos
    if [ "$4" = gpt ]; then
      export AGENT_MODEL=gpt-6.2-astra DEEPSEEK_BASE_URL=https://api.hzapi.vip/v1 \
             DEEPSEEK_KEY_FILE=/home/chase/LZX/shida/agent/.gpt_key DEEPSEEK_TOKEN_PARAM=max_completion_tokens \
             DEEPSEEK_TEMPERATURE=none DEEPSEEK_PROXY=http://127.0.0.1:18890
    fi
    echo "START $(date +%H:%M) $job"
    if [ "$3" = onsite ]; then
      shida/agent/onsite_sim.sh $1 $2 struct
    else
      shida/agent/run_case.sh $1 $2
    fi
  )
done
echo WORKER_DONE

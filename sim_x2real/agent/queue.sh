#!/bin/bash
# Sim worker: pops jobs "<tag> <case> <variant> <ds|gpt>" from a job file until it is empty.
# usage: queue.sh <jobs file, e.g. shida/state/q6/jobs.txt>      (run 2 workers: one per sim slot)
# Same settings for every run: real WALLX, 450 requests = 8 min robot time (organiser: 8 min per case), on-site agent rules.
cd /home/chase/LZX
Q=${1:-shida/state/q5/jobs.txt}
export SHIDA_BACKEND=real CASE_TIMEOUT=3000 SHIDA_MAX_FRAMES=${SHIDA_MAX_FRAMES:-450} AGENT_PUT_SENSOR=0 AGENT_NO_HOME=1 SHIDA_SLOTS="a b"
while true; do
  job=$(flock $Q.lock bash -c "head -n1 $Q; sed -i 1d $Q")
  [ -z "$job" ] && break
  set -- $job
  (
    export AGENT_VARIANT=$3
    if [ "$4" = gpt ]; then
      export AGENT_MODEL=gpt-6.2-astra DEEPSEEK_BASE_URL=https://api.hzapi.vip/v1 \
             DEEPSEEK_KEY_FILE=/home/chase/LZX/shida/agent/.gpt_key DEEPSEEK_TOKEN_PARAM=max_completion_tokens \
             DEEPSEEK_TEMPERATURE=none DEEPSEEK_PROXY=http://127.0.0.1:18890
    fi
    echo "START $(date +%H:%M) $job"
    shida/agent/run_case.sh $1 $2
  )
done
echo WORKER_DONE

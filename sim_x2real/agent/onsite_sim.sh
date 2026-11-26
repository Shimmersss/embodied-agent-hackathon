#!/bin/bash
# usage: onsite_sim.sh <tag> <case> [agent variant, default struct]
# End-to-end test of the ON-SITE code path inside the sim (2026-11-25):
#   X2Real sim -> gateway -> agent_proxy (AGENT_VARIANT=direct: pass-through)
#     -> real_wallx bridge (public_v2 requests, JPEG Base64 images = what the robot client sends)
#     -> onsite/onsite_harness.py (organiser's relay code + OnsiteAgent + our agent, DeepSeek)  -> WALLX API
# The agent runs exactly as on site (NO_HOME, its own background thread, closes the session when complete);
# the bridge turns that close into the sim's "agent done". Results: shida/state/cases/<case>_<tag>/ (+ onsite/).
cd /home/chase/LZX
TAG=$1; C=$2; V=${3:-struct}
E=/home/chase/LZX/onsite_e2e
source shida/agent/slot.sh
if [ "$SLOT" = b ]; then HP=8041; else HP=8031; fi
D=/home/chase/LZX/shida/state/cases/${C}_${TAG}
rm -rf $D $D.onsite; mkdir -p $D
# the on-site harness, as it would run on the laptop (only the sim warm-up differs: the sim head tilts down first)
case "$C" in d3*|d5*) PLAN_WARMUP=1 ;; *) PLAN_WARMUP=3 ;; esac
HARNESS_ARGS=()
if [ "${ONSITE_GUARD_ACTIONS:-0}" = 1 ]; then
    PLAN_WARMUP=1
    HARNESS_ARGS=(--grasp-feedback --guard-actions)
    export SHIDA_GRASP_SENSORS=1
fi
if [ "${ONSITE_AUDIT_ACTIONS:-0}" = 1 ]; then
    HARNESS_ARGS+=(--audit-actions)
fi
env -u AGENT_VARIANT -u AGENT_DIR -u AGENT_DONE_FILE AGENT_WARMUP_CHUNKS=$PLAN_WARMUP \
    WALLX_HEADERS_FILE=$E/.wallx_headers.json DEEPSEEK_KEY_FILE=/home/chase/LZX/shida/agent/.deepseek_key \
    nohup x2real/.venv/manaenv/bin/python $E/onsite/onsite_harness.py --host 127.0.0.1 --port $HP \
    --variant $V --run-dir $D.onsite "${HARNESS_ARGS[@]}" > $D.onsite.log 2>&1 &
HPID=$!
sleep 6
export SHIDA_BACKEND=real CASE_TIMEOUT=${CASE_TIMEOUT:-2400} SHIDA_MAX_FRAMES=${SHIDA_MAX_FRAMES:-260} AGENT_NO_HOME=1 AGENT_VARIANT=direct \
       WALLX_ENDPOINT=ws://127.0.0.1:$HP WALLX_IMG_FORMAT=b64 WALLX_ONSITE=1 \
       WALLX_ONSITE_SETTLE=${WALLX_ONSITE_SETTLE:-1}
echo "START $(date +%H:%M) onsite $V $C slot $SLOT harness :$HP"
run_one_case $C $D
kill $HPID 2>/dev/null; sleep 1
mv $D.onsite $D/onsite 2>/dev/null; mv $D.onsite.log $D/onsite/harness.log 2>/dev/null
python3 -c "import json;s=json.load(open('$D/score.json'));print('$C', s['total'],'/',s['max'],'frame',s['frame'],'done',s['done'],'agent_done',s.get('agent_done'),s['items'])" 2>/dev/null || echo "$C NO SCORE"
echo ALL_DONE

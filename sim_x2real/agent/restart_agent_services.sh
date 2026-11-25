#!/bin/bash
# Agent mode: gateway -> agent_proxy -> mock WALLX (atomic), on slot a (8001/8002/8003), b (8011/8012/8013) or c (8021/8022/8023).
# Env: SLOT (a|b), SHIDA_CASE, SHIDA_FAIL_RATE, SHIDA_FAIL_SEED, AGENT_HIDE_ORDER, AGENT_DIR, AGENT_DONE_FILE,
#      AGENT_ORACLE / AGENT_PROGRAM (+ CAP_DIR).
cd /home/chase/LZX
SLOT=${SLOT:-a}
if [ "$SLOT" = b ]; then P0=801; SFX=_b; elif [ "$SLOT" = c ]; then P0=802; SFX=_c; else P0=800; SFX=; fi
GW=${P0}1; AG=${P0}2; MK=${P0}3
for f in logs/mock$SFX.pid logs/ps$SFX.pid logs/agent$SFX.pid; do [ -f $f ] && kill $(cat $f) 2>/dev/null; done
sleep 2
export SHIDA_STATE_FILE=${SHIDA_STATE_FILE:-/home/chase/LZX/shida/state/world$SFX.json}
export SHIDA_MOCK_LOG=/home/chase/LZX/shida/state/mock_log$SFX.jsonl SHIDA_MOCK_STATUS=/home/chase/LZX/shida/state/mock_status$SFX
rm -f $SHIDA_MOCK_LOG
# Agent timers count chunks; with shorter chunks (WALLX_EXEC rows instead of 32) scale them to the same sim time.
S=$((32 / ${WALLX_EXEC:-32}))
export AGENT_VERIFY_EVERY=${AGENT_VERIFY_EVERY:-$((6*S))} AGENT_STEP_BUDGET=${AGENT_STEP_BUDGET:-$((40*S))} \
       AGENT_MIN_CHUNKS=${AGENT_MIN_CHUNKS:-$((2*S))} AGENT_WARMUP_CHUNKS=${AGENT_WARMUP_CHUNKS:-$((3*S))} \
       AGENT_IDLE_CHUNKS=${AGENT_IDLE_CHUNKS:-$((11*S))} AGENT_PATIENCE=${AGENT_PATIENCE:-$((120*S))}
rm -rf "${AGENT_DIR:-shida/state/agent$SFX}"; mkdir -p "${AGENT_DIR:-shida/state/agent$SFX}"
if [ "${SHIDA_BACKEND:-mock}" = real ]; then      # real WALLX public API through the bridge
  WALLX_LOG=${AGENT_DIR:-/home/chase/LZX/shida/state/agent$SFX}/wallx_log.jsonl \
    nohup x2real/.venv/ps/bin/python shida/mock_wallx/real_wallx.py $MK > logs/mock$SFX.log 2>&1 & echo $! > logs/mock$SFX.pid
else
SHIDA_CASE=${SHIDA_CASE:-} SHIDA_MOCK_MODE=${SHIDA_MOCK_MODE:-atomic} SHIDA_FAIL_RATE=${SHIDA_FAIL_RATE:-0} SHIDA_FAIL_SEED=${SHIDA_FAIL_SEED:-0} \
  nohup x2real/.venv/ps/bin/python shida/mock_wallx/mock_wallx.py $MK > logs/mock$SFX.log 2>&1 & echo $! > logs/mock$SFX.pid
fi
sleep 2
AGENT_DONE_FILE=${AGENT_DONE_FILE:-} AGENT_BACKEND=ws://127.0.0.1:$MK AGENT_HIDE_ORDER=${AGENT_HIDE_ORDER:-} AGENT_DIR=${AGENT_DIR:-/home/chase/LZX/shida/state/agent$SFX} \
  nohup x2real/.venv/manaenv/bin/python shida/agent/agent_proxy.py $AG > logs/agent$SFX.log 2>&1 & echo $! > logs/agent$SFX.pid
sleep 3
cd x2real/3rd/policy_space
WALLX_NATIVE_PORT=$AG nohup ../../.venv/ps/bin/policy-space serve policies/wallx/wallx_quanta_x1_whole_body/deploy.yaml --host 127.0.0.1 --port $GW > /home/chase/LZX/logs/gateway$SFX.log 2>&1 & echo $! > /home/chase/LZX/logs/ps$SFX.pid
sleep 4
ss -ltn | grep -c "127.0.0.1:${P0}[123]"

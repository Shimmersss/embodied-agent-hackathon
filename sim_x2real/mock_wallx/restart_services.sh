#!/bin/bash
# Restart mock WALLX (8002) and the official PolicySpace WALLX gateway (8001) together.
cd /home/chase/LZX
for f in logs/mock.pid logs/ps.pid; do [ -f $f ] && kill $(cat $f) 2>/dev/null; done
sleep 2
rm -f shida/state/mock_log.jsonl
SHIDA_TASK=${SHIDA_TASK:-} SHIDA_DEBUG=${SHIDA_DEBUG:-} nohup x2real/.venv/ps/bin/python shida/mock_wallx/mock_wallx.py > logs/mock.log 2>&1 & echo $! > logs/mock.pid
sleep 2
cd x2real/3rd/policy_space
nohup ../../.venv/ps/bin/policy-space serve policies/wallx/wallx_quanta_x1_whole_body/deploy.yaml --host 127.0.0.1 --port 8001 > /home/chase/LZX/logs/gateway.log 2>&1 & echo $! > /home/chase/LZX/logs/ps.pid
sleep 4
ss -ltn | grep -c "127.0.0.1:800[12]"

#!/bin/bash
# Copied from the 4090 (/home/chase/LZX/logs/probe.sh) on 2026-11-30 before the environment was deleted. Paths are the original ones.
export OMNI_KIT_ACCEPT_EULA=YES
export MANAENV_DEPENDENCY_SITE_PACKAGES=/home/chase/LZX/shida/hook
cd /home/chase/LZX/x2real
.venv/manaenv/bin/python manaenv/scripts/x2real_eval.py --board quanta_x1_mobile --task move_bottle_to_bin --num-episodes 1 --num-parallel-envs 1 --timeout-s 10 --server-address 127.0.0.1 --server-port 8001 --save-path /home/chase/LZX/outputs/probe --enable_cameras
echo "PROBE_EXIT=$?"

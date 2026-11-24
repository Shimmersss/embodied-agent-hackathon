#!/bin/bash
# (4090 side) usage: run_prog.sh <run_id> <case> <program.py>   waits for a free simulation slot
cd /home/chase/LZX
RID=$1; C=$2; PROG=$3
D=/home/chase/LZX/shida/state/cap_runs/$RID
mkdir -p $D
echo queued > $D/status
export AGENT_PROGRAM=$PROG CAP_DIR=/home/chase/LZX/shida/agent/cap
source shida/agent/slot.sh
echo running > $D/status
run_one_case $C $D
echo finished > $D/status

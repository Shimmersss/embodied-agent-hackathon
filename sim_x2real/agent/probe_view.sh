#!/bin/bash
# usage: probe_view.sh <case> <head pitch> [<head pitch> ...]   (env: SHIDA_LIFT, extra overrides)
# Renders the head / wrist views at the home pose (the bridge holds still, no WALLX call) on slot c, one short sim run
# per head pitch. Images: shida/state/probe/<case>_p<pitch>/NN_camera_*.png
cd /home/chase/LZX
C=$1; shift
for P in "$@"; do
  export SHIDA_SLOTS=${PROBE_SLOTS:-c}
  source shida/agent/slot.sh
  D=/home/chase/LZX/shida/state/probe/${C}_p${P}${PROBE_TAG}
  rm -rf $D; mkdir -p $D
  export SHIDA_BACKEND=real AGENT_VARIANT=direct AGENT_NO_HOME=1 SHIDA_MAX_FRAMES=6 CASE_TIMEOUT=900 \
         SHIDA_HEAD_PITCH=$P WALLX_PROBE_DIR=$D/img
  echo "PROBE $C pitch $P slot $SLOT $(date +%H:%M)"
  run_one_case $C $D
  ls $D/img | wc -l
  exec 9>&-
done
echo PROBE_DONE

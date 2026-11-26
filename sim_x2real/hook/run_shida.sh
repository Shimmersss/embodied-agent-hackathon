#!/bin/bash
# usage: run_shida.sh <demo e.g. d3> [extra main.py args]
DEMO=$1; shift
case "$DEMO" in
  d3|d5) export SHIDA_CASE=${SHIDA_CASE:-$DEMO} ;;
esac
export OMNI_KIT_ACCEPT_EULA=YES
export MANAENV_DEPENDENCY_SITE_PACKAGES=/home/chase/LZX/shida/hook
export SHIDA_STATE_FILE=${SHIDA_STATE_FILE:-/home/chase/LZX/shida/state/world.json}
cd /home/chase/LZX/x2real
SUITE=shida_${DEMO}${SUITE_SFX}_suite.yaml
if [ -n "$WALLX_EXEC" ] && [ "$WALLX_EXEC" != 32 ]; then   # execute only the first WALLX_EXEC rows of each chunk
  D=manaenv/defination
  sed "s/execute_horizon: 32/execute_horizon: $WALLX_EXEC/" $D/shida/policy_wallx_quanta${SUITE_SFX}.yaml > $D/shida/policy_wallx_quanta${SUITE_SFX}_x$WALLX_EXEC.yaml
  sed "s#shida/policy_wallx_quanta${SUITE_SFX}.yaml#shida/policy_wallx_quanta${SUITE_SFX}_x$WALLX_EXEC.yaml#" $D/$SUITE > $D/shida_${DEMO}${SUITE_SFX}_x${WALLX_EXEC}_suite.yaml
  SUITE=shida_${DEMO}${SUITE_SFX}_x${WALLX_EXEC}_suite.yaml
fi
if [ "${SHIDA_VIDEO:-0}" != 1 ]; then   # no episode video by default: 180 MB per 8-min run filled the shared disk (2026-11-25)
  D=manaenv/defination
  sed "s/record_video: true/record_video: false/" $D/$SUITE > $D/${SUITE%.yaml}_novid.yaml
  SUITE=${SUITE%.yaml}_novid.yaml
fi
.venv/manaenv/bin/python manaenv/scripts/main.py --config manaenv/defination/$SUITE --env-name shida_quanta_${DEMO}_env --seed 42 --enable_cameras "$@"
echo "RUN_EXIT=$?"

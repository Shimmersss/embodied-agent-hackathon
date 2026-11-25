# sourced: # grab a free simulation slot (a, b, or c when SHIDA_SLOTS includes it) with flock; wait, polling both, while both are busy
while true; do
  for s in ${SHIDA_SLOTS:-a b}; do
    exec 9>/home/chase/LZX/shida/state/sim_$s.lock
    if flock -n 9; then export SLOT=$s; break 2; fi
  done
  sleep 20
done
if [ "$SLOT" = b ]; then export SFX=_b; elif [ "$SLOT" = c ]; then export SFX=_c; else export SFX=; fi
run_one_case() {
  local c=$1 D=$2
  export SHIDA_CASE=$c AGENT_DIR=$D AGENT_DONE_FILE=/home/chase/LZX/shida/state/agent_done$SFX
  export SHIDA_STATE_FILE=/home/chase/LZX/shida/state/world$SFX.json
  export SHIDA_TRAJ_FILE=$D/traj.jsonl SHIDA_SCORE_FILE=$D/score.json SHIDA_AGENT_DONE_FILE=$AGENT_DONE_FILE
  rm -f $AGENT_DONE_FILE $SHIDA_STATE_FILE
  echo "slot $SLOT" > $D/slot
  shida/agent/restart_agent_services.sh >/dev/null 9>&-
  rm -rf outputs/shida_$c$SFX
  SUITE_SFX=$SFX timeout ${CASE_TIMEOUT:-3600} shida/hook/run_shida.sh $c > $D/sim.log 2>&1
  cp shida/state/mock_log$SFX.jsonl $D/mock_log.jsonl 2>/dev/null
  cp logs/agent$SFX.log $D/agent_stdout.log 2>/dev/null
  cp logs/mock$SFX.log $D/mock_stdout.log 2>/dev/null        # WALLX bridge or mock stdout (tracebacks)
  mv outputs/shida_$c$SFX/*/videos/combined/episode_*.mp4 $D/episode.mp4 2>/dev/null   # only with SHIDA_VIDEO=1
  rm -rf outputs/shida_$c$SFX                                                          # raw sim output: not kept
}

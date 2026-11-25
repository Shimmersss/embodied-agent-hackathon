#!/bin/bash
# usage: speedtest.sh <render_decremental> [requests=60] [case=d1c3] [simulation_decimation=4]
# Sim speed test (2026-11-25): the same case with a different render cadence. Scenes use sim_fps 240, decimation 4
# and render_decremental 8: 8 != 4 makes X2Real fall back to synchronous rendering ("render_interval does not align
# with decimation") and the three cameras render 16x per chunk while only the last frame is used.
#   4   = aligned with the decimation: Kit render overlaps physics (async), 32 renders per chunk
#   128 = one render per 32-step chunk (at the request), synchronous
# Real WALLX, no agent (direct), video off. Prints per-request wall time split into WALLX and sim, and how many
# consecutive head frames were byte-identical (stale images).
cd /home/chase/LZX
R=$1; N=${2:-60}; C=${3:-d1c3}; DEC=${4:-4}
TAGR=rt${R}; [ "$DEC" != 4 ] && TAGR=rt${R}d${DEC}
source shida/agent/slot.sh
DEF=x2real/manaenv/defination
sed "s/render_decremental: 8/render_decremental: $R/; s/simulation_decimation: 4/simulation_decimation: $DEC/" \
    $DEF/shida/case_${C}_scene.yaml > $DEF/shida/case_${C}_${TAGR}_scene.yaml
sed "s#shida/case_${C}_scene.yaml#shida/case_${C}_${TAGR}_scene.yaml#; s#outputs/shida_${C}${SFX}#outputs/shida_${C}_${TAGR}${SFX}#" \
    $DEF/shida_${C}${SFX}_suite.yaml > $DEF/shida_${C}_${TAGR}${SFX}_suite.yaml
D=/home/chase/LZX/shida/state/cases/${C}_speed-${TAGR}${SFX}
rm -rf $D; mkdir -p $D
export SHIDA_CASE=$C AGENT_DIR=$D AGENT_DONE_FILE=/home/chase/LZX/shida/state/agent_done$SFX
export SHIDA_STATE_FILE=/home/chase/LZX/shida/state/world$SFX.json SHIDA_TRAJ_FILE=$D/traj.jsonl SHIDA_SCORE_FILE=$D/score.json
export SHIDA_AGENT_DONE_FILE=$AGENT_DONE_FILE SHIDA_BACKEND=real SHIDA_MAX_FRAMES=$N AGENT_VARIANT=direct WALLX_LOG_IMGHASH=1
rm -f $AGENT_DONE_FILE $SHIDA_STATE_FILE
shida/agent/restart_agent_services.sh >/dev/null 9>&-
T0=$(date +%s)
SUITE_SFX=_${TAGR}${SFX} timeout 2400 shida/hook/run_shida.sh $C > $D/sim.log 2>&1
T1=$(date +%s)
rm -rf outputs/shida_${C}_${TAGR}${SFX}
grep -c "does not align" $D/sim.log | sed "s/^/align warnings: /"
python3 - $D $TAGR $((T1 - T0)) <<'EOF'
import json, sys
d, r, wall = sys.argv[1], sys.argv[2], int(sys.argv[3])
L = []
for l in open(d + "/wallx_log.jsonl"):
    try: L.append(json.loads(l))
    except Exception: pass
ch = [x for x in L if x.get("event") == "chunk" and "t" in x]
dt = sorted(b["t"] - a["t"] for a, b in zip(ch, ch[1:]))
ms = sorted(x.get("ms", 0) / 1000 for x in ch)
heads = [x.get("img", {}).get("front") for x in ch]
same = sum(1 for a, b in zip(heads, heads[1:]) if a and a == b)
moving = sum(1 for x in ch if max(x.get(a, {}).get("travel_cm", 0) for a in ("left", "right")) > 0.5)
print(f"render_decremental={r}: requests {len(ch)}, per request {dt[len(dt)//2]:.2f}s "
      f"(WALLX {ms[len(ms)//2]:.2f}s, sim {dt[len(dt)//2]-ms[len(ms)//2]:.2f}s), total wall {wall}s, "
      f"identical consecutive head frames {same}/{len(heads)-1}, requests with arm motion {moving}")
EOF

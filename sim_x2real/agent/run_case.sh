#!/bin/bash
# usage: run_case.sh <tag> d1c1 d1c2 ...   A-board cases (oracle / DeepSeek agent / program mode as set in env).
# Takes a free simulation slot (a or b); results in shida/state/cases/<case>_<tag>/.
cd /home/chase/LZX
TAG=$1; shift
source shida/agent/slot.sh
for c in "$@"; do
  D=/home/chase/LZX/shida/state/cases/${c}_${TAG}
  rm -rf $D; mkdir -p $D
  run_one_case $c $D
  python3 -c "import json;s=json.load(open('$D/score.json'));print('$c', s['total'],'/',s['max'],'frame',s['frame'],'done',s['done'],'disturbed',s['disturbed'],s['items'])" 2>/dev/null || echo "$c NO SCORE"
done
echo ALL_DONE

#!/bin/bash
# Two sims at once with the same render cadence (both slots), to see how they share the GPU.
cd /home/chase/LZX
R=$1
shida/agent/speedtest.sh $R 60 d1c3 > logs/speed_pair_${R}_1.out 2>&1 &
sleep 20
shida/agent/speedtest.sh $R 60 d1c3 > logs/speed_pair_${R}_2.out 2>&1
wait
echo "pair $R:"; cat logs/speed_pair_${R}_1.out logs/speed_pair_${R}_2.out | grep render_decremental

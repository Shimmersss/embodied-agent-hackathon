#!/bin/bash
# Copied from the 4090 (/home/chase/LZX/logs/get_sources.sh) on 2026-11-30 before the environment was deleted. Paths are the original ones.
set -e
source /home/chase/LZX/proxy/env.sh
cd /home/chase/LZX/x2real
if [ ! -d .git ]; then git init -q && git remote add origin https://github.com/X-Square-Robot/x2real.git; fi
git fetch -q --depth 1 origin main && git checkout -q -f -B main FETCH_HEAD
git log -1 --format="x2real %h %cd"
python3 install.py --sources-only
du -sh 3rd/*
echo SOURCES_DONE

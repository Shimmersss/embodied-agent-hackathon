#!/bin/bash
# Copied from the 4090 (/home/chase/LZX/logs/get_assets.sh) on 2026-11-30 before the environment was deleted. Paths are the original ones.
set -e
export PATH=$HOME/.local/bin:$PATH HF_ENDPOINT=https://hf-mirror.com HF_HUB_ENABLE_HF_TRANSFER=0
mkdir -p /home/chase/LZX/x2real_assets_dl
uvx --index-url https://mirrors.aliyun.com/pypi/simple/ --from "huggingface_hub[cli]" hf download x-square-robot/x2real-assets --repo-type dataset --local-dir /home/chase/LZX/x2real_assets_dl --max-workers 8
du -sh /home/chase/LZX/x2real_assets_dl
echo ASSETS_DONE

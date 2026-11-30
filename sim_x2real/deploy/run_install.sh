#!/bin/bash
# Copied from the 4090 (/home/chase/LZX/logs/run_install.sh) on 2026-11-30 before the environment was deleted. Paths are the original ones.
export PATH=/home/chase/.local/bin:$PATH
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=url.file:///home/chase/LZX/newton_mirror.git.insteadOf GIT_CONFIG_VALUE_0=ssh://git@gitlab.zbl.local:50022/mana/engine/newton.git
export UV_DEFAULT_INDEX=https://mirrors.aliyun.com/pypi/simple/
export PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/
cd /home/chase/LZX/x2real
bash ./install.sh --uv manaenv --skip-source-update --skip-verify < /dev/null
echo "INSTALL_EXIT=$?"

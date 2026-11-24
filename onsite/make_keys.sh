#!/bin/bash
# Write the two key files the on-site harness needs, permission 600, without printing any key.
#   ~/.wallx_headers.json  {"Authorization": "Bearer <WALLX key>"}   -> export WALLX_HEADERS_FILE=~/.wallx_headers.json
#   ~/.deepseek_key        first line = DeepSeek key                 -> export DEEPSEEK_KEY_FILE=~/.deepseek_key
# Keys come from the project .env (line 1 DeepSeek, line 9 WALLX), unless WALLX_KEY / DEEPSEEK_KEY are set
# (on site the organiser hands out the event WALLX key: run  read -rs WALLX_KEY; export WALLX_KEY; ./make_keys.sh).
set -e
ENV_FILE="$(cd "$(dirname "$0")/.." && pwd)/.env"
umask 077
W="${WALLX_KEY:-$(awk 'NR==9' "$ENV_FILE" | tr -d '\r\n ')}"
D="${DEEPSEEK_KEY:-$(awk 'NR==1' "$ENV_FILE" | tr -d '\r\n ')}"
[ -n "$W" ] && [ -n "$D" ] || { echo "missing key(s)"; exit 1; }
printf '{"Authorization": "Bearer %s"}\n' "$W" > ~/.wallx_headers.json
printf '%s\n' "$D" > ~/.deepseek_key
chmod 600 ~/.wallx_headers.json ~/.deepseek_key
echo "wrote ~/.wallx_headers.json and ~/.deepseek_key (600)"

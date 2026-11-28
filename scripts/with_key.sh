#!/usr/bin/env bash
# 从指定的环境文件读取 DeepSeek 密钥后执行命令。
set -euo pipefail
ENV_FILE="${VCA_KEY_FILE:-${KEY_ENV_FILE:-}}"
: "${ENV_FILE:?Set VCA_KEY_FILE to your local credentials file}"
DEEPSEEK_API_KEY="$(grep '^PICO_DEEPSEEK_API_KEY=' "$ENV_FILE" | head -1 | cut -d= -f2- | tr -d '\r"'"'")"
[ -n "$DEEPSEEK_API_KEY" ] || { echo "PICO_DEEPSEEK_API_KEY not found in $ENV_FILE" >&2; exit 2; }
export DEEPSEEK_API_KEY
exec "$@"

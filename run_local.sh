#!/usr/bin/env bash
# 本机直接运行（无需 Docker）：./run_local.sh
set -euo pipefail
cd "$(dirname "$0")"
exec python3 -m flask --app app.web run --host 0.0.0.0 --port 8000

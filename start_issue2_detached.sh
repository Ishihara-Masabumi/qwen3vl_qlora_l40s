#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/home/ubuntu/qwen3vl_qlora_l40s"
LOG_DIR="${ROOT_DIR}/logs/issue2"
PID_FILE="${LOG_DIR}/runner.pid"

mkdir -p "${LOG_DIR}"

nohup bash "${ROOT_DIR}/run_issue2_detached.sh" > "${LOG_DIR}/runner.out" 2>&1 < /dev/null &
echo $! > "${PID_FILE}"
echo "Started issue #2 detached runner with PID $(cat "${PID_FILE}")"
echo "Logs: ${LOG_DIR}/runner.out"

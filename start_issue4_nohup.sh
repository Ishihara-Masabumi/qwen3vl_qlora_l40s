#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/home/ubuntu/qwen3vl_qlora_l40s"
LOG_DIR="${ROOT_DIR}/logs/issue4_full"
PID_FILE="${LOG_DIR}/runner.pid"

mkdir -p "${LOG_DIR}"

if [[ -f "${PID_FILE}" ]]; then
  OLD_PID="$(cat "${PID_FILE}")"
  if ps -p "${OLD_PID}" >/dev/null 2>&1; then
    echo "runner already running with PID ${OLD_PID}"
    exit 0
  fi
fi

nohup setsid bash "${ROOT_DIR}/run_issue4_pubtables_chain.sh" > "${LOG_DIR}/runner.out" 2>&1 < /dev/null &
NEW_PID=$!
echo "${NEW_PID}" > "${PID_FILE}"

echo "Started nohup runner with PID ${NEW_PID}"
echo "Logs: ${LOG_DIR}/runner.out"

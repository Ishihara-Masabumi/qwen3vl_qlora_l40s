#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/home/ubuntu/qwen3vl_qlora_l40s"
LOG_DIR="${ROOT_DIR}/logs/issue2_train_post"
PID_FILE="${LOG_DIR}/runner.pid"

if [[ -f "${PID_FILE}" ]]; then
  PID="$(cat "${PID_FILE}")"
  if ps -p "${PID}" >/dev/null 2>&1; then
    echo "runner_pid=${PID} status=running"
  else
    echo "runner_pid=${PID} status=stopped"
  fi
else
  echo "runner_pid=missing status=unknown"
fi

if [[ -f "${ROOT_DIR}/data/docvqa_train_full.jsonl" ]]; then
  wc -l "${ROOT_DIR}/data/docvqa_train_full.jsonl"
fi

for log_name in runner.out train.log post_eval.log; do
  log_path="${LOG_DIR}/${log_name}"
  if [[ -f "${log_path}" ]]; then
    echo "===== ${log_name} ====="
    tail -n 40 "${log_path}"
  fi
done

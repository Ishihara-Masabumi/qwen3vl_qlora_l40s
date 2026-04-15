#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/home/ubuntu/qwen3vl_qlora_l40s"
LOG_DIR="${ROOT_DIR}/logs/issue5"
PID_FILE="${LOG_DIR}/runner.pid"
TRAIN_LOG="${LOG_DIR}/train.log"
PREPARE_DONE_MARKER="${LOG_DIR}/prepare.done"

status="unknown"

if [[ -f "${PID_FILE}" ]]; then
  PID="$(cat "${PID_FILE}")"
  if ps -p "${PID}" >/dev/null 2>&1; then
    status="running"
  else
    status="stopped"
  fi
else
  PID="missing"
fi

if [[ "${status}" != "running" && -f "${TRAIN_LOG}" ]]; then
  now_epoch="$(date +%s)"
  train_log_epoch="$(stat -c %Y "${TRAIN_LOG}")"
  if (( now_epoch - train_log_epoch <= 120 )); then
    status="active_by_log"
  fi
fi

echo "runner_pid=${PID} status=${status}"

if [[ -f "${PREPARE_DONE_MARKER}" ]]; then
  echo "prepare_done_at=$(cat "${PREPARE_DONE_MARKER}")"
fi
if [[ -f "${ROOT_DIR}/data/textvqa_train_issue5.jsonl" ]]; then
  echo "train_line_count=$(wc -l < "${ROOT_DIR}/data/textvqa_train_issue5.jsonl")"
fi
if [[ -d "${ROOT_DIR}/data/textvqa_train_issue5_images" ]]; then
  echo "train_image_count=$(find "${ROOT_DIR}/data/textvqa_train_issue5_images" -maxdepth 1 -type f | wc -l)"
fi

latest_checkpoint="$(find "${ROOT_DIR}/outputs/textvqa_qlora_stage_issue5_8b_from_chartqa" -maxdepth 1 -type d -name 'checkpoint-*' 2>/dev/null | sort -V | tail -n 1 || true)"
if [[ -n "${latest_checkpoint}" ]]; then
  echo "latest_checkpoint=${latest_checkpoint}"
fi

for log_name in runner.out prepare.log baseline_eval.log train.log post_eval.log; do
  log_path="${LOG_DIR}/${log_name}"
  if [[ -f "${log_path}" ]]; then
    echo "===== ${log_name} ====="
    tail -n 40 "${log_path}"
  fi
done

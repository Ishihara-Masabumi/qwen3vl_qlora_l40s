#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/home/ubuntu/qwen3vl_qlora_l40s"
SESSION_NAME="qwen3vl_gradio"
LOG_FILE="${ROOT_DIR}/logs/gradio/gradio.log"

if tmux has-session -t "${SESSION_NAME}" 2>/dev/null; then
  echo "tmux_session=${SESSION_NAME} status=running"
  tmux list-panes -t "${SESSION_NAME}" -F 'pane_pid=#{pane_pid} pane_current_command=#{pane_current_command}'
else
  echo "tmux_session=${SESSION_NAME} status=stopped"
fi

if [[ -f "${LOG_FILE}" ]]; then
  echo "===== gradio.log ====="
  tail -n 40 "${LOG_FILE}"
fi

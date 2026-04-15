#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/home/ubuntu/qwen3vl_qlora_l40s"
SESSION_NAME="qwen3vl_gradio"
LOG_DIR="${ROOT_DIR}/logs/gradio"

mkdir -p "${LOG_DIR}"

if tmux has-session -t "${SESSION_NAME}" 2>/dev/null; then
  echo "tmux session ${SESSION_NAME} already exists"
  exit 0
fi

tmux new-session -d -s "${SESSION_NAME}" \
  "source /home/ubuntu/miniforge3/etc/profile.d/conda.sh && conda activate llm && cd ${ROOT_DIR} && python -u gradio_app.py > ${LOG_DIR}/gradio.log 2>&1"

echo "Started tmux session ${SESSION_NAME}"
echo "Attach with: tmux attach -t ${SESSION_NAME}"
echo "Log: ${LOG_DIR}/gradio.log"

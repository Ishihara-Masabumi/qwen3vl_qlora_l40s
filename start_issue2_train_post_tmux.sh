#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/home/ubuntu/qwen3vl_qlora_l40s"
SESSION_NAME="issue2_train_post"

if tmux has-session -t "${SESSION_NAME}" 2>/dev/null; then
  echo "tmux session ${SESSION_NAME} already exists"
  exit 0
fi

tmux new-session -d -s "${SESSION_NAME}" "cd ${ROOT_DIR} && bash run_issue2_train_post.sh"
echo "Started tmux session ${SESSION_NAME}"
echo "Attach with: tmux attach -t ${SESSION_NAME}"

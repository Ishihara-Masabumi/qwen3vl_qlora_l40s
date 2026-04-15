#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/home/ubuntu/qwen3vl_qlora_l40s"
SESSION_NAME="issue2_docvqa"

if tmux has-session -t "${SESSION_NAME}" 2>/dev/null; then
  echo "tmux_session=${SESSION_NAME} status=running"
  tmux list-panes -t "${SESSION_NAME}" -F 'pane_pid=#{pane_pid} pane_current_command=#{pane_current_command}'
  echo "===== recent pane output ====="
  tmux capture-pane -p -t "${SESSION_NAME}" | tail -n 40
else
  echo "tmux_session=${SESSION_NAME} status=stopped"
fi

if [[ -f "${ROOT_DIR}/data/docvqa_train_full.jsonl" ]]; then
  wc -l "${ROOT_DIR}/data/docvqa_train_full.jsonl"
fi

if [[ -d "${ROOT_DIR}/data/docvqa_train_full_images" ]]; then
  du -sh "${ROOT_DIR}/data/docvqa_train_full_images"
fi

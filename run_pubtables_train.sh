#!/usr/bin/env bash
set -euo pipefail

python train_qlora.py \
  --model-id Qwen/Qwen3-VL-8B-Instruct \
  --train-file data/pubtables_train_64.jsonl \
  --output-dir outputs/pubtables_qlora_stage_8b \
  --num-train-epochs 1 \
  --per-device-train-batch-size 1 \
  --gradient-accumulation-steps 8 \
  --learning-rate 1e-4 \
  --max-length 1536 \
  --max-pixels 1048576 \
  --logging-steps 1 \
  --save-steps 1000 \
  --num-workers 0 \
  --report-to none

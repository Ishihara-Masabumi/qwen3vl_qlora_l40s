#!/usr/bin/env bash
set -euo pipefail

python train_qlora.py \
  --model-id Qwen/Qwen3-VL-30B-A3B-Instruct \
  --train-file data/example_train.jsonl \
  --output-dir outputs/qwen3vl_qlora_l40s \
  --num-train-epochs 1 \
  --per-device-train-batch-size 1 \
  --gradient-accumulation-steps 8 \
  --learning-rate 1e-4 \
  --max-length 2048 \
  --max-pixels 1048576 \
  --logging-steps 1 \
  --save-steps 50 \
  --report-to none

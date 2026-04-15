#!/usr/bin/env bash
set -euo pipefail

python train_qlora.py \
  --model-id Qwen/Qwen3-VL-8B-Instruct \
  --train-file data/docvqa_train_256.jsonl \
  --output-dir outputs/docvqa_qlora_stage \
  --num-train-epochs 1 \
  --per-device-train-batch-size 1 \
  --gradient-accumulation-steps 8 \
  --learning-rate 1e-4 \
  --max-length 1536 \
  --max-pixels 1048576 \
  --logging-steps 1 \
  --save-steps 50 \
  --report-to none

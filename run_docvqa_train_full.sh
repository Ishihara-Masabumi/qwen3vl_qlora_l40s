#!/usr/bin/env bash
set -euo pipefail

python train_qlora.py \
  --model-id Qwen/Qwen3-VL-8B-Instruct \
  --train-file data/docvqa_train_full.jsonl \
  --output-dir outputs/docvqa_qlora_stage_full \
  --num-train-epochs 1 \
  --per-device-train-batch-size 1 \
  --gradient-accumulation-steps 8 \
  --learning-rate 1e-4 \
  --max-length 1536 \
  --max-pixels 1048576 \
  --logging-steps 10 \
  --save-steps 500 \
  --num-workers 0 \
  --report-to none

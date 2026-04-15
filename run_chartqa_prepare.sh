#!/usr/bin/env bash
set -euo pipefail

python prepare_chartqa.py \
  --dataset-id HuggingFaceM4/ChartQA \
  --split train \
  --max-samples 64 \
  --streaming \
  --output-jsonl data/chartqa_train_64.jsonl \
  --image-dir data/chartqa_train_64_images

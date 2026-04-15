#!/usr/bin/env bash
set -euo pipefail

python prepare_docvqa.py \
  --split train \
  --max-samples 256 \
  --streaming \
  --output-jsonl data/docvqa_train_256.jsonl \
  --image-dir data/docvqa_train_256_images

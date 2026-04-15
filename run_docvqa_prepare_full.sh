#!/usr/bin/env bash
set -euo pipefail

python prepare_docvqa.py \
  --split train \
  --streaming \
  --output-jsonl data/docvqa_train_full.jsonl \
  --image-dir data/docvqa_train_full_images

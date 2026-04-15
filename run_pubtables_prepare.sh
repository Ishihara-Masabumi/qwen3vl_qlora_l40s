#!/usr/bin/env bash
set -euo pipefail

python prepare_pubtables.py \
  --dataset-id ds4sd/PubTables-1M_OTSL \
  --split train \
  --max-samples 64 \
  --streaming \
  --output-jsonl data/pubtables_train_64.jsonl \
  --image-dir data/pubtables_train_64_images

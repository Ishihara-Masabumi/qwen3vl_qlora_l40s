#!/usr/bin/env bash
set -euo pipefail

python evaluate_pubtables.py \
  --model-id Qwen/Qwen3-VL-8B-Instruct \
  --dataset-id ds4sd/PubTables-1M_OTSL \
  --split val \
  --max-samples 4 \
  --streaming \
  --output-json outputs/pubtables/baseline_eval_8b.json \
  --device-map auto

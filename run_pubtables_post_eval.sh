#!/usr/bin/env bash
set -euo pipefail

python evaluate_pubtables.py \
  --model-id Qwen/Qwen3-VL-8B-Instruct \
  --adapter-path outputs/pubtables_qlora_stage_8b \
  --dataset-id ds4sd/PubTables-1M_OTSL \
  --split val \
  --max-samples 4 \
  --streaming \
  --output-json outputs/pubtables/post_eval_8b.json \
  --device-map auto

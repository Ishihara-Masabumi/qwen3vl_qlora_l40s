#!/usr/bin/env bash
set -euo pipefail

python evaluate_chartqa.py \
  --model-id Qwen/Qwen3-VL-8B-Instruct \
  --dataset-id HuggingFaceM4/ChartQA \
  --split test \
  --max-samples 8 \
  --streaming \
  --output-json outputs/chartqa/baseline_eval_8b.json \
  --device-map auto

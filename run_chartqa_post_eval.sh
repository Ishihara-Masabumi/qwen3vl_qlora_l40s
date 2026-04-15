#!/usr/bin/env bash
set -euo pipefail

python evaluate_chartqa.py \
  --model-id Qwen/Qwen3-VL-8B-Instruct \
  --adapter-path outputs/chartqa_qlora_stage_8b \
  --dataset-id HuggingFaceM4/ChartQA \
  --split test \
  --max-samples 8 \
  --streaming \
  --output-json outputs/chartqa/post_eval_8b.json \
  --device-map auto

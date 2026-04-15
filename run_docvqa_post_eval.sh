#!/usr/bin/env bash
set -euo pipefail

export HF_ENABLE_PARALLEL_LOADING=true
export HF_PARALLEL_LOADING_WORKERS=8

python evaluate_docvqa.py \
  --model-id Qwen/Qwen3-VL-8B-Instruct \
  --adapter-path outputs/docvqa_qlora_stage \
  --split validation \
  --max-samples 32 \
  --output-json outputs/docvqa/post_eval.json \
  --device-map auto \
  --streaming

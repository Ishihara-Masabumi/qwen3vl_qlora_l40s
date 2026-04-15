#!/usr/bin/env bash
set -euo pipefail

python smoke_test_inference.py \
  --model-id Qwen/Qwen3-VL-8B-Instruct \
  --prompt "Reply with exactly: OK"

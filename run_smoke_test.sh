#!/usr/bin/env bash
set -euo pipefail

python smoke_test_inference.py \
  --model-id Qwen/Qwen3-VL-30B-A3B-Instruct \
  --prompt "Reply with exactly: OK"

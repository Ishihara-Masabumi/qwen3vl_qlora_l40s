#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/home/ubuntu/qwen3vl_qlora_l40s"
LOG_DIR="${ROOT_DIR}/logs/issue2"

mkdir -p "${LOG_DIR}" "${ROOT_DIR}/outputs/docvqa"

source /home/ubuntu/miniforge3/etc/profile.d/conda.sh
conda activate llm
cd "${ROOT_DIR}"

echo "[issue2] started $(date -u +%Y-%m-%dT%H:%M:%SZ)"

HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python -u smoke_test_inference.py \
  --model-id Qwen/Qwen3-VL-8B-Instruct \
  --prompt "Reply with exactly: OK" \
  > "${LOG_DIR}/smoke_test.log" 2>&1

HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python -u evaluate_docvqa.py \
  --model-id Qwen/Qwen3-VL-8B-Instruct \
  --split validation \
  --output-json outputs/docvqa/baseline_eval_val_full_8b.json \
  --device-map auto \
  --streaming \
  > "${LOG_DIR}/baseline_eval.log" 2>&1

python -u prepare_docvqa.py \
  --split train \
  --streaming \
  --append \
  --output-jsonl data/docvqa_train_full.jsonl \
  --image-dir data/docvqa_train_full_images \
  > "${LOG_DIR}/prepare_train.log" 2>&1

HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python -u train_qlora.py \
  --model-id Qwen/Qwen3-VL-8B-Instruct \
  --train-file data/docvqa_train_full.jsonl \
  --output-dir outputs/docvqa_qlora_stage_full \
  --num-train-epochs 1 \
  --per-device-train-batch-size 1 \
  --gradient-accumulation-steps 8 \
  --learning-rate 1e-4 \
  --max-length 1536 \
  --max-pixels 1048576 \
  --logging-steps 10 \
  --save-steps 500 \
  --num-workers 0 \
  --report-to none \
  > "${LOG_DIR}/train.log" 2>&1

HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python -u evaluate_docvqa.py \
  --model-id Qwen/Qwen3-VL-8B-Instruct \
  --adapter-path outputs/docvqa_qlora_stage_full \
  --split validation \
  --output-json outputs/docvqa/post_eval_val_full_8b.json \
  --device-map auto \
  --streaming \
  > "${LOG_DIR}/post_eval.log" 2>&1

echo "[issue2] finished $(date -u +%Y-%m-%dT%H:%M:%SZ)"

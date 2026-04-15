#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/home/ubuntu/qwen3vl_qlora_l40s"
LOG_DIR="${ROOT_DIR}/logs/issue3"
OUTPUT_DIR="${ROOT_DIR}/outputs/chartqa_qlora_stage_full_from_docvqa"
BASELINE_JSON="${ROOT_DIR}/outputs/chartqa/baseline_eval_issue3_full_from_docvqa.json"
POST_JSON="${ROOT_DIR}/outputs/chartqa/post_eval_issue3_full_from_docvqa.json"
TRAIN_FILE="${ROOT_DIR}/data/chartqa_train_full.jsonl"
TRAIN_IMAGE_DIR="${ROOT_DIR}/data/chartqa_train_full_images"
START_ADAPTER="${ROOT_DIR}/outputs/docvqa_qlora_stage_full"
EXPECTED_TRAIN_SAMPLES=28299

mkdir -p "${LOG_DIR}" "${ROOT_DIR}/outputs/chartqa"

source /home/ubuntu/miniforge3/etc/profile.d/conda.sh
conda activate llm
cd "${ROOT_DIR}"

echo "[issue3] started $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "[issue3] issue=https://github.com/Ishihara-Masabumi/qwen3vl_qlora_l40s/issues/3"
echo "[issue3] start_adapter=${START_ADAPTER#${ROOT_DIR}/}"
echo "[issue3] output_dir=${OUTPUT_DIR#${ROOT_DIR}/}"
echo "[issue3] seed=42"
echo "[issue3] prepare_dataset=HuggingFaceM4/ChartQA"
echo "[issue3] prepare_split=train"
echo "[issue3] eval_dataset=HuggingFaceM4/ChartQA"
echo "[issue3] eval_split=test"
echo "[issue3] eval_max_samples=full"

current_line_count=0
current_image_count=0

if [[ -f "${TRAIN_FILE}" ]]; then
  current_line_count="$(wc -l < "${TRAIN_FILE}")"
fi
if [[ -d "${TRAIN_IMAGE_DIR}" ]]; then
  current_image_count="$(find "${TRAIN_IMAGE_DIR}" -maxdepth 1 -type f | wc -l)"
fi

if [[ "${current_line_count}" -eq "${EXPECTED_TRAIN_SAMPLES}" && "${current_image_count}" -eq "${EXPECTED_TRAIN_SAMPLES}" ]]; then
  echo "[issue3] prepare_skipped already_have_full_dataset"
else
  python -u prepare_chartqa.py \
    --dataset-id HuggingFaceM4/ChartQA \
    --split train \
    --streaming \
    --output-jsonl "${TRAIN_FILE#${ROOT_DIR}/}" \
    --image-dir "${TRAIN_IMAGE_DIR#${ROOT_DIR}/}" \
    > "${LOG_DIR}/prepare.log" 2>&1
fi

echo "[issue3] prepare_finished $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "[issue3] train_file=${TRAIN_FILE#${ROOT_DIR}/}"
echo "[issue3] train_line_count=$(wc -l < "${TRAIN_FILE}")"
echo "[issue3] train_image_count=$(find "${TRAIN_IMAGE_DIR}" -maxdepth 1 -type f | wc -l)"

if [[ -f "${BASELINE_JSON}" ]]; then
  echo "[issue3] baseline_eval_skipped existing_output=${BASELINE_JSON#${ROOT_DIR}/}"
else
  python -u evaluate_chartqa.py \
    --model-id Qwen/Qwen3-VL-8B-Instruct \
    --adapter-path "${START_ADAPTER#${ROOT_DIR}/}" \
    --dataset-id HuggingFaceM4/ChartQA \
    --split test \
    --streaming \
    --output-json "${BASELINE_JSON#${ROOT_DIR}/}" \
    --device-map auto \
    > "${LOG_DIR}/baseline_eval.log" 2>&1
fi

echo "[issue3] baseline_eval_finished $(date -u +%Y-%m-%dT%H:%M:%SZ)"

RESUME_CHECKPOINT=""
if compgen -G "${OUTPUT_DIR}/checkpoint-*" > /dev/null; then
  RESUME_CHECKPOINT="$(find "${OUTPUT_DIR}" -maxdepth 1 -type d -name 'checkpoint-*' | sort -V | tail -n 1)"
  echo "[issue3] resume_checkpoint=${RESUME_CHECKPOINT#${ROOT_DIR}/}"
fi

TRAIN_ARGS=()
if [[ -n "${RESUME_CHECKPOINT}" ]]; then
  TRAIN_ARGS+=(--resume-from-checkpoint "${RESUME_CHECKPOINT#${ROOT_DIR}/}")
fi

HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python -u train_qlora.py \
  --model-id Qwen/Qwen3-VL-8B-Instruct \
  --adapter-path "${START_ADAPTER#${ROOT_DIR}/}" \
  --train-file "${TRAIN_FILE#${ROOT_DIR}/}" \
  --output-dir "${OUTPUT_DIR#${ROOT_DIR}/}" \
  --num-train-epochs 1 \
  --per-device-train-batch-size 1 \
  --gradient-accumulation-steps 8 \
  --learning-rate 1e-4 \
  --max-length 1536 \
  --max-pixels 1048576 \
  --logging-steps 1 \
  --save-steps 1000 \
  --num-workers 0 \
  --seed 42 \
  --report-to none \
  "${TRAIN_ARGS[@]}" \
  > "${LOG_DIR}/train.log" 2>&1

echo "[issue3] train_finished $(date -u +%Y-%m-%dT%H:%M:%SZ)"

python -u evaluate_chartqa.py \
  --model-id Qwen/Qwen3-VL-8B-Instruct \
  --adapter-path "${OUTPUT_DIR#${ROOT_DIR}/}" \
  --dataset-id HuggingFaceM4/ChartQA \
  --split test \
  --streaming \
  --output-json "${POST_JSON#${ROOT_DIR}/}" \
  --device-map auto \
  > "${LOG_DIR}/post_eval.log" 2>&1

echo "[issue3] post_eval_finished $(date -u +%Y-%m-%dT%H:%M:%SZ)"

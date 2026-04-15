#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/home/ubuntu/qwen3vl_qlora_l40s"
LOG_DIR="${ROOT_DIR}/logs/issue5"
OUTPUT_DIR="${ROOT_DIR}/outputs/textvqa_qlora_stage_issue5_8b_from_chartqa"
BASELINE_JSON="${ROOT_DIR}/outputs/textvqa/baseline_eval_issue5_8b_from_chartqa.json"
POST_JSON="${ROOT_DIR}/outputs/textvqa/post_eval_issue5_8b_from_chartqa.json"
TRAIN_FILE="${ROOT_DIR}/data/textvqa_train_issue5.jsonl"
TRAIN_IMAGE_DIR="${ROOT_DIR}/data/textvqa_train_issue5_images"
START_ADAPTER="${ROOT_DIR}/outputs/chartqa_qlora_stage_full_from_docvqa"
PREPARE_DONE_MARKER="${LOG_DIR}/prepare.done"

DATASET_ID="lmms-lab/textvqa"
TRAIN_MAX_SAMPLES=30000
EVAL_MAX_SAMPLES=2000

mkdir -p "${LOG_DIR}" "${ROOT_DIR}/outputs/textvqa"

source /home/ubuntu/miniforge3/etc/profile.d/conda.sh
conda activate llm
cd "${ROOT_DIR}"

echo "[issue5] started $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "[issue5] issue=https://github.com/Ishihara-Masabumi/qwen3vl_qlora_l40s/issues/5"
echo "[issue5] start_adapter=${START_ADAPTER#${ROOT_DIR}/}"
echo "[issue5] output_dir=${OUTPUT_DIR#${ROOT_DIR}/}"
echo "[issue5] seed=42"
echo "[issue5] prepare_dataset=${DATASET_ID}"
echo "[issue5] prepare_split=train"
echo "[issue5] eval_dataset=${DATASET_ID}"
echo "[issue5] eval_split=validation"
echo "[issue5] eval_max_samples=${EVAL_MAX_SAMPLES}"
echo "[issue5] train_max_samples=${TRAIN_MAX_SAMPLES}"

current_line_count=0
current_image_count=0
if [[ -f "${TRAIN_FILE}" ]]; then
  current_line_count="$(wc -l < "${TRAIN_FILE}")"
fi
if [[ -d "${TRAIN_IMAGE_DIR}" ]]; then
  current_image_count="$(find "${TRAIN_IMAGE_DIR}" -maxdepth 1 -type f | wc -l)"
fi

if [[ -f "${PREPARE_DONE_MARKER}" && "${current_line_count}" -gt 0 && "${current_image_count}" -gt 0 ]]; then
  echo "[issue5] prepare_skipped existing_dataset lines=${current_line_count} images=${current_image_count}"
else
  rm -f "${PREPARE_DONE_MARKER}"
  python -u prepare_textvqa.py \
    --dataset-id "${DATASET_ID}" \
    --split train \
    --streaming \
    --max-samples "${TRAIN_MAX_SAMPLES}" \
    --output-jsonl "${TRAIN_FILE#${ROOT_DIR}/}" \
    --image-dir "${TRAIN_IMAGE_DIR#${ROOT_DIR}/}" \
    > "${LOG_DIR}/prepare.log" 2>&1
  date -u +%Y-%m-%dT%H:%M:%SZ > "${PREPARE_DONE_MARKER}"
fi

echo "[issue5] prepare_finished $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "[issue5] train_file=${TRAIN_FILE#${ROOT_DIR}/}"
echo "[issue5] train_line_count=$(wc -l < "${TRAIN_FILE}")"
echo "[issue5] train_image_count=$(find "${TRAIN_IMAGE_DIR}" -maxdepth 1 -type f | wc -l)"

if [[ -f "${BASELINE_JSON}" ]]; then
  echo "[issue5] baseline_eval_skipped existing_output=${BASELINE_JSON#${ROOT_DIR}/}"
else
  python -u evaluate_textvqa.py \
    --model-id Qwen/Qwen3-VL-8B-Instruct \
    --adapter-path "${START_ADAPTER#${ROOT_DIR}/}" \
    --dataset-id "${DATASET_ID}" \
    --split validation \
    --streaming \
    --max-samples "${EVAL_MAX_SAMPLES}" \
    --output-json "${BASELINE_JSON#${ROOT_DIR}/}" \
    --device-map auto \
    > "${LOG_DIR}/baseline_eval.log" 2>&1
fi

echo "[issue5] baseline_eval_finished $(date -u +%Y-%m-%dT%H:%M:%SZ)"

RESUME_CHECKPOINT=""
if compgen -G "${OUTPUT_DIR}/checkpoint-*" > /dev/null; then
  RESUME_CHECKPOINT="$(find "${OUTPUT_DIR}" -maxdepth 1 -type d -name 'checkpoint-*' | sort -V | tail -n 1)"
  echo "[issue5] resume_checkpoint=${RESUME_CHECKPOINT#${ROOT_DIR}/}"
fi

TRAIN_ARGS=()
if [[ -n "${RESUME_CHECKPOINT}" ]]; then
  TRAIN_ARGS+=(--resume-from-checkpoint "${RESUME_CHECKPOINT#${ROOT_DIR}/}")
fi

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

echo "[issue5] train_finished $(date -u +%Y-%m-%dT%H:%M:%SZ)"

python -u evaluate_textvqa.py \
  --model-id Qwen/Qwen3-VL-8B-Instruct \
  --adapter-path "${OUTPUT_DIR#${ROOT_DIR}/}" \
  --dataset-id "${DATASET_ID}" \
  --split validation \
  --streaming \
  --max-samples "${EVAL_MAX_SAMPLES}" \
  --output-json "${POST_JSON#${ROOT_DIR}/}" \
  --device-map auto \
  > "${LOG_DIR}/post_eval.log" 2>&1

echo "[issue5] post_eval_finished $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "[issue5] chain_done $(date -u +%Y-%m-%dT%H:%M:%SZ)"

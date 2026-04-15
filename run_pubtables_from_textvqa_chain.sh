#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/home/ubuntu/qwen3vl_qlora_l40s"
LOG_DIR="${ROOT_DIR}/logs/pubtables_from_textvqa"
OUTPUT_DIR="${ROOT_DIR}/outputs/pubtables_qlora_stage_from_textvqa"
BASELINE_JSON="${ROOT_DIR}/outputs/pubtables/baseline_eval_from_textvqa.json"
POST_JSON="${ROOT_DIR}/outputs/pubtables/post_eval_from_textvqa.json"
TRAIN_FILE="${ROOT_DIR}/data/pubtables_train_issue4_full.jsonl"
TRAIN_IMAGE_DIR="${ROOT_DIR}/data/pubtables_train_issue4_full_images"
START_ADAPTER="${ROOT_DIR}/outputs/textvqa_qlora_stage_issue5_8b_from_chartqa"
PREPARE_DONE_MARKER="${LOG_DIR}/prepare.done"

DATASET_ID="ds4sd/PubTables-1M_OTSL"
TRAIN_MAX_SAMPLES=100000
EVAL_MAX_SAMPLES=5000

mkdir -p "${LOG_DIR}" "${ROOT_DIR}/outputs/pubtables"

source /home/ubuntu/miniforge3/etc/profile.d/conda.sh
conda activate llm
cd "${ROOT_DIR}"

echo "[pubtables_from_textvqa] started $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "[pubtables_from_textvqa] chain=DocVQA->ChartQA->TextVQA->PubTables"
echo "[pubtables_from_textvqa] start_adapter=${START_ADAPTER#${ROOT_DIR}/}"
echo "[pubtables_from_textvqa] output_dir=${OUTPUT_DIR#${ROOT_DIR}/}"
echo "[pubtables_from_textvqa] seed=42"
echo "[pubtables_from_textvqa] prepare_dataset=${DATASET_ID}"
echo "[pubtables_from_textvqa] prepare_split=train"
echo "[pubtables_from_textvqa] eval_dataset=${DATASET_ID}"
echo "[pubtables_from_textvqa] eval_split=val"
echo "[pubtables_from_textvqa] eval_max_samples=${EVAL_MAX_SAMPLES}"
echo "[pubtables_from_textvqa] train_max_samples=${TRAIN_MAX_SAMPLES}"

# --- Prepare dataset (reuse issue4 data if already prepared) ---
current_line_count=0
current_image_count=0

if [[ -f "${TRAIN_FILE}" ]]; then
  current_line_count="$(wc -l < "${TRAIN_FILE}")"
fi
if [[ -d "${TRAIN_IMAGE_DIR}" ]]; then
  current_image_count="$(find "${TRAIN_IMAGE_DIR}" -maxdepth 1 -type f | wc -l)"
fi

if [[ "${current_line_count}" -gt 0 && "${current_image_count}" -gt 0 ]]; then
  echo "[pubtables_from_textvqa] prepare_skipped reusing_issue4_data lines=${current_line_count} images=${current_image_count}"
  date -u +%Y-%m-%dT%H:%M:%SZ > "${PREPARE_DONE_MARKER}"
elif [[ -f "${PREPARE_DONE_MARKER}" ]]; then
  echo "[pubtables_from_textvqa] prepare_skipped existing_marker"
else
  rm -f "${PREPARE_DONE_MARKER}"
  python -u prepare_pubtables.py \
    --dataset-id "${DATASET_ID}" \
    --split train \
    --streaming \
    --max-samples "${TRAIN_MAX_SAMPLES}" \
    --output-jsonl "${TRAIN_FILE#${ROOT_DIR}/}" \
    --image-dir "${TRAIN_IMAGE_DIR#${ROOT_DIR}/}" \
    > "${LOG_DIR}/prepare.log" 2>&1
  date -u +%Y-%m-%dT%H:%M:%SZ > "${PREPARE_DONE_MARKER}"
fi

echo "[pubtables_from_textvqa] prepare_finished $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "[pubtables_from_textvqa] train_file=${TRAIN_FILE#${ROOT_DIR}/}"
echo "[pubtables_from_textvqa] train_line_count=$(wc -l < "${TRAIN_FILE}")"
echo "[pubtables_from_textvqa] train_image_count=$(find "${TRAIN_IMAGE_DIR}" -maxdepth 1 -type f | wc -l)"

# --- Baseline evaluation (with TextVQA adapter, before PubTables training) ---
if [[ -f "${BASELINE_JSON}" ]]; then
  echo "[pubtables_from_textvqa] baseline_eval_skipped existing_output=${BASELINE_JSON#${ROOT_DIR}/}"
else
  python -u evaluate_pubtables.py \
    --model-id Qwen/Qwen3-VL-8B-Instruct \
    --adapter-path "${START_ADAPTER#${ROOT_DIR}/}" \
    --dataset-id "${DATASET_ID}" \
    --split val \
    --streaming \
    --max-samples "${EVAL_MAX_SAMPLES}" \
    --output-json "${BASELINE_JSON#${ROOT_DIR}/}" \
    --device-map auto \
    > "${LOG_DIR}/baseline_eval.log" 2>&1
fi

echo "[pubtables_from_textvqa] baseline_eval_finished $(date -u +%Y-%m-%dT%H:%M:%SZ)"

# --- Training (QLoRA, continuing from TextVQA adapter) ---
RESUME_CHECKPOINT=""
if compgen -G "${OUTPUT_DIR}/checkpoint-*" > /dev/null; then
  RESUME_CHECKPOINT="$(find "${OUTPUT_DIR}" -maxdepth 1 -type d -name 'checkpoint-*' | sort -V | tail -n 1)"
  echo "[pubtables_from_textvqa] resume_checkpoint=${RESUME_CHECKPOINT#${ROOT_DIR}/}"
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

echo "[pubtables_from_textvqa] train_finished $(date -u +%Y-%m-%dT%H:%M:%SZ)"

# --- Post-training evaluation ---
python -u evaluate_pubtables.py \
  --model-id Qwen/Qwen3-VL-8B-Instruct \
  --adapter-path "${OUTPUT_DIR#${ROOT_DIR}/}" \
  --dataset-id "${DATASET_ID}" \
  --split val \
  --streaming \
  --max-samples "${EVAL_MAX_SAMPLES}" \
  --output-json "${POST_JSON#${ROOT_DIR}/}" \
  --device-map auto \
  > "${LOG_DIR}/post_eval.log" 2>&1

echo "[pubtables_from_textvqa] post_eval_finished $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "[pubtables_from_textvqa] chain_done $(date -u +%Y-%m-%dT%H:%M:%SZ)"

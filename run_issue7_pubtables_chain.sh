#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/home/ubuntu/qwen3vl_qlora_l40s"
LOG_DIR="${ROOT_DIR}/logs/issue7"
OUTPUT_DIR="${ROOT_DIR}/outputs/pubtables_qlora_stage_issue7_8b_from_textvqa"
BASELINE_JSON="${ROOT_DIR}/outputs/pubtables/baseline_eval_issue7_8b_from_textvqa.json"
POST_JSON="${ROOT_DIR}/outputs/pubtables/post_eval_issue7_8b_from_textvqa.json"
TRAIN_FILE="${ROOT_DIR}/data/pubtables_train_issue4_full.jsonl"
TRAIN_IMAGE_DIR="${ROOT_DIR}/data/pubtables_train_issue4_full_images"
START_ADAPTER="${ROOT_DIR}/outputs/textvqa_qlora_stage_issue5_8b_from_chartqa"

DATASET_ID="ds4sd/PubTables-1M_OTSL"
EVAL_MAX_SAMPLES=100

mkdir -p "${LOG_DIR}" "${ROOT_DIR}/outputs/pubtables"

source /home/ubuntu/miniforge3/etc/profile.d/conda.sh
conda activate llm
cd "${ROOT_DIR}"

echo "[issue7] started $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "[issue7] issue=https://github.com/Ishihara-Masabumi/qwen3vl_qlora_l40s/issues/7"
echo "[issue7] start_adapter=${START_ADAPTER#${ROOT_DIR}/}"
echo "[issue7] output_dir=${OUTPUT_DIR#${ROOT_DIR}/}"
echo "[issue7] seed=42"
echo "[issue7] train_dataset=${DATASET_ID}"
echo "[issue7] train_file=${TRAIN_FILE#${ROOT_DIR}/}"
echo "[issue7] eval_dataset=${DATASET_ID}"
echo "[issue7] eval_split=val"
echo "[issue7] eval_max_samples=${EVAL_MAX_SAMPLES}"
echo "[issue7] train_samples=$(wc -l < "${TRAIN_FILE}")"

# ── Baseline evaluation ──
if [[ -f "${BASELINE_JSON}" ]]; then
  echo "[issue7] baseline_eval_skipped existing_output=${BASELINE_JSON#${ROOT_DIR}/}"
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

echo "[issue7] baseline_eval_finished $(date -u +%Y-%m-%dT%H:%M:%SZ)"

# ── Training ──
RESUME_CHECKPOINT=""
if compgen -G "${OUTPUT_DIR}/checkpoint-*" > /dev/null; then
  RESUME_CHECKPOINT="$(find "${OUTPUT_DIR}" -maxdepth 1 -type d -name 'checkpoint-*' | sort -V | tail -n 1)"
  echo "[issue7] resume_checkpoint=${RESUME_CHECKPOINT#${ROOT_DIR}/}"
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

echo "[issue7] train_finished $(date -u +%Y-%m-%dT%H:%M:%SZ)"

# ── Post evaluation ──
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

echo "[issue7] post_eval_finished $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "[issue7] chain_done $(date -u +%Y-%m-%dT%H:%M:%SZ)"

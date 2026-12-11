#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCHMARK="${1:?usage: run_suite.sh bright|coir|nanobeir|toolret}"
: "${MODEL_PATH:?Set MODEL_PATH}"
: "${BASE_MODEL:?Set BASE_MODEL}"
: "${OUTPUT_ROOT:?Set OUTPUT_ROOT}"
: "${CACHE_ROOT:?Set CACHE_ROOT}"

PYTHON="${PYTHON:-python3}"
MODEL_KIND="${MODEL_KIND:-checkpoint}"
MODEL_TAG="${MODEL_TAG:-$(basename "$MODEL_PATH")}"
OUTPUT_DIR="$OUTPUT_ROOT/$BENCHMARK/$MODEL_TAG"
CORPUS_CACHE_DIR="$CACHE_ROOT/corpus/$MODEL_TAG/$BENCHMARK"
mkdir -p "$OUTPUT_DIR" "$CORPUS_CACHE_DIR"

args=(
  --benchmark "$BENCHMARK"
  --model-path "$MODEL_PATH"
  --base-model "$BASE_MODEL"
  --model-kind "$MODEL_KIND"
  --output-dir "$OUTPUT_DIR"
  --cache-dir "$CACHE_ROOT/huggingface/datasets"
  --corpus-cache-dir "$CORPUS_CACHE_DIR"
  --device "${DEVICE:-cuda}"
  --query-max-length "${QUERY_MAX_LENGTH:-4096}"
  --passage-max-length "${PASSAGE_MAX_LENGTH:-2048}"
  --batch-size "${BATCH_SIZE:-32}"
  --passage-batch-size "${PASSAGE_BATCH_SIZE:-32}"
  --keep-corpus-cache
)

[[ -n "${TASK_FILTER:-}" ]] && args+=(--task-filter "$TASK_FILTER")
[[ -n "${SUMMARY_NAME:-}" ]] && args+=(--summary-name "$SUMMARY_NAME")
[[ "${LEGACY_QUERY_NO_SPACE:-0}" == 1 ]] || args+=(--trainer-query-space)
[[ "${ENABLE_RECOVERY:-1}" == 1 ]] && args+=(--recovery)
[[ "${ENABLE_COUPLING_SWEEP:-1}" == 1 ]] && args+=(--coupling-sweep)
[[ "${GPU_FAISS:-1}" == 1 ]] && args+=(--gpu-faiss)
[[ "${SKIP_TRAJECTORIES:-0}" == 1 ]] && args+=(--skip-trajectories)
[[ "${SKIP_COMPLETED:-0}" == 1 ]] && args+=(--skip-completed)
[[ -n "${DOCUMENT_INSTRUCTION:-}" ]] && args+=(--document-instruction "$DOCUMENT_INSTRUCTION")

exec "$PYTHON" "$HERE/standard_eval.py" "${args[@]}"

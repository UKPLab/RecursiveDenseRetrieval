#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATASET="${1:?usage: run_dataset.sh musique|fanoutqa|browsecomp}"
case "$DATASET" in musique|fanoutqa|browsecomp) ;; *) echo "unknown dataset: $DATASET" >&2; exit 2 ;; esac

: "${DATA_DIR:?Set DATA_DIR}" "${CHECKPOINT:?Set CHECKPOINT}" "${MODEL_TAG:?Set MODEL_TAG}"
: "${OUTPUT_DIR:?Set OUTPUT_DIR}" "${CACHE_DIR:?Set CACHE_DIR}"
PYTHON="${PYTHON:-python3}"
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen3-Embedding-8B}"

"$PYTHON" "$HERE/validate_data.py" --dataset "$DATASET" --data-dir "$DATA_DIR"

args=(
  --dataset "$DATASET"
  --data-dir "$DATA_DIR"
  --checkpoint "$CHECKPOINT"
  --model-tag "$MODEL_TAG"
  --output-dir "$OUTPUT_DIR"
  --cache-dir "$CACHE_DIR"
  --base-model "$BASE_MODEL"
  --encoder-type "${ENCODER_TYPE:-dataset552_raw}"
  --query-batch-size "${QUERY_BATCH_SIZE:-8}"
  --passage-batch-size "${PASSAGE_BATCH_SIZE:-64}"
  --query-max-length "${QUERY_MAX_LENGTH:-4096}"
  --passage-max-length "${PASSAGE_MAX_LENGTH:-512}"
  --tree-prompt-mode "${TREE_PROMPT_MODE:-fixed512}"
  --phase "${PHASE:-all}"
  --search-mode "${SEARCH_MODE:-standard}"
  --run-variant "${RUN_VARIANT:-training-contract}"
)
[[ "${SORT_FRONTIER:-0}" == 1 ]] && args+=(--sort-frontier)
[[ -n "${CONTEXT_HEADER:-}" ]] && args+=(--context-header "$CONTEXT_HEADER")
[[ -n "${LIMIT:-}" ]] && args+=(--limit "$LIMIT")

exec "$PYTHON" "$HERE/multihop_eval.py" "${args[@]}"

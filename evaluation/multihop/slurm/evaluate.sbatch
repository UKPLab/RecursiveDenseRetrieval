#!/usr/bin/env bash
#SBATCH --job-name=rdr-eval
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
set -euo pipefail

: "${RDR_EVAL_ROOT:?}" "${RDR_EVAL_PYTHON:?}" "${MODEL_TAG:?}" "${CHECKPOINT_STEP:?}" "${DATASET:?}"
ROOT="$RDR_EVAL_ROOT"
CHECKPOINT="$ROOT/checkpoints/$MODEL_TAG/checkpoint-$CHECKPOINT_STEP"
DATA_DIR="$ROOT/data/$DATASET"
[[ "$DATASET" == browsecomp ]] && DATA_DIR="$ROOT/data/browsecomp_exact"
RUN_TAG="$MODEL_TAG-checkpoint-$CHECKPOINT_STEP"

exec "$RDR_EVAL_PYTHON" "$ROOT/code/multihop/multihop_eval.py" \
  --dataset "$DATASET" --data-dir "$DATA_DIR" --checkpoint "$CHECKPOINT" \
  --model-tag "$RUN_TAG" --output-dir "$ROOT/results/latent/$DATASET/$RUN_TAG" \
  --cache-dir "$ROOT/cache" --base-model "$BASE_MODEL" \
  --encoder-type dataset552_raw --query-batch-size "${QUERY_BATCH_SIZE:-8}" \
  --passage-batch-size "${PASSAGE_BATCH_SIZE:-64}" --query-max-length 4096 \
  --passage-max-length 512 --tree-prompt-mode fixed512 --phase retrieve \
  --search-mode "${SEARCH_MODE:-standard}" --run-variant "${RUN_VARIANT:-training-contract}"

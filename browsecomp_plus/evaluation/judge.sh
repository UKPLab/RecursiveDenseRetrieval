#!/bin/bash
# Judge converted runs with the OFFICIAL BrowseComp-Plus evaluator, unchanged:
# scripts_evaluation/evaluate_run.py of github.com/texttron/BrowseComp-Plus at commit 0469490 (md5 01b18e4e…),
# judge Qwen/Qwen3-32B in vLLM, the BrowseComp grader prompt, thinking off, temperature 0.7, top-p 0.8, top-k 20,
# at most 4,096 output tokens (all the evaluator's defaults). Incomplete runs count as wrong. Evidence recall is computed
# over retrieved_docids against the official qrel_evidence.txt.
#
#   BCP_REPO=<BrowseComp-Plus checkout> BCP_QUERIES=<browsecomp_plus_decrypted.jsonl> bash judge.sh bcp_runs evals [labels...]
#   env: BCP_PYTHON (the python of the evaluator's environment; default: $BCP_REPO/.venv/bin/python), TP (tensor
#        parallel size, default 4: Qwen3-32B in bf16 on 4 GPUs)
# Files already judged are skipped, so a rerun after more results only judges the new queries.
set -eu
RUNS=$1; EVALS=$2; shift 2
PY=${BCP_PYTHON:-$BCP_REPO/.venv/bin/python}
mkdir -p "$EVALS"
LABELS=${@:-$(ls "$RUNS")}
for l in $LABELS; do
  echo "$(date '+%F %T') judging $l ($(ls "$RUNS/$l" | wc -l) files)"
  "$PY" "$BCP_REPO/scripts_evaluation/evaluate_run.py" --input_dir "$RUNS/$l" --eval_dir "$EVALS" \
    --ground_truth "$BCP_QUERIES" --qrel_evidence "$BCP_REPO/topics-qrels/qrel_evidence.txt" \
    --model Qwen/Qwen3-32B --tensor_parallel_size "${TP:-4}" > "$EVALS/judge_$l.log" 2>&1
  grep -E '^Accuracy|^Recall|^Calibration' "$EVALS/judge_$l.log" || true
done

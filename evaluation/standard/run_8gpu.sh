#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCHMARK="${1:?usage: run_8gpu.sh bright|coir|nanobeir|toolret}"

case "$BENCHMARK" in
  bright)
    filters=(
      "biology,earth_science" "economics,psychology" "robotics,stackoverflow"
      "sustainable_living,pony" "leetcode" "aops" "theoremqa_theorems"
      "theoremqa_questions"
    )
    ;;
  coir)
    filters=(
      "codefeedback-st" "CodeSearchNet-ccr-python" "codefeedback-mt"
      "CodeSearchNet-python,CodeSearchNet-javascript,apps,codetrans-dl"
      "CodeSearchNet-ccr-php,CodeSearchNet-ruby,cosqa,codetrans-contest"
      "CodeSearchNet-ccr-java,CodeSearchNet-go,stackoverflow-qa"
      "CodeSearchNet-php,CodeSearchNet-ccr-go,CodeSearchNet-ccr-ruby"
      "CodeSearchNet-java,CodeSearchNet-ccr-javascript,synthetic-text2sql"
    )
    ;;
  nanobeir)
    filters=(
      "NanoArguAna,NanoClimateFEVER" "NanoDBPedia,NanoFEVER"
      "NanoFiQA2018,NanoHotpotQA" "NanoMSMARCO,NanoNFCorpus"
      "NanoNQ,NanoQuoraRetrieval" "NanoSCIDOCS,NanoSciFact"
      "NanoTouche2020" ""
    )
    ;;
  toolret)
    filters=("ToolRet" "" "" "" "" "" "" "")
    ;;
  *) echo "unknown benchmark: $BENCHMARK" >&2; exit 2 ;;
esac

pids=()
for gpu in {0..7}; do
  [[ -n "${filters[$gpu]}" ]] || continue
  CUDA_VISIBLE_DEVICES="$gpu" TASK_FILTER="${filters[$gpu]}" \
    SUMMARY_NAME="summary-worker-$gpu.json" \
    bash "$HERE/run_suite.sh" "$BENCHMARK" &
  pids+=("$!")
done
wait "${pids[@]}"

MODEL_TAG="${MODEL_TAG:-$(basename "$MODEL_PATH")}"
"${PYTHON:-python3}" "$HERE/merge_results.py" \
  --benchmark "$BENCHMARK" --output-dir "$OUTPUT_ROOT/$BENCHMARK/$MODEL_TAG"


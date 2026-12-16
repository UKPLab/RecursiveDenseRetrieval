"""Summary table and paired tests from the official evaluator's output (the numbers in ../results).

    python summarize.py --runs bcp_runs --evals evals --out results [--labels a,b,...]

Reads evals/<label>/evaluation_summary.json and evals/<label>/*_eval.json (written by evaluate_run.py) and
bcp_runs/<label>/<query_id>.json (to_run_format.py: tool counts, exit status, tokens and $).
Writes:
  summary.json          per setup: n, accuracy_official, correct_official, recall, search_calls, get_document_calls,
                        calibration_error_as_computed, input_tokens_per_q, cached_share, output_tokens_per_q,
                        reasoning_share, usd_per_q, usd_total, exits
  paired_official.json  per pair of setups on their common queries: diff_points (accuracy of a minus b), se_points
                        (standard error of the per-question difference), won / lost (questions only a / only b got
                        right), sign_p (two-sided exact sign test on won vs lost)
  per_query.json        per setup and query id: correct (official judge), recall, search and get_document calls, exit
Rounding as in the published files: accuracies 2 decimals, calls 2, shares 3, $ per question 4, $ total 2.
"""
import argparse
import json
import math
import statistics as st
from itertools import combinations
from pathlib import Path


def sign_p(w, lost):
    n = w + lost
    k = min(w, lost)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--evals", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--labels", help="comma-separated; default: every directory in --evals")
    ap.add_argument("--pairs", help="a:b,c:d (default: every pair with the same LLM)")
    a = ap.parse_args()
    runs, evals, out = Path(a.runs), Path(a.evals), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    labels = a.labels.split(",") if a.labels else sorted(p.name for p in evals.iterdir() if p.is_dir())
    A, rows, model = {}, [], {}
    for label in labels:
        summ = json.loads((evals / label / "evaluation_summary.json").read_text())
        per = {}
        for f in (evals / label).glob("*_eval.json"):
            e = json.loads(f.read_text())
            qid = str(e["query_id"])
            run = json.loads((runs / label / f"{qid}.json").read_text())
            md = run["metadata"]
            model[label] = md["model"]
            per[qid] = {"correct": bool((e.get("judge_result") or {}).get("correct", False)),
                        "recall": (e.get("retrieval") or {}).get("recall"), "exit": md["exit_status"],
                        "api": md.get("api") or {}, "search": run["tool_call_counts"]["search"],
                        "get_document": run["tool_call_counts"]["get_document"]}
        A[label] = per
        n = len(per)
        c = sum(v["correct"] for v in per.values())
        api = lambda k: sum((v["api"] or {}).get(k, 0) for v in per.values())  # noqa: E731
        rows.append({"label": label, "n": n, "accuracy_official": round(100 * c / n, 2), "correct_official": c,
                     "recall": summ.get("Recall (%)"),
                     "search_calls": round(st.mean(v["search"] for v in per.values()), 2),
                     "get_document_calls": round(st.mean(v["get_document"] for v in per.values()), 2),
                     "calibration_error_as_computed": summ.get("Calibration Error (%)"),
                     "input_tokens_per_q": round(api("in") / n), "cached_share": round(api("cached") / max(1, api("in")), 3),
                     "output_tokens_per_q": round(api("out") / n),
                     "reasoning_share": round(api("reasoning") / max(1, api("out")), 3),
                     "usd_per_q": round(api("usd") / n, 4), "usd_total": round(api("usd"), 2),
                     "exits": {k: sum(1 for v in per.values() if v["exit"] == k) for k in sorted({v["exit"] for v in per.values()})}})
    if a.pairs:
        pairs = [tuple(p.split(":")) for p in a.pairs.split(",")]
    else:
        pairs = [(x, y) for x, y in combinations(labels, 2) if model.get(x) == model.get(y)]
    tests = []
    for x, y in pairs:
        qs = sorted(set(A[x]) & set(A[y]))
        d = [int(A[x][q]["correct"]) - int(A[y][q]["correct"]) for q in qs]
        w, lost = d.count(1), d.count(-1)
        tests.append({"a": x, "b": y, "n": len(qs), "diff_points": round(100 * st.mean(d), 2),
                      "se_points": round(100 * st.stdev(d) / math.sqrt(len(d)), 2), "won": w, "lost": lost, "sign_p": sign_p(w, lost)})
    (out / "summary.json").write_text(json.dumps(rows, indent=1))
    (out / "paired_official.json").write_text(json.dumps(tests, indent=1))
    (out / "per_query.json").write_text(json.dumps(
        {lab: {q: {k: v[k] for k in ("correct", "recall", "search", "get_document", "exit")}
               for q, v in sorted(A[lab].items(), key=lambda kv: int(kv[0]) if kv[0].isdigit() else kv[0])}
         for lab in labels}, indent=None))
    for r in rows:
        print(f"{r['label']}: {r['accuracy_official']}% of {r['n']} | recall {r['recall']}% | "
              f"search {r['search_calls']} + get_document {r['get_document_calls']} | ${r['usd_per_q']}/q")
    for t in tests:
        print(f"{t['a']} - {t['b']}: {t['diff_points']:+.2f} +- {t['se_points']:.2f} on {t['n']} "
              f"({t['won']}/{t['lost']}, sign test p = {t['sign_p']:.4f})")


if __name__ == "__main__":
    main()

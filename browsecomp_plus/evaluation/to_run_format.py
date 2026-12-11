"""Convert agent runs (agent/run.py) into the BrowseComp-Plus run format: one directory per setup, one JSON per query,
for the official evaluator (scripts_evaluation/evaluate_run.py).

    python to_run_format.py --out bcp_runs --label deepseek_pi_rdr_rseed --setup rdr_rseed \
        --model deepseek-v4-1-flash-1017 --harness "pi 1.4.0" runs/pi_main [runs/pi_rerun ...]

With several run directories, the first result of a query wins (later directories fill in missing queries).
RunnerError results are skipped. Per query (the fields evaluate_run.py reads):
  query_id
  status            "completed" if the agent ended on its own with a final text (exit Submitted or NoFinalAnswer),
                    else "incomplete" (45-min wall reached, crashed, or stopped by the token cap with no text):
                    the evaluator counts those wrong
  result            [{"type": "output_text", "output": <the agent's final text, in full>}]
  retrieved_docids  every document the agent was shown by a search: the seed (top 10 in the prompt, seeded setups)
                    and the results of every retrieve / recursive_retrieve / keyword_search call; documents opened with
                    get_document are not added (they are listed under metadata)
  tool_call_counts  {"search": retrieve + recursive_retrieve + keyword_search calls, "get_document": get_document calls}
  metadata          model, harness, setup, run, job_id, exit_status, seed doc ids, opened doc ids, elapsed_s, api
The output contains the agents' answers (benchmark text): keep it local.
"""
import argparse
import json
from pathlib import Path

SEARCH = ("retrieve", "recursive_retrieve", "keyword_search")


def final_text(run, r):
    """The agent's final text in full: pi's answer (trajectory JSON), OpenCode's last text event; else the stored tail."""
    jid = r["job_id"]
    pj = run / "trajectories" / f"{jid}.json"
    if pj.exists():
        try:
            return json.loads(pj.read_text()).get("answer") or r.get("submission") or ""
        except (OSError, json.JSONDecodeError):
            pass
    oj = run / "trajectories" / f"{jid}.jsonl"
    if oj.exists():
        texts = []
        for line in oj.read_text(errors="replace").splitlines():
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if ev.get("type") == "text" and isinstance((ev.get("part") or {}).get("text"), str):
                texts.append(ev["part"]["text"])
        if texts:
            return texts[-1]
    return r.get("submission") or ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="run directories of agent/run.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", required=True, help="name of the output directory, e.g. deepseek_pi_rdr_rseed")
    ap.add_argument("--setup", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--harness", required=True, help='e.g. "pi 1.4.0" or "OpenCode 1.19.3"')
    a = ap.parse_args()
    d = Path(a.out) / a.label
    d.mkdir(parents=True, exist_ok=True)
    seen = {}
    for run in map(Path, a.runs):
        for line in (run / "results.jsonl").read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r["setup"] != a.setup or r.get("exit_status") == "RunnerError" or r["qid"] in seen:
                continue
            seen[r["qid"]] = (run, r)
    for qid, (run, r) in seen.items():
        seed, found, opened, n_search, n_get = [], [], [], 0, 0
        tp = run / "traces" / f"{r['job_id']}.jsonl"
        if tp.exists():
            for line in tp.read_text().splitlines():
                t = json.loads(line)
                if t.get("tool") == "prefill":
                    seed += t.get("doc_ids") or []
                elif t.get("tool") in SEARCH:
                    n_search += 1
                    found += t.get("doc_ids") or []
                elif t.get("tool") == "get_document":
                    n_get += 1
                    opened += t.get("doc_ids") or []
        text = final_text(run, r)
        completed = r["exit_status"] in ("Submitted", "NoFinalAnswer") and bool(text.strip())
        rec = {
            "query_id": str(qid),
            "status": "completed" if completed else "incomplete",
            "result": [{"type": "output_text", "output": text}],
            "retrieved_docids": sorted(set(map(str, seed + found))),
            "tool_call_counts": {"search": n_search, "get_document": n_get},
            "metadata": {"model": a.model, "harness": a.harness, "setup": a.setup, "run": run.name, "job_id": r["job_id"],
                         "exit_status": r["exit_status"], "seed_docids": seed, "opened_docids": sorted(set(map(str, opened))),
                         "elapsed_s": r.get("elapsed_s"), "api": r.get("api")},
        }
        (d / f"{qid}.json").write_text(json.dumps(rec, ensure_ascii=False))
    print(f"{a.label}: {len(seen)} queries -> {d}")


if __name__ == "__main__":
    main()

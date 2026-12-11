"""Run agent jobs on BrowseComp-Plus: one job = one question, one setup, one harness (OpenCode or pi).

    python run.py --run-dir runs/pi_rdr --harness pi --setups rdr_rseed,qwen --queries browsecomp_plus_decrypted.jsonl \
        --model deepseek-v4-1-flash-1017 --llm-base-url 'http://127.0.0.1:8600/j/{run}/{job}/v1' [--usage-dir usage/] \
        [--qids 12,776 | --limit 10] [--conc 12]

Per job:
  1. seed (seeded setups): the top 10 documents of a first search for the full question (tools.seed_block)
  2. the task message (tools.build_prompt): the setup's tool note, the seed, the question, the answer format
  3. the agent, with the setup's tools from mcp_server.py as its only tools:
       opencode  OpenCode 1.19.3 headless (`opencode run`), its default system prompt and agent loop, in an empty
                 directory; all of OpenCode's own tools off except todowrite; output limit 32,768 tokens
       pi        pi 1.4.0 through pi_agent.mjs: its default system prompt and agent loop; max_tokens 32,000;
                 compaction on (reserve 32,768 tokens)
     no sampling parameters are sent (the endpoint's defaults); context window 131,072 tokens; 45-min wall per job
  4. one line in <run-dir>/results.jsonl: exit_status (Submitted = the answer contains "FINAL ANSWER"; NoFinalAnswer,
     TimeExceeded, Error, ExitCode<n>, RunnerError), the agent's final text, tool counts, and with --usage-dir the
     tokens and $ from usage_proxy.py's log
Files per job: traces/<job>.jsonl (every tool call: tool, arguments, returned doc ids), trajectories/<job>.json(l)
(the agent's full output), jobs/<job>/ (prompt, agent config). These contain benchmark text: keep them local.
A rerun with the same --run-dir skips the jobs that have a result (RunnerError results are retried).

Environment: RDR_URL, QWEN_URL, BM25_URL, DOC_URL (tools.py), LLM_API_KEY (only without the proxy),
OPENCODE_BIN (default `opencode`), NODE_BIN (default `node`; pi_agent.mjs needs pi and typebox installed next to it).
"""
import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from tools import SETUPS, WINDOW, Tracer, build_prompt, seed_block  # noqa: E402

LOCK = threading.Lock()
# OpenCode's own tools, all off: the MCP tools are the only way to the documents (todowrite stays allowed)
OC_OFF = ["bash", "read", "grep", "glob", "list", "edit", "write", "patch", "multiedit", "webfetch", "websearch",
          "codesearch", "task", "skill", "lsp", "question"]


def log(msg):
    print(f"{time.strftime('%F %T')} {msg}", flush=True)


def walk(o):
    if isinstance(o, dict):
        yield o
        for v in o.values():
            yield from walk(v)
    elif isinstance(o, list):
        for v in o:
            yield from walk(v)


# ---------------------------------------------------------------------------------------------------------------------
# OpenCode
# ---------------------------------------------------------------------------------------------------------------------
def opencode_config(a, job, base_url, mcp_command):
    return {
        "$schema": "https://opencode.ai/config.json",
        "provider": {"vllm": {"npm": "@ai-sdk/openai-compatible", "name": "endpoint",
                              "options": {"baseURL": base_url, "apiKey": "{env:LLM_API_KEY}", "timeout": False},
                              "models": {a.model: {"name": a.model, "tool_call": True, "temperature": True,
                                                   "limit": {"context": a.window, "output": a.out_tokens}}}}},
        "model": f"vllm/{a.model}", "small_model": f"vllm/{a.model}",
        "compaction": {"auto": True, "buffer": a.window // 4},
        "tool_output": {"max_bytes": 10000, "max_lines": 400},
        "permission": {"read": "deny", "grep": "deny", "glob": "deny", "list": "deny", "todowrite": "allow", "edit": "deny",
                       "webfetch": "deny", "websearch": "deny", "task": "deny", "question": "deny", "skill": "deny",
                       "lsp": "deny", "external_directory": "deny", "doom_loop": "allow", "bash": "deny"},
        "share": "disabled", "autoupdate": False, "snapshot": False,
        "mcp": {"retrieval": {"type": "local", "enabled": True, "command": mcp_command,
                              **({"environment": service_env()} if service_env() else {})}},
        "tools": {t: False for t in OC_OFF},
    }


def run_opencode(a, job, prompt, base_url, mcp_command, run):
    jid = job["job_id"]
    jd = run / "jobs" / jid
    sb = jd / "sandbox"
    for d in ("home", "data", "config", "state", "tmp"):
        (jd / d).mkdir(parents=True, exist_ok=True)
    (sb / "corpus").mkdir(parents=True, exist_ok=True)        # an empty, read-only directory (as in the runs)
    os.chmod(sb / "corpus", 0o555)
    (jd / "opencode.json").write_text(json.dumps(opencode_config(a, job, base_url, mcp_command), indent=1))
    oc = shutil.which(a.opencode) or a.opencode
    env = {"PATH": f"{Path(oc).parent}:/usr/local/bin:/usr/bin:/bin", "HOME": str(jd / "home"),
           "XDG_DATA_HOME": str(jd / "data"), "XDG_CONFIG_HOME": str(jd / "config"), "XDG_STATE_HOME": str(jd / "state"),
           "TMPDIR": str(jd / "tmp"), "OPENCODE_CONFIG": str(jd / "opencode.json"), "OPENCODE_DISABLE_AUTOUPDATE": "1",
           "OPENCODE_DISABLE_LSP_DOWNLOAD": "1", "LANG": "C.UTF-8", "TERM": "dumb",
           "LLM_API_KEY": os.environ.get("LLM_API_KEY", "none"), **service_env()}
    traj = run / "trajectories" / f"{jid}.jsonl"
    with open(traj, "w") as out, open(jd / "stderr.log", "w") as err:
        p = subprocess.Popen([oc, "run", "--pure", "--format", "json", "--dir", str(sb), "-m", f"vllm/{a.model}", "--auto",
                              prompt], cwd=str(sb), env=env, stdout=out, stderr=err, stdin=subprocess.DEVNULL,
                             start_new_session=True)
        try:
            rc = p.wait(timeout=a.wall_min * 60)
            status = "Finished" if rc == 0 else f"ExitCode{rc}"
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
            status = "TimeExceeded"
    texts, tools = [], {}
    for line in traj.read_text(errors="replace").splitlines():
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("type") == "tool_use":
            t = (ev.get("part") or {}).get("tool", "?")
            tools[t] = tools.get(t, 0) + 1
        for d in walk(ev):
            if d.get("type") == "text" and isinstance(d.get("text"), str):
                texts.append(d["text"])
    final = texts[-1] if texts else ""
    for d in (jd / "config/opencode/node_modules", jd / "home/.npm"):          # OpenCode's package caches
        shutil.rmtree(d, ignore_errors=True)
    return {"exit_status": "Submitted" if "FINAL ANSWER" in final.upper() else (
        status if status != "Finished" else "NoFinalAnswer"), "submission": final[-4000:],
        "n_steps": sum(tools.values()), "tool_counts": tools}


# ---------------------------------------------------------------------------------------------------------------------
# pi
# ---------------------------------------------------------------------------------------------------------------------
def run_pi(a, job, prompt, base_url, mcp_command, run):
    jid = job["job_id"]
    jd = run / "jobs" / jid
    for d in ("home", "tmp", "agent", "cwd"):
        (jd / d).mkdir(parents=True, exist_ok=True)
    out = run / "trajectories" / f"{jid}.json"
    spec = {"job_id": jid, "setup": job["setup"], "prompt": prompt, "cwd": str(jd / "cwd"), "agent_dir": str(jd / "agent"),
            "out": str(out), "model": a.model, "window": a.window, "max_tokens": a.max_tokens,
            "compaction_reserve": a.compaction_reserve, "base_url": base_url, "wall_s": a.wall_min * 60,
            "mcp_command": mcp_command}
    (jd / "spec.json").write_text(json.dumps(spec))
    node = shutil.which(a.node) or a.node
    env = {"PATH": f"{Path(node).parent}:/usr/bin:/bin", "HOME": str(jd / "home"), "TMPDIR": str(jd / "tmp"),
           "PI_CODING_AGENT_DIR": str(jd / "agent"), "PI_OFFLINE": "1", "PI_SKIP_VERSION_CHECK": "1", "PI_TELEMETRY": "0",
           "NODE_OPTIONS": "--max-old-space-size=8192", "LANG": "C.UTF-8", "TERM": "dumb",
           "LLM_API_KEY": os.environ.get("LLM_API_KEY", "none"), **service_env()}
    with open(jd / "stdout.log", "w") as so, open(jd / "stderr.log", "w") as se:
        p = subprocess.Popen([node, str(HERE / "pi_agent.mjs"), str(jd / "spec.json")], cwd=str(jd / "cwd"), env=env,
                             stdout=so, stderr=se, stdin=subprocess.DEVNULL, start_new_session=True)
        try:
            rc = p.wait(timeout=a.wall_min * 60 + 180)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
            rc = None
    if not out.exists():
        err = (jd / "stderr.log").read_text(errors="replace")[-1500:]
        if rc is not None:
            raise RuntimeError(f"pi wrote no trajectory (rc={rc}): {err}")
        return {"exit_status": "TimeExceeded", "stopped_reason": "killed", "submission": "", "n_steps": 0, "error": err}
    d = json.loads(out.read_text())
    ans, stop = d.get("answer") or "", d.get("stop")
    return {"exit_status": "Submitted" if "FINAL ANSWER" in ans.upper() else (
                "TimeExceeded" if stop == "wall" else ("Error" if stop == "error" else "NoFinalAnswer")),
            "submission": ans[-4000:], "stopped_reason": stop, "n_steps": d.get("tool_calls"), "n_turns": d.get("turns"),
            "n_tool_errors": d.get("tool_errors"), "tool_counts": d.get("by_tool"),
            "max_input_tokens": d.get("max_input_tokens"), "error": d.get("error")}


# ---------------------------------------------------------------------------------------------------------------------
# Jobs
# ---------------------------------------------------------------------------------------------------------------------
def service_env():
    return {k: os.environ[k] for k in ("RDR_URL", "QWEN_URL", "BM25_URL", "DOC_URL") if os.environ.get(k)}


def api_usage(usage_dir, run_name, jid):
    """Requests, tokens and $ of one job from usage_proxy.py's log."""
    s = {"requests": 0, "errors": 0, "in": 0, "cached": 0, "out": 0, "reasoning": 0, "usd": 0.0}
    try:
        for line in open(Path(usage_dir) / "api" / run_name / f"{jid}.jsonl"):
            r = json.loads(line)
            s["requests"] += 1
            s["errors"] += int(r["status"] != 200)
            for k in ("in", "cached", "out", "reasoning"):
                s[k] += r["tokens"][k]
            s["usd"] += r["usd"]
    except OSError:
        return None
    s["usd"] = round(s["usd"], 5)
    return s


def run_job(a, job, run):
    jid, t0 = job["job_id"], time.time()
    res = {k: job[k] for k in ("job_id", "setup", "harness", "qid")}
    try:
        trace = run / "traces" / f"{jid}.jsonl"
        trace.unlink(missing_ok=True)
        qf = trace.with_suffix(".question.txt")
        qf.write_text(job["question"])
        seed = seed_block(job["setup"], job["question"], Tracer(str(trace)))
        prompt = build_prompt(job["setup"], job["question"], seed, a.window)
        (run / "jobs" / jid).mkdir(parents=True, exist_ok=True)
        (run / "jobs" / jid / "prompt.txt").write_text(prompt)
        mcp_command = [sys.executable, str(HERE / "mcp_server.py"), "--setup", job["setup"], "--question-file", str(qf),
                       "--trace", str(trace)]
        base_url = a.llm_base_url.format(run=run.name, job=jid)
        harness = run_opencode if job["harness"] == "opencode" else run_pi
        res.update(harness(a, job, prompt, base_url, mcp_command, run))
    except Exception:  # noqa: BLE001
        res.update(exit_status="RunnerError", error=traceback.format_exc()[-1500:])
    res["elapsed_s"] = round(time.time() - t0, 1)
    if a.usage_dir:
        res["api"] = api_usage(a.usage_dir, run.name, jid)
    with LOCK, open(run / "results.jsonl", "a") as f:
        f.write(json.dumps(res) + "\n")
    log(f"done {jid}: {res.get('exit_status')}, {res.get('n_steps')} tool calls, {res['elapsed_s']} s")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--harness", required=True, choices=["opencode", "pi"])
    ap.add_argument("--setups", required=True, help=f"comma-separated, of {sorted(SETUPS)}")
    ap.add_argument("--queries", required=True, help="the decrypted BrowseComp-Plus queries (JSONL: query_id, query)")
    ap.add_argument("--qids", help="comma-separated query ids (default: all, in file order)")
    ap.add_argument("--limit", type=int, help="only the first n questions")
    ap.add_argument("--model", required=True, help="model id at the endpoint, e.g. deepseek-v4-1-flash-1017")
    ap.add_argument("--llm-base-url", required=True,
                    help="OpenAI-compatible base URL; {run} and {job} are filled in (usage_proxy.py: "
                         "http://127.0.0.1:8600/j/{run}/{job}/v1)")
    ap.add_argument("--usage-dir", help="usage_proxy.py's --dir: adds tokens and $ to each result")
    ap.add_argument("--conc", type=int, default=12)
    ap.add_argument("--wall-min", type=int, default=45)
    ap.add_argument("--window", type=int, default=WINDOW)
    ap.add_argument("--out-tokens", type=int, default=32768, help="OpenCode's output limit")
    ap.add_argument("--max-tokens", type=int, default=32000, help="pi's max_tokens")
    ap.add_argument("--compaction-reserve", type=int, default=32768, help="pi")
    ap.add_argument("--opencode", default=os.environ.get("OPENCODE_BIN", "opencode"))
    ap.add_argument("--node", default=os.environ.get("NODE_BIN", "node"))
    a = ap.parse_args()
    setups = a.setups.split(",")
    assert all(s in SETUPS for s in setups), f"unknown setup in {setups}; known: {sorted(SETUPS)}"
    qs = [json.loads(line) for line in open(a.queries) if line.strip()]
    qs = [{"qid": str(q["query_id"]), "question": q["query"]} for q in qs]
    if a.qids:
        by = {q["qid"]: q for q in qs}
        qs = [by[x] for x in a.qids.split(",")]
    if a.limit:
        qs = qs[:a.limit]
    # jobs alternate between setups question by question, so a run stopped early stays paired
    jobs = [{"job_id": f"{a.harness}_{s}__{q['qid']}", "setup": s, "harness": a.harness, **q} for q in qs for s in setups]
    run = Path(a.run_dir).resolve()
    for d in ("traces", "trajectories", "jobs"):
        (run / d).mkdir(parents=True, exist_ok=True)
    done = set()
    if (run / "results.jsonl").exists():
        done = {r["job_id"] for r in map(json.loads, (run / "results.jsonl").read_text().splitlines())
                if r.get("exit_status") != "RunnerError"}
    todo = [j for j in jobs if j["job_id"] not in done]
    log(f"{run.name}: {len(todo)} of {len(jobs)} jobs to run ({len(qs)} questions x {setups}), harness {a.harness}, "
        f"model {a.model}, {a.conc} at a time")
    with ThreadPoolExecutor(a.conc) as ex:
        for j in todo:
            ex.submit(run_job, a, j, run)
    log("finished")


if __name__ == "__main__":
    main()

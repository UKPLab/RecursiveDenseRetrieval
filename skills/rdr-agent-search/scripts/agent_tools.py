#!/usr/bin/env python3
"""RDR as an agent's search tool, exactly as in our BrowseComp-Plus agent runs (part of the rdr-agent-search skill).
Standard library only; the tools call rdr_service.py (and, for keyword_search, a BM25 service) over HTTP.

    python agent_tools.py prepare --question-file q.txt --out task/ [--bm25] [--no-seed] [--intro "..."]
        writes task/prompt.txt (the task message with the seed), task/opencode.json, task/claude_mcp.json and,
        with --pi-base-url and --pi-model, task/pi_spec.json for pi_agent.mjs
    python agent_tools.py mcp --question-file q.txt [--bm25] [--trace calls.jsonl]
        the MCP server (stdio) of one task; the client configs written by `prepare` start it
    python agent_tools.py call --question-file q.txt TOOL '{"arg": ...}' [--bm25]
        run one tool call and print what the agent would see

Tools (the texts are in this file, word for word as in the runs):
  recursive_retrieve(hypothesis_doc_id?, top_k=5)  RDR's multi-hop tree for the task's question, which is loaded at
                                                   start, so the agent never retypes or shortens it
  retrieve(query, top_k=5)                         RDR's single-hop tree for a complete question of the agent's own
  keyword_search(query, top_k=5)                   with --bm25: BM25 with Lucene query syntax
  get_document(doc_id)                             the whole document (up to 60,000 characters)
Environment: RDR_URL (default http://127.0.0.1:8310), BM25_URL (default http://127.0.0.1:8320).
"""
import argparse
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

RDR_URL = os.environ.get("RDR_URL", "http://127.0.0.1:8310")
BM25_URL = os.environ.get("BM25_URL", "http://127.0.0.1:8320")
SEED_K, CLIP_DOC = 10, 60000
SEED_INTRO = "Results of a first search for the question:"

# ---------------------------------------------------------------------------------------------- what the agent sees
MULTIHOP_ROOT = "Retrieve the first document needed to begin answering this multi-hop question."
CONTINUATION = ("Given the question and the documents already retrieved, retrieve the next document needed to "
                "continue answering it.")
SINGLE_ROOT = "Given a question, retrieve relevant documents that best answer the question"
TOPK_SCHEMA = {"type": "integer", "description": "Number of results to return (default 5, max 20).", "default": 5}
DESC = {
    "recursive_retrieve": (
        "Recursive dense retrieval (RDR) for the question you are answering. RDR is a contextual encoder: it reads the "
        "question together with documents already retrieved and retrieves the document needed next. The question is "
        "already loaded word for word, so you never type it. Every call runs a complete recursive search (4 hops with 3 "
        "branches per hop, each hop given the question and the documents before it) and returns the best-ranked "
        "documents of the whole search, with their document id, title, source type and text.\n"
        "- Without hypothesis_doc_id the search starts from the question alone. RDR is instructed: "
        f'"{MULTIHOP_ROOT}"\n'
        "- With hypothesis_doc_id the search starts from the question plus that one document, taken as already "
        "retrieved: a document you believe is a step of the evidence chain. RDR is instructed: "
        f"\"{CONTINUATION}\" If your hypothesis is right, the documents that come next in the chain rank high. The "
        "document you pass is not returned again.\n"
        "Use get_document to read a whole document."),
    "retrieve": (
        "Retrieval with the same recursive dense retriever (RDR) for a question of your own, which replaces the "
        "question you are answering for this search. RDR was trained on questions: write one complete, self-contained "
        "question in natural language with every detail you know (names, dates, places), not keywords. RDR is "
        f'instructed: "{SINGLE_ROOT}" and searches recursively: in each further round it treats the documents '
        "retrieved before as possible distractors or partial matches and retrieves documents that fully answer the "
        "question (4 rounds with 3 branches). Returns the best-ranked documents with their document id, title, source "
        "type and text. Use get_document to read a whole document."),
    "keyword_search": (
        "Keyword search (BM25, Apache Lucene) over the same documents. It matches words, not meaning: give distinctive "
        "keywords, names, numbers or exact phrases, not a question in natural language. Query syntax (Lucene):\n"
        "- several words: documents containing any of them, ranked by BM25 (more matching words and rarer words rank "
        "higher)\n"
        '- "exact phrase": these words next to each other in this order; "word1 word2"~5: both words within 5 words '
        "of each other\n"
        "- AND, OR, NOT (in capitals), or +word (must contain) and -word (must not contain); group with parentheses, "
        'e.g. (Oxford OR Cambridge) AND "first edition" -review\n'
        "- wildcards: technolog* (any ending), wom?n (one character); fuzzy match: Smyth~ (similar spellings)\n"
        '- title:word or title:"exact phrase": match in the page title only\n'
        "Letter case does not matter, and words are reduced to their stem (bread, breads and bread's all match). "
        "Returns the best-ranked documents with their document id, title, source type and the passage that matches the "
        "query best. Use get_document to read a whole document."),
    "get_document": "Return the full text of one document by its document id.",
}
SCHEMA = {
    "recursive_retrieve": {"type": "object", "properties": {
        "hypothesis_doc_id": {"type": "string",
                              "description": "Optional: the id of one document you believe is a step of the "
                                             "question's evidence chain. Leave it out to search from the question "
                                             "alone."},
        "top_k": TOPK_SCHEMA}, "required": []},
    "retrieve": {"type": "object", "properties": {
        "query": {"type": "string", "description": "One complete, self-contained question in natural language "
                                                   "(not keywords)."},
        "top_k": TOPK_SCHEMA}, "required": ["query"]},
    "keyword_search": {"type": "object", "properties": {
        "query": {"type": "string", "description": 'Keywords and Lucene operators, e.g. "exact phrase" AND name (see '
                                                   "the tool description)."},
        "top_k": TOPK_SCHEMA}, "required": ["query"]},
    "get_document": {"type": "object", "properties": {"doc_id": {"type": "string"}}, "required": ["doc_id"]},
}
NOTE = {
    "recursive_retrieve": "`recursive_retrieve` (recursive dense retrieval for this question, from the question alone "
                          "or from the question plus documents you believe are part of its evidence chain; it returns "
                          "documents with their document id)",
    "retrieve": "`retrieve` (the same recursive retriever for a complete question of your own; it returns documents "
                "with their document id)",
    "keyword_search": "`keyword_search` (BM25 keyword search with Lucene syntax: \"exact phrases\", AND / OR / NOT, "
                      "wildcards; it returns documents with their document id)",
    "get_document": "`get_document` (read one document by its id)",
}
PROMPT = """The collection holds {intro}, one document per id.
You search it with the tools {tools}.
Answer the question below using only these documents.

{seed}Question:
{question}

Rules: do not use the internet.
Your context window is {window} tokens, so read selectively.
When you are done, end with your final answer in exactly this form:
FINAL ANSWER: <the answer>
EVIDENCE: <the document ids it rests on>"""


def tool_names(bm25):
    return ["recursive_retrieve", "retrieve"] + (["keyword_search"] if bm25 else []) + ["get_document"]


def tool_list(bm25):
    return [{"name": t, "description": DESC[t], "inputSchema": SCHEMA[t]} for t in tool_names(bm25)]


def build_prompt(question, seed_block, bm25, intro, window=131072):
    names = [NOTE[t] for t in tool_names(bm25)]
    tools = ", ".join(names[:-1]) + " and " + names[-1]
    return PROMPT.format(intro=intro, tools=tools, seed=seed_block + "\n\n" if seed_block else "", question=question,
                         window=f"{window:,}")


def format_hits(hits):
    return "\n\n".join(f"[{i + 1}] doc_id: {h['doc_id']} | {h.get('modality', '')} | {h.get('title', '')}\n{h.get('text', '')}"
                       for i, h in enumerate(hits))


# ------------------------------------------------------------------------------------------------ what each tool does
class InputError(ValueError):
    """Bad input from the agent; it sees "error: <message>"."""


def post(url, path, body, timeout=900):
    req = urllib.request.Request(url + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            msg = json.loads(e.read()).get("error", str(e))
        except Exception:  # noqa: BLE001
            msg = str(e)
        if e.code == 400:
            raise InputError(msg) from None
        raise RuntimeError(f"HTTP {e.code} from {path}: {msg}") from None


def clamp_k(k, default=5):
    try:
        return max(1, min(20, int(k if k is not None else default)))
    except (TypeError, ValueError):
        return default


def norm_ids(v):
    if v is None or v == "":
        return []
    if isinstance(v, str):
        t = v.strip()
        if t.startswith("["):
            try:
                v = json.loads(t)
            except json.JSONDecodeError:
                v = [t]
        else:
            v = [t]
    if not isinstance(v, (list, tuple)):
        v = [v]
    return [str(x) for x in v if str(x).strip()]


def distinct(hits, k):
    seen, out = set(), []
    for h in hits:
        if h["doc_id"] in seen:
            continue
        seen.add(h["doc_id"])
        out.append(h)
        if len(out) == k:
            break
    return out


class Tracer:
    def __init__(self, path):
        self.path, self.lock = path, threading.Lock()

    def write(self, tool, args, doc_ids, **extra):
        if self.path:
            with self.lock, open(self.path, "a") as f:
                f.write(json.dumps({"t": time.time(), "tool": tool, "args": args, "doc_ids": list(doc_ids), **extra}) + "\n")


class Tools:
    def __init__(self, question, tracer):
        self.question, self.tr = str(question).strip(), tracer

    def _traced(self, tool, args, fn):
        t0 = time.time()
        try:
            hits = fn()
        except InputError as e:
            self.tr.write(tool, args, [], error=str(e)[:500], error_kind="input")
            raise
        except Exception as e:  # noqa: BLE001
            self.tr.write(tool, args, [], error=f"{type(e).__name__}: {e}"[:500], error_kind="service")
            raise
        self.tr.write(tool, args, [h["doc_id"] for h in hits], ms=int(1000 * (time.time() - t0)))
        return hits

    def recursive_retrieve(self, hypothesis_doc_id=None, top_k=5, extra=None):
        k = clamp_k(top_k)
        args = {"hypothesis_doc_id": hypothesis_doc_id, "top_k": k, **({"extra": extra} if extra else {})}

        def run():
            if extra:
                raise InputError(f"recursive_retrieve takes only hypothesis_doc_id and top_k (the question is already "
                                 f"loaded), got {sorted(extra)}; for a question of your own use retrieve")
            ids = list(dict.fromkeys(norm_ids(hypothesis_doc_id)))
            if len(ids) > 1:
                raise InputError(f"hypothesis_doc_id takes one document id, got {len(ids)}")
            if not ids:
                return distinct(post(RDR_URL, "/multihop", {"query": self.question, "top_k": 3 * k}), k)
            hits = post(RDR_URL, "/multihop_from_doc", {"query": self.question, "seed_doc_ids": ids, "top_k": 3 * k + 1})
            return distinct([h for h in hits if h["doc_id"] not in set(ids)], k)

        return self._traced("recursive_retrieve", args, run)

    def retrieve(self, query, top_k=5):
        k, q = clamp_k(top_k), str(query if query is not None else "").strip()

        def run():
            if not q:
                raise InputError("query is empty")
            return distinct(post(RDR_URL, "/singlehop", {"query": q, "top_k": 3 * k}), k)

        return self._traced("retrieve", {"query": query, "top_k": k}, run)

    def keyword_search(self, query, top_k=5):
        k, q = clamp_k(top_k), str(query if query is not None else "").strip()

        def run():
            if not q:
                raise InputError("query is empty")
            return post(BM25_URL, "/search", {"query": q, "top_k": k})[:k]

        return self._traced("keyword_search", {"query": query, "top_k": k}, run)

    def get_document(self, doc_id):
        d = post(RDR_URL, "/doc", {"doc_id": str(doc_id)})
        self.tr.write("get_document", {"doc_id": doc_id}, [str(d.get("doc_id", doc_id))])
        return {"doc_id": str(d.get("doc_id", doc_id)), "modality": str(d.get("modality", "")),
                "text": (d.get("text") or "")[:CLIP_DOC]}


def call(T, name, args):
    """One tool call -> the text the agent sees."""
    if name == "get_document":
        did = args.get("doc_id", args.get("document_id", args.get("id")))
        if did is None:
            raise KeyError("doc_id")
        d = T.get_document(did)
        return f"doc_id: {d['doc_id']} | {d['modality']}\n{d['text']}"
    if name in ("keyword_search", "retrieve"):
        if args.get("query") is None:
            raise KeyError("query")
        return format_hits(getattr(T, name)(args["query"], args.get("top_k", 5)))
    extra = {k: v for k, v in args.items() if k not in ("hypothesis_doc_id", "top_k") and v not in (None, "", [], {})}
    return format_hits(T.recursive_retrieve(args.get("hypothesis_doc_id"), args.get("top_k", 5), extra))


def seed_block(question, tracer):
    """RDR's top 10 distinct documents for the full question (the multi-hop tree), in the tools' output format."""
    hits = distinct(post(RDR_URL, "/multihop", {"query": str(question), "top_k": 3 * SEED_K}), SEED_K)
    tracer.write("prefill", {"query": question, "top_k": SEED_K}, [h["doc_id"] for h in hits])
    return SEED_INTRO + "\n\n" + format_hits(hits)


# -------------------------------------------------------------------------------------------------------- MCP server
def mcp_server(question, bm25, trace):
    tr = Tracer(trace)
    T, tools, names = Tools(question, tr), tool_list(bm25), tool_names(bm25)
    for line in sys.stdin:
        if not line.strip():
            continue
        req = json.loads(line)
        rid, method, params = req.get("id"), req.get("method"), req.get("params") or {}
        if method == "initialize":
            res = {"protocolVersion": params.get("protocolVersion", "2024-11-05"), "capabilities": {"tools": {}},
                   "serverInfo": {"name": "rdr-agent-search", "version": "1"}}
        elif method == "tools/list":
            res = {"tools": tools}
        elif method == "tools/call":
            name, args = params.get("name"), params.get("arguments") or {}
            try:
                if name not in names:
                    raise ValueError(f"unknown tool {name}")
                res = {"content": [{"type": "text", "text": call(T, name, args)}], "isError": False}
            except KeyError as e:
                res = {"content": [{"type": "text", "text": f"error: missing required argument {e} for {name}"}],
                       "isError": True}
            except Exception as e:  # noqa: BLE001
                res = {"content": [{"type": "text", "text": f"error: {e}"}], "isError": True}
        elif rid is None:
            continue
        else:
            print(json.dumps({"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": f"unknown method {method}"}}),
                  flush=True)
            continue
        print(json.dumps({"jsonrpc": "2.0", "id": rid, "result": res}), flush=True)


# ----------------------------------------------------------------------------------------------------------- prepare
def prepare(a):
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    question = Path(a.question_file).read_text()
    (out / "question.txt").write_text(question)
    trace = out / "tool_calls.jsonl"
    seed = None if a.no_seed else seed_block(question, Tracer(str(trace)))
    intro = a.intro
    if not intro:
        with urllib.request.urlopen(RDR_URL + "/health", timeout=30) as r:
            intro = f"{json.loads(r.read())['docs']:,} documents"
    (out / "prompt.txt").write_text(build_prompt(question, seed, a.bm25, intro, a.window))
    cmd = [sys.executable, str(Path(__file__).resolve()), "mcp", "--question-file", str(out / "question.txt"),
           "--trace", str(trace)] + (["--bm25"] if a.bm25 else [])
    env = {"RDR_URL": RDR_URL, **({"BM25_URL": BM25_URL} if a.bm25 else {})}
    off = ["bash", "read", "grep", "glob", "list", "edit", "write", "patch", "multiedit", "webfetch", "websearch",
           "codesearch", "task", "skill", "lsp", "question"]
    (out / "opencode.json").write_text(json.dumps({
        "$schema": "https://opencode.ai/config.json",
        "mcp": {"retrieval": {"type": "local", "enabled": True, "command": cmd, "environment": env}},
        "tools": {t: False for t in off},
        "permission": {"read": "deny", "grep": "deny", "glob": "deny", "list": "deny", "todowrite": "allow",
                       "edit": "deny", "webfetch": "deny", "websearch": "deny", "task": "deny", "question": "deny",
                       "skill": "deny", "lsp": "deny", "external_directory": "deny", "doom_loop": "allow",
                       "bash": "deny"},
        "share": "disabled", "autoupdate": False, "snapshot": False}, indent=1))
    (out / "claude_mcp.json").write_text(json.dumps(
        {"mcpServers": {"retrieval": {"command": cmd[0], "args": cmd[1:], "env": env}}}, indent=1))
    if a.pi_base_url and a.pi_model:
        (out / "pi").mkdir(exist_ok=True)
        (out / "pi_spec.json").write_text(json.dumps({
            "job_id": out.name, "setup": "rdr_bm25" if a.bm25 else "rdr", "prompt": (out / "prompt.txt").read_text(),
            "cwd": str(out / "pi"), "agent_dir": str(out / "pi" / "agent"), "out": str(out / "pi_result.json"),
            "model": a.pi_model, "window": a.window, "max_tokens": 32000, "compaction_reserve": 32768,
            "base_url": a.pi_base_url, "wall_s": 2700, "mcp_command": cmd}, indent=1))
    print(f"task ready in {out}: prompt.txt, opencode.json, claude_mcp.json"
          + (", pi_spec.json" if a.pi_base_url and a.pi_model else ""))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("prepare")
    pr.add_argument("--question-file", required=True)
    pr.add_argument("--out", required=True)
    pr.add_argument("--bm25", action="store_true", help="add keyword_search (needs a BM25 service at BM25_URL)")
    pr.add_argument("--no-seed", action="store_true", help="leave RDR's top 10 out of the task message")
    pr.add_argument("--intro", help='how the task message describes the collection, e.g. "about 100,000 web pages"')
    pr.add_argument("--window", type=int, default=131072, help="context window named in the task message")
    pr.add_argument("--pi-base-url", help="OpenAI-compatible base URL for pi_agent.mjs")
    pr.add_argument("--pi-model", help="model id for pi_agent.mjs")
    m = sub.add_parser("mcp")
    m.add_argument("--question-file", required=True)
    m.add_argument("--bm25", action="store_true")
    m.add_argument("--trace")
    c = sub.add_parser("call")
    c.add_argument("--question-file", required=True)
    c.add_argument("tool")
    c.add_argument("args", nargs="?", default="{}")
    c.add_argument("--bm25", action="store_true")
    a = p.parse_args()
    if a.cmd == "prepare":
        prepare(a)
    elif a.cmd == "mcp":
        mcp_server(Path(a.question_file).read_text(), a.bm25, a.trace)
    else:
        T = Tools(Path(a.question_file).read_text(), Tracer(None))
        try:
            print(call(T, a.tool, json.loads(a.args)))
        except Exception as e:  # noqa: BLE001
            print(f"error: {e}")


if __name__ == "__main__":
    main()

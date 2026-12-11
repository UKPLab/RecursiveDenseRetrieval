"""What the agent sees and what each tool does, for every BrowseComp-Plus setup. Standard library only.

Everything the model reads comes from this file: the task message (PROMPT), the tool names, descriptions and input
schemas (TOOL_DESC, TOOL_SCHEMA), and the text each tool returns (format_hits, get_document). Each tool makes one
HTTP call to a retrieval service (../services):

  RDR_URL    rdr_service.py    RDR-8B: /multihop, /multihop_from_doc, /singlehop, /doc
  QWEN_URL   qwen_service.py   Qwen3-Embedding-8B (the dense control): /search, /doc
  BM25_URL   bm25_service.py   BM25 with Lucene query syntax: /search, /doc
  DOC_URL    any of the three  get_document's texts (all three serve the same texts; default: the setup's own service)

The setups (SETUPS) differ only in their tool list, which service `retrieve` uses, and the seed.
"""
import json
import os
import threading
import time
import urllib.error
import urllib.request

RDR_URL = os.environ.get("RDR_URL", "http://127.0.0.1:8310")
QWEN_URL = os.environ.get("QWEN_URL", "http://127.0.0.1:8300")
BM25_URL = os.environ.get("BM25_URL", "http://127.0.0.1:8320")

# ---------------------------------------------------------------------------------------------------------------------
# Setups
# ---------------------------------------------------------------------------------------------------------------------
# tools:    the tools the agent gets, in this order
# retrieve: the service behind `retrieve`: "qwen" (Qwen3-Embedding-8B) or "rdr_single" (RDR-8B's single-hop tree)
# seed:     a first search for the full question whose top 10 documents are placed in the task message:
#           "qwen" (Qwen3-Embedding-8B) or "rdr_tree" (RDR-8B's multi-hop tree)
SETUPS = {
    "qwen": {"tools": ["retrieve", "get_document"], "retrieve": "qwen"},
    "qwen_qseed": {"tools": ["retrieve", "get_document"], "retrieve": "qwen", "seed": "qwen"},
    "rdr_rseed": {"tools": ["recursive_retrieve", "retrieve", "get_document"], "retrieve": "rdr_single",
                  "seed": "rdr_tree"},
    "qwen_bm25": {"tools": ["retrieve", "keyword_search", "get_document"], "retrieve": "qwen"},
    "rdr_rseed_bm25": {"tools": ["recursive_retrieve", "retrieve", "keyword_search", "get_document"],
                       "retrieve": "rdr_single", "seed": "rdr_tree"},
    "bm25_only": {"tools": ["keyword_search", "get_document"]},
}
SEED_K = 10                 # documents in the seed
SEED_INTRO = "Results of a first search for the question:"
CLIP_DOC = 60000            # get_document returns at most this many characters

# ---------------------------------------------------------------------------------------------------------------------
# 1. What the model sees
# ---------------------------------------------------------------------------------------------------------------------
# RDR's trained instructions (rdr.instructions); the RDR service renders them, the tool descriptions quote them.
MULTIHOP_ROOT = "Retrieve the first document needed to begin answering this multi-hop question."
CONTINUATION = ("Given the question and the documents already retrieved, retrieve the next document needed to "
                "continue answering it.")
SINGLE_ROOT = "Given a question, retrieve relevant documents that best answer the question"

TOPK_DESC = "Number of results to return (default 5, max 20)."
TOPK_SCHEMA = {"type": "integer", "description": TOPK_DESC, "default": 5}

RDR_DESC = (
    "Recursive dense retrieval (RDR) for the question you are answering. RDR is a contextual encoder: it reads the "
    "question together with documents already retrieved and retrieves the document needed next. The question is "
    "already loaded word for word, so you never type it. Every call runs a complete recursive search (4 hops with 3 "
    "branches per hop, each hop given the question and the documents before it) and returns the best-ranked documents "
    "of the whole search, with their document id, title, source type and text.\n"
    "- Without hypothesis_doc_id the search starts from the question alone. RDR is instructed: "
    f'"{MULTIHOP_ROOT}"\n'
    "- With hypothesis_doc_id the search starts from the question plus that one document, taken as already "
    "retrieved: a document you believe is a step of the evidence chain. RDR is instructed: "
    f"\"{CONTINUATION}\" If your hypothesis is right, the documents that come next in the chain rank high. The "
    "document you pass is not returned again.\n"
    "Use get_document to read a whole document.")
RDR_SINGLE_DESC = (
    "Retrieval with the same recursive dense retriever (RDR) for a question of your own, which replaces the question "
    "you are answering for this search. RDR was trained on questions: write one complete, self-contained question in "
    "natural language with every detail you know (names, dates, places), not keywords. RDR is instructed: "
    f'"{SINGLE_ROOT}" and searches recursively: in each further round it treats the documents retrieved before as '
    "possible distractors or partial matches and retrieves documents that fully answer the question (4 rounds with 3 "
    "branches). Returns the best-ranked documents with their document id, title, source type and text. Use "
    "get_document to read a whole document.")
QWEN_DESC = ("Semantic search for passages similar to a query. Returns the best-matching passages with their "
             "document id, title, source type and text. Use get_document to read a whole document.")
KEYWORD_DESC = (
    "Keyword search (BM25, Apache Lucene) over the same documents. It matches words, not meaning: give distinctive "
    "keywords, names, numbers or exact phrases, not a question in natural language. Query syntax (Lucene):\n"
    "- several words: documents containing any of them, ranked by BM25 (more matching words and rarer words rank "
    "higher)\n"
    '- "exact phrase": these words next to each other in this order; "word1 word2"~5: both words within 5 words of '
    "each other\n"
    "- AND, OR, NOT (in capitals), or +word (must contain) and -word (must not contain); group with parentheses, e.g. "
    '(Oxford OR Cambridge) AND "first edition" -review\n'
    "- wildcards: technolog* (any ending), wom?n (one character); fuzzy match: Smyth~ (similar spellings)\n"
    '- title:word or title:"exact phrase": match in the page title only\n'
    "Letter case does not matter, and words are reduced to their stem (bread, breads and bread's all match). Returns "
    "the best-ranked documents with their document id, title, source type and the passage that matches the query best. "
    "Use get_document to read a whole document.")
GET_DOC_DESC = "Return the full text of one document by its document id."

# Keys: the tool name, or "retrieve:<service>" for the two kinds of `retrieve`.
TOOL_DESC = {"recursive_retrieve": RDR_DESC, "retrieve:qwen": QWEN_DESC, "retrieve:rdr_single": RDR_SINGLE_DESC,
             "keyword_search": KEYWORD_DESC, "get_document": GET_DOC_DESC}
TOOL_SCHEMA = {
    "recursive_retrieve": {"type": "object", "properties": {
        "hypothesis_doc_id": {"type": "string",
                              "description": "Optional: the id of one document you believe is a step of the "
                                             "question's evidence chain. Leave it out to search from the question "
                                             "alone."},
        "top_k": TOPK_SCHEMA}, "required": []},
    "retrieve:qwen": {"type": "object", "properties": {
        "query": {"type": "string", "description": "What you are looking for, in natural language."},
        "top_k": TOPK_SCHEMA}, "required": ["query"]},
    "retrieve:rdr_single": {"type": "object", "properties": {
        "query": {"type": "string", "description": "One complete, self-contained question in natural language "
                                                   "(not keywords)."},
        "top_k": TOPK_SCHEMA}, "required": ["query"]},
    "keyword_search": {"type": "object", "properties": {
        "query": {"type": "string", "description": 'Keywords and Lucene operators, e.g. "exact phrase" AND name (see '
                                                   "the tool description)."},
        "top_k": TOPK_SCHEMA}, "required": ["query"]},
    "get_document": {"type": "object", "properties": {"doc_id": {"type": "string"}}, "required": ["doc_id"]},
}
# How the task message names each tool
TOOL_NOTE = {
    "recursive_retrieve": "`recursive_retrieve` (recursive dense retrieval for this question, from the question alone "
                          "or from the question plus documents you believe are part of its evidence chain; it returns "
                          "documents with their document id)",
    "retrieve:qwen": "`retrieve` (semantic search for passages similar to a query; it returns passages with their "
                     "document id)",
    "retrieve:rdr_single": "`retrieve` (the same recursive retriever for a complete question of your own; it returns "
                           "documents with their document id)",
    "keyword_search": "`keyword_search` (BM25 keyword search with Lucene syntax: \"exact phrases\", AND / OR / NOT, "
                      "wildcards; it returns documents with their document id)",
    "get_document": "`get_document` (read one document by its id)",
}
# The task message. {seed} is empty or the seed block (SEED_INTRO + 10 documents + a blank line).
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
INTRO = "about 100,000 web pages"
WINDOW = 131072


def _key(setup, tool):
    return f"retrieve:{SETUPS[setup]['retrieve']}" if tool == "retrieve" else tool


def _join(items):
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def tool_list(setup):
    """The MCP tools/list entries of a setup: name, description, input schema."""
    return [{"name": t, "description": TOOL_DESC[_key(setup, t)], "inputSchema": TOOL_SCHEMA[_key(setup, t)]}
            for t in SETUPS[setup]["tools"]]


def build_prompt(setup, question, seed_block=None, window=WINDOW):
    """The task message: the setup's tool note, the seed block (if any) right before "Question:"."""
    tools = _join([TOOL_NOTE[_key(setup, t)] for t in SETUPS[setup]["tools"]])
    return PROMPT.format(intro=INTRO, tools=tools, seed=seed_block + "\n\n" if seed_block else "", question=question,
                         window=f"{window:,}")


def format_hits(hits):
    """The text a search tool returns: per document its id, source type, title and best passage."""
    return "\n\n".join(f"[{i + 1}] doc_id: {h['doc_id']} | {h.get('modality', '')} | {h.get('title', '')}\n{h.get('text', '')}"
                       for i, h in enumerate(hits))


# ---------------------------------------------------------------------------------------------------------------------
# 2. What each tool does
# ---------------------------------------------------------------------------------------------------------------------
class InputError(ValueError):
    """The model's input cannot be served (HTTP 400 from a service, or caught here). The model sees "error: <msg>"."""


def post(url, path, body, timeout=900):
    """POST to a retrieval service. HTTP 400 = bad input from the model; anything else = a service failure."""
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
    """Document ids as a list of strings; accepts one id, a list, or a JSON-encoded list ('["123"]')."""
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
    """The first k hits with distinct document ids."""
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
    """One JSON line per tool call: {"t", "tool", "args", "doc_ids", ("ms" | "error", "error_kind")}."""

    def __init__(self, path):
        self.path, self.lock = path, threading.Lock()

    def write(self, tool, args, doc_ids, **extra):
        if not self.path:
            return
        line = json.dumps({"t": time.time(), "tool": tool, "args": args, "doc_ids": list(doc_ids), **extra}) + "\n"
        with self.lock, open(self.path, "a") as f:
            f.write(line)


def doc_url(setup):
    """Where get_document reads texts: DOC_URL, else the setup's own service (all three serve the same texts)."""
    if os.environ.get("DOC_URL"):
        return os.environ["DOC_URL"]
    s = SETUPS[setup]
    return {"qwen": QWEN_URL, "rdr_single": RDR_URL}.get(s.get("retrieve"), BM25_URL)


class Tools:
    """The tools of one job. `question` is the job's question: recursive_retrieve always searches for it."""

    def __init__(self, setup, question, tracer):
        self.setup, self.question, self.tr = setup, str(question).strip(), tracer
        self.backend = SETUPS[setup].get("retrieve", "qwen")
        self.docs = doc_url(setup)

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
        """RDR's multi-hop tree for the job's question. Without a hypothesis: /multihop, root state
        "Instruct: <MULTIHOP_ROOT>\\nQuery:<question>". With hypothesis h: /multihop_from_doc, the tree's root is the
        continuation state "Instruct: <CONTINUATION>\\nQuery:<question>\\nDocument 1: <h>"; h is never returned.
        Asks for 3k results and keeps the first k distinct documents."""
        k = clamp_k(top_k)
        args = {"hypothesis_doc_id": hypothesis_doc_id, "top_k": k}
        if extra:
            args["extra"] = extra

        def run():
            if extra:
                raise InputError(f"recursive_retrieve takes only hypothesis_doc_id and top_k (the question is already "
                                 f"loaded), got {sorted(extra)}; for a question of your own use retrieve")
            ids = list(dict.fromkeys(norm_ids(hypothesis_doc_id)))
            args["hypothesis_doc_id"] = ids[0] if len(ids) == 1 else (ids or None)
            if len(ids) > 1:
                raise InputError(f"hypothesis_doc_id takes one document id, got {len(ids)}")
            if not ids:
                return distinct(post(RDR_URL, "/multihop", {"query": self.question, "top_k": 3 * k}), k)
            hits = post(RDR_URL, "/multihop_from_doc", {"query": self.question, "seed_doc_ids": ids,
                                                         "top_k": 3 * k + len(ids)})
            return distinct([h for h in hits if h["doc_id"] not in set(ids)], k)

        return self._traced("recursive_retrieve", args, run)

    def retrieve(self, query, top_k=5):
        """Qwen3-Embedding-8B search (/search), or RDR's single-hop tree for the agent's own question (/singlehop:
        root "Instruct: <SINGLE_ROOT>\\nQuery: <query>", deeper states add the documents retrieved before as
        possible distractors). Asks for 3k results and keeps the first k distinct documents."""
        k = clamp_k(top_k)
        q = str(query if query is not None else "").strip()

        def run():
            if not q:
                raise InputError("query is empty")
            if self.backend == "qwen":
                return distinct(post(QWEN_URL, "/search", {"query": q, "top_k": 3 * k}), k)
            return distinct(post(RDR_URL, "/singlehop", {"query": q, "top_k": 3 * k}), k)

        return self._traced("retrieve", {"query": query, "top_k": k, "backend": self.backend}, run)

    def keyword_search(self, query, top_k=5):
        """BM25 with Lucene query syntax (/search of the BM25 service): one hit per document, best-matching passage."""
        k = clamp_k(top_k)
        q = str(query if query is not None else "").strip()

        def run():
            if not q:
                raise InputError("query is empty")
            return post(BM25_URL, "/search", {"query": q, "top_k": k})[:k]

        return self._traced("keyword_search", {"query": query, "top_k": k, "backend": "bm25"}, run)

    def get_document(self, doc_id):
        """The whole document, clipped to 60,000 characters."""
        d = post(self.docs, "/doc", {"doc_id": str(doc_id)})
        self.tr.write("get_document", {"doc_id": doc_id}, [str(d.get("doc_id", doc_id))])
        return {"doc_id": str(d.get("doc_id", doc_id)), "modality": str(d.get("modality", "")),
                "text": (d.get("text") or "")[:CLIP_DOC]}


def seed_block(setup, question, tracer):
    """The seed of a seeded setup: the top 10 distinct documents for the full question (Qwen /search, or RDR's
    multi-hop tree /multihop), asked for 30, in the tools' output format. None for setups without a seed."""
    src = SETUPS[setup].get("seed")
    if not src:
        return None
    t0 = time.time()
    url, path = (QWEN_URL, "/search") if src == "qwen" else (RDR_URL, "/multihop")
    hits = distinct(post(url, path, {"query": str(question), "top_k": 3 * SEED_K}), SEED_K)
    tracer.write("prefill", {"source": src, "query": question, "top_k": SEED_K}, [h["doc_id"] for h in hits],
                 ms=int(1000 * (time.time() - t0)))
    return SEED_INTRO + "\n\n" + format_hits(hits)

#!/usr/bin/env python3
"""RDR tools for agent harnesses (part of the recursive-dense-retrieval skill).

Index a document collection once, then give an agent three tools:
  recursive_search(question)  multi-hop: one call runs RDR's whole search tree (the complete question, verbatim)
  search(query)               single-hop: RDR's recovery tree, for short lookups
  get_document(doc_id)        the full text of one document
as Python functions, from the command line, or as an MCP server.

  python rdr_tools.py index corpus.jsonl ./rdr_index [--chunk-words 300]
  python rdr_tools.py search ./rdr_index "the complete question" [--single] [--top-k 20]
  python rdr_tools.py get ./rdr_index DOC_ID
  python rdr_tools.py serve ./rdr_index [--http PORT]      # MCP server, stdio by default (pip install mcp)

corpus.jsonl: one JSON object per line with "id" and "text", optionally "title".
Every command takes --model (default UKPLab/RDR-8B) and --device (e.g. cuda:0, cpu).
"""
import argparse
import json
import sys
from pathlib import Path

MODEL = "UKPLab/RDR-8B"
# Root instruction of the single-hop protocol for a generic collection. The paper's single-hop benchmarks use
# their own root instructions (rdr.instructions.root_for); this is the generic question -> documents wording.
SINGLE_ROOT = "Given a question, retrieve relevant documents that best answer the question"
SNIPPET_CHARS = 1500          # text returned per hit; get_document returns the whole document
MAX_TOP_K = 50

DESC = {
    "recursive_search": (
        "Multi-hop retrieval that runs a complete multi-hop search in a single call. From the question it retrieves a "
        "first document, then the next document given the question and the documents retrieved so far, following the "
        "chain of evidence on its own for up to 4 hops with 3 branches per hop; it then ranks every document reached "
        "and returns the best ones with doc_id, score and text. It was trained on complete questions: pass the full "
        "question exactly as it was asked, not keywords and not a sub-question. One call per question is usually "
        "enough: ask for top_k=20 and read the promising documents with get_document. Call it again only with a "
        "different complete question (for example a follow-up question about an entity you found)."),
    "search": (
        "Single-hop retrieval for a short lookup (a keyword query, a name, a sub-question). Refines the query with the "
        "documents it retrieves before ranking. Returns the best passages with doc_id, score and text. For a question "
        "that needs several connected documents, use recursive_search with the complete question instead."),
    "get_document": "Return the full text of one document by its doc_id.",
}
PARAM_DESC = {"question": "The complete question, verbatim.", "query": "What you are looking for.",
              "top_k": f"Number of documents to return (default 20, max {MAX_TOP_K}).",
              "doc_id": "A doc_id from a search result."}

# Function-tool schemas (name / description / JSON-schema parameters) for harnesses without MCP.
TOOLS = [
    {"name": "recursive_search", "description": DESC["recursive_search"],
     "parameters": {"type": "object", "required": ["question"], "properties": {
         "question": {"type": "string", "description": PARAM_DESC["question"]},
         "top_k": {"type": "integer", "description": PARAM_DESC["top_k"]}}}},
    {"name": "search", "description": DESC["search"],
     "parameters": {"type": "object", "required": ["query"], "properties": {
         "query": {"type": "string", "description": PARAM_DESC["query"]},
         "top_k": {"type": "integer", "description": PARAM_DESC["top_k"]}}}},
    {"name": "get_document", "description": DESC["get_document"],
     "parameters": {"type": "object", "required": ["doc_id"], "properties": {
         "doc_id": {"type": "string", "description": PARAM_DESC["doc_id"]}}}},
]


def _chunks(text: str, words: int) -> list[str]:
    toks = text.split()
    return [" ".join(toks[i:i + words]) for i in range(0, len(toks), words)] or [""]


def build_index(corpus_path: str, out_dir: str, model: str = MODEL, chunk_words: int = 300,
                device: str | None = None) -> None:
    """Split every document into passages of ``chunk_words`` words (RDR's multi-hop passages were at most 512
    tokens), embed them, and save the index plus the full documents to ``out_dir``. Passage ids are
    ``<doc id>#<n>``; the readout keeps the best passage per document."""
    from rdr import RecursiveRetriever

    out = Path(out_dir)
    if (out / "embeddings.npy").exists():
        sys.exit(f"{out} already holds an index; use a new directory")
    ids, texts, groups = [], [], []
    out.mkdir(parents=True, exist_ok=True)
    with open(corpus_path) as f, open(out / "documents.jsonl", "w") as docs:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            doc_id, title = str(d["id"]), (d.get("title") or "").strip()
            docs.write(json.dumps({"id": doc_id, "title": title, "text": d["text"]}, ensure_ascii=False) + "\n")
            for n, piece in enumerate(_chunks(d["text"], chunk_words)):
                ids.append(f"{doc_id}#{n}")
                texts.append(f"{title}\n{piece}" if title else piece)   # the title on every passage
                groups.append(doc_id)
    retriever = RecursiveRetriever(model, encode_device=device, index_device=device)
    retriever.build_index(texts, ids=ids, groups=groups, cache_dir=str(out))
    print(f"indexed {len(set(groups))} documents as {len(texts)} passages -> {out}", file=sys.stderr)


class RDRTools:
    """recursive_search / search / get_document over an index written by :func:`build_index`.
    The model loads on the first search (RDR-8B: about 16 GB of GPU memory in bf16)."""

    def __init__(self, index_dir: str, model: str = MODEL, device: str | None = None) -> None:
        self.dir, self.model, self.device = Path(index_dir), model, device
        self._docs: dict[str, dict] | None = None
        self._multi = self._single = self._index = None

    def _load(self) -> None:
        if self._index is not None:
            return
        from rdr import DenseIndex, RecursiveRetriever, TreeSearch

        self._multi = RecursiveRetriever(self.model, prompts="multi-hop", encode_device=self.device)
        # the paper's single-hop protocol: recovery instruction at every level, every state keeps its own top-3
        self._single = RecursiveRetriever(self._multi.encoder, prompts="single-hop",
                                          search=TreeSearch(4, 3, dedup="none"))
        self._index = DenseIndex.load(str(self.dir), device=self.device)

    @property
    def docs(self) -> dict[str, dict]:
        if self._docs is None:
            with open(self.dir / "documents.jsonl") as f:
                self._docs = {d["id"]: d for d in map(json.loads, f)}
        return self._docs

    def _hits(self, hits: list[dict]) -> list[dict]:
        groups = self._index.groups
        out = []
        for h in hits:
            pos = h["index"]
            doc_id = str(groups[pos]) if groups is not None else str(h["corpus_id"])
            out.append({"doc_id": doc_id, "title": self.docs.get(doc_id, {}).get("title", ""),
                        "score": round(h["score"], 4), "text": self._index.text(pos)[:SNIPPET_CHARS]})
        return out

    def recursive_search(self, question: str, top_k: int = 20) -> list[dict]:
        self._load()
        k = max(1, min(int(top_k), MAX_TOP_K))
        return self._hits(self._multi.search(question, self._index, top_k=k))

    def search(self, query: str, top_k: int = 20) -> list[dict]:
        self._load()
        k = max(1, min(int(top_k), MAX_TOP_K))
        return self._hits(self._single.search(query, self._index, top_k=k, instruction=SINGLE_ROOT))

    def get_document(self, doc_id: str) -> dict:
        d = self.docs.get(str(doc_id))
        if d is None:
            raise KeyError(f"unknown doc_id {doc_id!r}")
        return d


RDRTools.recursive_search.__doc__ = DESC["recursive_search"]   # docstrings = tool descriptions (function-tool frameworks)
RDRTools.search.__doc__ = DESC["search"]
RDRTools.get_document.__doc__ = DESC["get_document"]


def serve(tools: RDRTools, http_port: int | None = None, host: str = "127.0.0.1") -> None:
    """MCP server with the three tools (stdio, or streamable HTTP on ``host:http_port`` at /mcp).
    Works with the MCP Python SDK 2.x (MCPServer) and 1.x (FastMCP)."""
    from typing import Annotated

    from pydantic import Field

    tools._load()            # load the model before the handshake, so the first call is not slow
    TopK = Annotated[int, Field(description=PARAM_DESC["top_k"])]
    try:                     # mcp >= 2
        from mcp.server.mcpserver import MCPServer
        mcp = MCPServer("rdr")
        run_kw = {"host": host, "port": http_port} if http_port else {}
    except ImportError:      # mcp 1.x
        from mcp.server.fastmcp import FastMCP
        mcp = FastMCP("rdr", host=host, port=http_port) if http_port else FastMCP("rdr")
        run_kw = {}

    @mcp.tool(name="recursive_search", description=DESC["recursive_search"])
    def recursive_search(question: Annotated[str, Field(description=PARAM_DESC["question"])], top_k: TopK = 20) -> str:
        return json.dumps(tools.recursive_search(question, top_k), ensure_ascii=False)

    @mcp.tool(name="search", description=DESC["search"])
    def search(query: Annotated[str, Field(description=PARAM_DESC["query"])], top_k: TopK = 20) -> str:
        return json.dumps(tools.search(query, top_k), ensure_ascii=False)

    @mcp.tool(name="get_document", description=DESC["get_document"])
    def get_document(doc_id: Annotated[str, Field(description=PARAM_DESC["doc_id"])]) -> str:
        return json.dumps(tools.get_document(doc_id), ensure_ascii=False)

    mcp.run("streamable-http" if http_port else "stdio", **run_kw)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("index", help="embed a corpus.jsonl into an index directory")
    a.add_argument("corpus")
    a.add_argument("out_dir")
    a.add_argument("--chunk-words", type=int, default=300)
    s = sub.add_parser("search", help="run one search and print the hits as JSON")
    s.add_argument("index_dir")
    s.add_argument("query")
    s.add_argument("--single", action="store_true", help="single-hop search instead of recursive_search")
    s.add_argument("--top-k", type=int, default=10)
    g = sub.add_parser("get", help="print one document as JSON")
    g.add_argument("index_dir")
    g.add_argument("doc_id")
    v = sub.add_parser("serve", help="MCP server (stdio, or HTTP with --http PORT)")
    v.add_argument("index_dir")
    v.add_argument("--http", type=int, metavar="PORT")
    v.add_argument("--host", default="127.0.0.1", help="HTTP bind address (0.0.0.0 to serve other machines)")
    for x in (a, s, g, v):
        x.add_argument("--model", default=MODEL)
        x.add_argument("--device", default=None)
    args = p.parse_args(argv)

    if args.cmd == "index":
        build_index(args.corpus, args.out_dir, args.model, args.chunk_words, args.device)
        return
    tools = RDRTools(args.index_dir, args.model, args.device)
    if args.cmd == "search":
        fn = tools.search if args.single else tools.recursive_search
        print(json.dumps(fn(args.query, args.top_k), ensure_ascii=False, indent=1))
    elif args.cmd == "get":
        print(json.dumps(tools.get_document(args.doc_id), ensure_ascii=False, indent=1))
    else:
        serve(tools, args.http, args.host)


if __name__ == "__main__":
    main()

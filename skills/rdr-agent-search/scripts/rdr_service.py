#!/usr/bin/env python3
"""RDR-8B retrieval service for agent tools (part of the rdr-agent-search skill): the service of our BrowseComp-Plus
agent runs, for any document collection.

    python rdr_service.py index corpus.jsonl index_dir [--chunk-words 0] [--devices cuda:0,cuda:1]
    python rdr_service.py serve index_dir [--port 8310] [--device cuda:0]

corpus.jsonl: one JSON object per line with "id" (or "docid") and "text", optionally "title".
index: one passage per document by default, "<title>\\n<text>" (just the text without a title) cut to 8,000
  characters and truncated to 512 tokens, as in the BrowseComp-Plus runs. --chunk-words N splits long documents into
  passages of N words (the title on each); scores are then max-pooled per document and each hit shows its best passage.
serve: RDR(4,3) with the paper's settings (rdr.RecursiveRetriever, TreeSearch(4, 3, dedup="level"),
  GlobalReadout(temperature=0.05, top_k=200, output_top_k=200), 200 candidates per state, states up to 4,096 tokens).
  POST /multihop          {query, top_k}                 multi-hop tree for a complete question
  POST /multihop_from_doc {query, seed_doc_ids, top_k}   the same tree, its root observing the given documents
                                                         (continuation instruction); those documents are never returned
  POST /singlehop         {query, top_k <= 200}          single-hop tree (the paper's single-hop protocol)
  POST /doc               {doc_id}                       the whole document
  GET  /health
  Every hit: {doc_id, chunk_id, score, title, modality, text (the best passage, 2,400 characters)}.
  Bad input -> HTTP 400 {"error": "<ExceptionType>: <message>"}. GPU work is serialised. No authentication: bind to
  127.0.0.1 (default) or a trusted network only.
"""
import argparse
import json
import os
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

MODEL = os.environ.get("RDR_MODEL", "UKPLab/RDR-8B")
CUT, DOC_MAX_TOKENS, CLIP = 8000, 512, 2400
SINGLE_ROOT = "Given a question, retrieve relevant documents that best answer the question"


def log(*a):
    print(time.strftime("%F %T"), *a, flush=True)


# ------------------------------------------------------------------------------------------------------------- index
def build_index(corpus, out_dir, chunk_words=0, devices="cuda:0", model=MODEL):
    import torch
    from rdr import Encoder, load_sentence_transformer
    out = Path(out_dir)
    if (out / "embeddings.npy").exists():
        raise SystemExit(f"{out} already holds an index; use a new directory")
    out.mkdir(parents=True, exist_ok=True)
    rows = []                                    # (passage id, doc id, raw passage text, encoded text)
    with open(corpus) as f, open(out / "documents.jsonl", "w") as docs:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            did, title, text = str(d.get("id", d.get("docid"))), (d.get("title") or "").strip(), d["text"]
            docs.write(json.dumps({"id": did, "title": title, "text": text}, ensure_ascii=False) + "\n")
            words = text.split()
            pieces = [text] if not chunk_words else (
                [" ".join(words[i:i + chunk_words]) for i in range(0, len(words), chunk_words)] or [""])
            for n, p in enumerate(pieces):
                rows.append((did if len(pieces) == 1 else f"{did}#{n}", did, p, (f"{title}\n{p}" if title else p)[:CUT]))
    dev = devices.split(",")
    st = load_sentence_transformer(model, device=dev[0], torch_dtype="bfloat16", max_seq_length=4096)
    enc = Encoder(st, query_max_length=4096, document_max_length=DOC_MAX_TOKENS, batch_size=16, document_batch_size=64,
                  torch_dtype=torch.bfloat16, devices=dev if len(dev) > 1 else None)
    v = enc.encode_documents([r[3] for r in rows], show_progress_bar=True)
    np.save(out / "embeddings.npy", v.float().cpu().numpy().astype(np.float16))
    (out / "index.json").write_text(json.dumps({"ids": [r[0] for r in rows], "groups": [r[1] for r in rows],
                                                "n": len(rows), "dim": int(v.shape[1]), "model": model}))
    with open(out / "passages.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps({"raw": r[2], "encoded": r[3]}, ensure_ascii=False) + "\n")
    log(f"{len({r[1] for r in rows})} documents as {len(rows)} passages -> {out}")


# ----------------------------------------------------------------------------------------------------------- service
def _int(r, key, default, lo, hi):
    v = r.get(key, default)
    try:
        v = int(default if v is None else v)
    except (TypeError, ValueError):
        raise ValueError(f"{key} must be an integer") from None
    if not lo <= v <= hi:
        raise ValueError(f"{key} must be between {lo} and {hi}, got {v}")
    return v


def seeded_tree(seeds, depth=4, branching=3):
    """RDR(depth, branching) whose root is the continuation state observing ``seeds`` (index positions)."""
    from rdr import TreeSearch
    from rdr.search.base import StateSpec
    from rdr.types import PRIMARY

    class SeededTree(TreeSearch):
        def roots(self, traversal):
            return [StateSpec(parent=-1, path=tuple(int(s) for s in seeds), role=PRIMARY)]

    return SeededTree(depth=depth, branching=branching, dedup="level")


class Service:
    def __init__(self, index_dir, device="cuda:0", model=MODEL):
        import torch
        from rdr import DenseIndex, Encoder, GlobalReadout, RecursiveRetriever, TreeSearch, load_sentence_transformer
        d = Path(index_dir)
        meta = json.loads((d / "index.json").read_text())
        self.cids, self.dids = meta["ids"], meta["groups"]
        passages = [json.loads(line) for line in open(d / "passages.jsonl")]
        self.raw = [p["raw"] for p in passages]
        self.docs = {x["id"]: x for x in map(json.loads, open(d / "documents.jsonl"))}
        emb = torch.from_numpy(np.ascontiguousarray(np.load(d / "embeddings.npy"), dtype=np.float16))
        self.index = DenseIndex(emb.to(device), texts=[p["encoded"] for p in passages], ids=self.cids, groups=self.dids,
                                device=device, dtype=torch.float16, normalized=True)
        self.index.group_index()
        self.rows = {}
        for i, g in enumerate(self.dids):
            self.rows.setdefault(g, []).append(i)
        st = load_sentence_transformer(model, device=device, torch_dtype="bfloat16", max_seq_length=4096)
        self.enc = Encoder(st, query_max_length=4096, document_max_length=DOC_MAX_TOKENS, batch_size=16)

        def retriever(prompts):
            return RecursiveRetriever(self.enc, prompts=prompts, search=TreeSearch(depth=4, branching=3, dedup="level"),
                                      readout=GlobalReadout(temperature=0.05, top_k=200, output_top_k=200),
                                      candidate_k=200, query_max_length=4096, document_max_length=DOC_MAX_TOKENS)

        self.multi, self.single = retriever("multi-hop"), retriever("single-hop")
        self.model, self.gpu = model, threading.Lock()
        log(f"{len(self.rows)} documents ({len(self.cids)} passages), model {model} on {device}")

    def hit(self, i, score):
        d = self.dids[i]
        return {"doc_id": d, "chunk_id": self.cids[i], "score": float(f"{score:.5g}"),
                "title": self.docs.get(d, {}).get("title") or d, "modality": "text", "text": self.raw[i][:CLIP]}

    def multihop(self, r):
        with self.gpu:
            hits = self.multi.search(r["query"], self.index, top_k=int(r.get("top_k", 10)))
        return [self.hit(h["index"], h["score"]) for h in hits]

    def _seeds(self, q, seed_doc_ids):
        docs = [str(d) for d in seed_doc_ids]
        unknown = [d for d in docs if d not in self.rows]
        if unknown:
            raise KeyError(f"unknown seed doc ids: {unknown[:5]}")
        if not docs:
            raise ValueError("seed_doc_ids is empty")
        multi = [d for d in docs if len(self.rows[d]) > 1]
        best = {d: self.rows[d][0] for d in docs}
        if multi:                       # a chunked document is shown as its best passage under the root query
            v = self.enc.encode_queries([self.multi.renderer.render(q, [], "root")])
            for d, sc in zip(multi, self.index.score(v, [self.rows[d] for d in multi])):
                best[d] = self.rows[d][int(np.argmax(sc))]
        return [best[d] for d in docs], sorted({i for d in docs for i in self.rows[d]})

    def multihop_from_doc(self, r):
        q, k = r["query"], int(r.get("top_k", 10))
        with self.gpu:
            seeds, rows = self._seeds(q, r.get("seed_doc_ids") or [])
        with self.gpu:
            hits = self.multi.search(q, self.index, top_k=k, search=seeded_tree(seeds), exclude=[rows])
        return [self.hit(h["index"], h["score"]) for h in hits]

    def singlehop(self, r):
        q = str(r.get("query") or "").strip()
        if not q:
            raise ValueError("query is empty")
        k = _int(r, "top_k", 10, 1, 200)
        with self.gpu:
            hits = self.single.search(q, self.index, top_k=k, instruction=SINGLE_ROOT)
        return [self.hit(h["index"], h["score"]) for h in hits]

    def doc(self, r):
        d = str(r["doc_id"])
        return {"doc_id": d, "modality": "text", "text": self.docs.get(d, {}).get("text", "")}


def serve(svc, host, port):
    routes = {"/multihop": svc.multihop, "/multihop_from_doc": svc.multihop_from_doc, "/singlehop": svc.singlehop,
              "/doc": svc.doc}

    class H(BaseHTTPRequestHandler):
        def _send(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):
            if self.path.rstrip("/") in ("/health", ""):
                self._send(200, {"ok": True, "docs": len(svc.rows), "model": svc.model})
            else:
                self._send(404, {"error": "use POST"})

        def do_POST(self):
            try:
                r = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path not in routes:
                    raise LookupError(f"unknown endpoint {self.path}")
                out, code = routes[self.path](r), 200
            except (KeyError, LookupError, ValueError) as e:
                out, code = {"error": f"{type(e).__name__}: {e}"}, 400
            except Exception as e:  # noqa: BLE001
                out, code = {"error": f"{type(e).__name__}: {e}"}, 500
                log(f"{self.path} failed: {traceback.format_exc()}")
            self._send(code, out)

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer((host, port), H)
    srv.daemon_threads = True
    log(f"serving on {host}:{port}")
    srv.serve_forever()


def main():
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("index")
    a.add_argument("corpus")
    a.add_argument("index_dir")
    a.add_argument("--chunk-words", type=int, default=0, help="0 = one passage per document (as in our runs)")
    a.add_argument("--devices", default="cuda:0")
    s = sub.add_parser("serve")
    s.add_argument("index_dir")
    s.add_argument("--device", default="cuda:0")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8310)
    for x in (a, s):
        x.add_argument("--model", default=MODEL)
    args = p.parse_args()
    if args.cmd == "index":
        build_index(args.corpus, args.index_dir, args.chunk_words, args.devices, args.model)
    else:
        serve(Service(args.index_dir, args.device, args.model), args.host, args.port)


if __name__ == "__main__":
    main()

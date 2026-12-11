"""The RDR-8B retrieval service of the agent runs, on top of the `rdr` package.

    python rdr_service.py --corpus corpus.jsonl --index rdr_index/ [--model UKPLab/RDR-8B] [--device cuda:0] [--port 8310]

Search: RDR(4,3) as in the paper: rdr.RecursiveRetriever with TreeSearch(depth=4, branching=3, dedup="level"),
GlobalReadout(temperature=0.05, top_k=200, output_top_k=200), candidate_k=200, query_max_length=4096,
document_max_length=512; exact search over float16 vectors on the GPU. One vector per document (rdr_index.py), so
every hit is a document; its text is the document's start, clipped to 2,400 characters.

Endpoints (POST, JSON); every hit is {doc_id, chunk_id, score, title, modality, text}:
  /multihop          {query, top_k}                 the multi-hop tree for a question (prompt preset "multi-hop"):
                                                    root "Instruct: <MULTIHOP_ROOT>\\nQuery:<question>", deeper states
                                                    "Instruct: <CONTINUATION>\\nQuery:<question>\\nDocument 1: <d1>..."
  /multihop_from_doc {query, seed_doc_ids, top_k}   the same tree with the continuation state that observes the given
                                                    documents as its root (each shown as its best passage under the
                                                    root query); the seed documents are never returned
  /singlehop         {query, top_k <= 200}          the single-hop tree (preset "single-hop", the paper's single-hop
                                                    protocol): root "Instruct: <SINGLE_ROOT>\\nQuery: <query>", deeper
                                                    states add the documents retrieved before as distractors (recovery)
  /doc               {doc_id}                       {doc_id, modality, text}: the whole document
GET /health -> {ok, docs, model}
Bad input -> HTTP 400 {"error": "<ExceptionType>: <message>"}; the agent sees the message. GPU work is serialised.
"""
import argparse
import json
import os
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from rdr_index import DOC_MAX_TOKENS, passage

CLIP = 2400
SINGLE_ROOT = "Given a question, retrieve relevant documents that best answer the question"


def log(*a):
    print(time.strftime("%F %T"), *a, flush=True)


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
    def __init__(self, a):
        import torch
        from rdr import DenseIndex, Encoder, GlobalReadout, RecursiveRetriever, TreeSearch, load_sentence_transformer
        t0 = time.time()
        docs = [json.loads(line) for line in open(a.corpus)]
        self.dids = [d["docid"] for d in docs]
        self.raw = [d["text"] for d in docs]
        meta = json.load(open(os.path.join(a.index, "index.json")))
        if meta["ids"] != self.dids:
            raise ValueError("the index was built from a different corpus file (ids differ)")
        emb = torch.from_numpy(np.ascontiguousarray(np.load(os.path.join(a.index, "embeddings.npy")), dtype=np.float16))
        self.index = DenseIndex(emb.to(a.device), texts=[passage(d, t) for d, t in zip(self.dids, self.raw)],
                                ids=self.dids, groups=self.dids, device=a.device, dtype=torch.float16, normalized=True)
        self.index.group_index()
        self.rows = {d: [i] for i, d in enumerate(self.dids)}
        st = load_sentence_transformer(a.model, device=a.device, torch_dtype="bfloat16", max_seq_length=4096)
        self.enc = Encoder(st, query_max_length=4096, document_max_length=DOC_MAX_TOKENS, batch_size=16)

        def retriever(prompts):
            return RecursiveRetriever(self.enc, prompts=prompts, search=TreeSearch(depth=4, branching=3, dedup="level"),
                                      readout=GlobalReadout(temperature=0.05, top_k=200, output_top_k=200),
                                      candidate_k=200, query_max_length=4096, document_max_length=DOC_MAX_TOKENS)

        self.multi, self.single = retriever("multi-hop"), retriever("single-hop")
        self.model, self.gpu = a.model, threading.Lock()
        log(f"{len(self.dids)} documents, model {a.model} on {a.device}, ready in {time.time() - t0:.0f} s")

    def hit(self, i, score):
        d = self.dids[i]
        return {"doc_id": d, "chunk_id": d, "score": float(f"{score:.5g}"), "title": d, "modality": "web",
                "text": self.raw[i][:CLIP]}

    def multihop(self, r):
        with self.gpu:
            hits = self.multi.search(r["query"], self.index, top_k=int(r.get("top_k", 10)))
        return [self.hit(h["index"], h["score"]) for h in hits]

    def _seeds(self, q, seed_doc_ids):
        """Per seed document the row that scores best under the root query; all rows of the seed documents."""
        docs = [str(d) for d in seed_doc_ids]
        unknown = [d for d in docs if d not in self.rows]
        if unknown:
            raise KeyError(f"unknown seed doc ids: {unknown[:5]}")
        if not docs:
            raise ValueError("seed_doc_ids is empty")
        multi = [d for d in docs if len(self.rows[d]) > 1]
        best = {d: self.rows[d][0] for d in docs}
        if multi:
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
        return {"doc_id": d, "modality": "web", "text": "\n\n".join(self.raw[i] for i in self.rows.get(d, []))}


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
                self._send(200, {"ok": True, "docs": len(svc.dids), "model": svc.model})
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


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--model", default=os.environ.get("RDR_MODEL", "UKPLab/RDR-8B"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8310)
    a = ap.parse_args()
    serve(Service(a), a.host, a.port)

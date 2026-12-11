"""The dense control of the agent runs: Qwen3-Embedding-8B over BrowseComp-Plus, with the official prebuilt index.

    huggingface-cli download Tevatron/browsecomp-plus-indexes --repo-type dataset --include "qwen3-embedding-8b/*" \
        --local-dir indexes
    python qwen_service.py --corpus corpus.jsonl --index indexes/qwen3-embedding-8b [--device cuda:0] [--port 8300]

Documents: the official Qwen3-Embedding-8B index of the benchmark (4 pickled shards (vectors, doc ids), one vector per
document), L2-normalised and stored as float16 as in the runs, searched exactly (faiss IndexFlatIP).
Queries: Qwen3-Embedding-8B (revision 1d8ad4ca), float16, the instruction below, at most 512 tokens, last-token pooling.

  POST /search {query, top_k} -> [{chunk_id, doc_id, title, modality, text, score}]  (text: the document's start,
                                 clipped to 2,400 characters)
  POST /doc    {doc_id}       -> {doc_id, modality, text}
  GET  /health
"""
import argparse
import json
import os
import pickle
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

INSTRUCTION = "Instruct: Given a question, retrieve the relevant documents needed to answer it.\nQuery: "
CLIP = 2400


class Encoder:
    def __init__(self, model, revision, device):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model, revision=revision, trust_remote_code=True)
        self.tok.padding_side = "left"
        self.model = AutoModel.from_pretrained(model, revision=revision, trust_remote_code=True,
                                               torch_dtype=torch.float16).to(device).eval()
        self.device = device
        self.lock = threading.Lock()

    def __call__(self, query):
        with self.lock, self.torch.no_grad():
            enc = self.tok([INSTRUCTION + query], padding=True, truncation=True, max_length=512,
                           return_tensors="pt").to(self.device)
            vec = self.model(**enc).last_hidden_state[0, -1, :].float()
            vec = self.torch.nn.functional.normalize(vec, dim=-1)
        return vec.cpu().numpy().astype(np.float32)


class Service:
    def __init__(self, a):
        import faiss
        vecs, ids = [], []
        for i in range(1, 5):
            with open(Path(a.index) / f"corpus.shard{i}_of_4.pkl", "rb") as f:
                reps, lookup = pickle.load(f)          # the benchmark's own file; pickle runs code, so only load it
            reps = np.asarray(reps, dtype=np.float32)  # from the official dataset repository
            reps /= np.linalg.norm(reps, axis=1, keepdims=True) + 1e-12
            vecs.append(reps.astype(np.float16).astype(np.float32))
            ids += [str(d) for d in lookup]
        vecs = np.concatenate(vecs)
        self.ids = ids
        self.index = faiss.IndexFlatIP(vecs.shape[1])
        self.index.add(vecs)
        self.text = {}
        for line in open(a.corpus):
            d = json.loads(line)
            self.text[d["docid"]] = d["text"]
        self.enc = Encoder(a.model, a.revision, a.device)
        print(f"{len(ids)} vectors, {len(self.text)} documents", flush=True)

    def search(self, r):
        scores, rows = self.index.search(self.enc(r["query"]).reshape(1, -1), int(r.get("top_k", 5)))
        out = []
        for i, s in zip(rows[0], scores[0]):
            if i < 0:
                continue
            d = self.ids[int(i)]
            out.append({"chunk_id": d, "doc_id": d, "title": d, "modality": "web", "text": self.text.get(d, "")[:CLIP],
                        "score": round(float(s), 4)})
        return out

    def doc(self, r):
        d = str(r["doc_id"])
        return {"doc_id": d, "modality": "web", "text": self.text.get(d, "")}


def serve(svc, host, port):
    routes = {"/search": svc.search, "/doc": svc.doc}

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
            self._send(200, {"ok": True, "docs": len(svc.ids)}) if self.path.startswith("/health") else \
                self._send(404, {"error": "use POST"})

        def do_POST(self):
            try:
                r = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path not in routes:
                    raise LookupError(f"unknown endpoint {self.path}")
                self._send(200, routes[self.path](r))
            except (KeyError, LookupError, ValueError) as e:
                self._send(400, {"error": f"{type(e).__name__}: {e}"})
            except Exception as e:  # noqa: BLE001
                self._send(500, {"error": f"{type(e).__name__}: {e}"})

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer((host, port), H)
    srv.daemon_threads = True
    srv.serve_forever()


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--index", required=True, help="directory with corpus.shard{1..4}_of_4.pkl")
    ap.add_argument("--model", default="Qwen/Qwen3-Embedding-8B")
    ap.add_argument("--revision", default="1d8ad4ca9b3dd8059ad90a75d4983776a23d44af")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8300)
    a = ap.parse_args()
    serve(Service(a), a.host, a.port)

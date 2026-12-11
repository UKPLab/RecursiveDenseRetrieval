"""Encode the BrowseComp-Plus corpus with RDR-8B: one vector per document, as in the agent runs.

    python rdr_index.py corpus.jsonl rdr_index/ [--model UKPLab/RDR-8B] [--devices cuda:0,cuda:1]

Passage text: "<docid>\\n<text>" cut to 8,000 characters, then truncated to 512 tokens by the encoder (the corpus has
no title field, so the document id takes the title's place in RDR's "<title>\\n<text>" passage format). Documents are
encoded raw (no instruction), last-token pooling, L2-normalised, bf16 weights, stored as float16.
Writes rdr_index/embeddings.npy [100195, 4096] and rdr_index/index.json (ids), the layout of rdr.DenseIndex.save.
Takes about an hour on one A100 (51M tokens); --devices encodes data-parallel.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

CUT = 8000
DOC_MAX_TOKENS = 512


def passage(docid, text):
    """The text RDR-8B encodes for a document and reads when the document is in a search state."""
    return f"{docid}\n{text}"[:CUT]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus")
    ap.add_argument("out")
    ap.add_argument("--model", default=os.environ.get("RDR_MODEL", "UKPLab/RDR-8B"))
    ap.add_argument("--devices", default="cuda:0")
    a = ap.parse_args()
    import torch
    from rdr import Encoder, load_sentence_transformer

    docs = [json.loads(line) for line in open(a.corpus)]
    devices = a.devices.split(",")
    st = load_sentence_transformer(a.model, device=devices[0], torch_dtype="bfloat16", max_seq_length=4096)
    enc = Encoder(st, query_max_length=4096, document_max_length=DOC_MAX_TOKENS, batch_size=16, document_batch_size=64,
                  torch_dtype=torch.bfloat16, devices=devices if len(devices) > 1 else None)
    v = enc.encode_documents([passage(d["docid"], d["text"]) for d in docs], show_progress_bar=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "embeddings.npy", v.float().cpu().numpy().astype(np.float16))
    ids = [d["docid"] for d in docs]
    (out / "index.json").write_text(json.dumps({"ids": ids, "groups": None, "n": len(ids), "dim": int(v.shape[1]),
                                                "model": a.model, "passage": "docid\\ntext, 8000 chars, 512 tokens"}))
    print(f"{len(ids)} documents -> {out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Compare RDR-8B embeddings across sentence-transformers / transformers versions on a fixed probe.

Run the encode step once per environment (e.g. sentence-transformers 5 and 6), then compare:

    python scripts/st_version_probe.py encode --model UKPLab/RDR-8B --out probe_st5.npz
    python scripts/st_version_probe.py encode --model UKPLab/RDR-8B --out probe_st6.npz
    python scripts/st_version_probe.py compare probe_st5.npz probe_st6.npz      # passes at cosine > 0.9999

The probe encodes rendered query states (multi-hop and single-hop, levels 1-3, the recovery view) through the
query path and raw passages through the document path, with ``rdr.Encoder`` exactly as the package does.
``--no-rope-fix`` skips ``restore_float32_rotary`` to test whether the RoPE workaround is still needed.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

DOCS = [
    "List of La Liga top scorers\nLa Liga's all-time top goalscorer is Barcelona's Lionel Messi.",
    "FC Barcelona\nIn June 1982, Diego Maradona was signed for a world record fee of £5 million from Boca Juniors.",
    "def _process_and_sort(s):\n    tokens = s.split()\n    return ' '.join(sorted(tokens))",
    "Catabolism\nThere are many signals that control catabolism. Most of the known signals are hormones.",
    "Linz lies on the Danube, the second-longest river in Europe.",
    "A " + "very long passage about retrieval " * 300,
]
QUERIES = ["When was the person who Messi's goals in Copa del Rey compared to get signed by Barcelona?",
           "sort by a token in string python", "which hormones are related to it?"]


def states():
    from rdr import PromptConfig, StateRenderer, instructions

    mh = StateRenderer(PromptConfig.preset("multi-hop"))
    sh = StateRenderer(PromptConfig.preset("single-hop"))
    q = QUERIES[0]
    out = [mh.render(q, [], "root"), mh.render(q, DOCS[:1], "continuation"), mh.render(q, DOCS[:2], "continuation"),
           mh.render(q, DOCS[:2], "recovery_view")]
    ins = instructions.root_for("coir", "cosqa")
    out += [sh.render(QUERIES[1], [], "root", instruction=ins), sh.render(QUERIES[1], DOCS[2:3], "recovery", instruction=ins),
            sh.render(QUERIES[1], DOCS[2:4], "recovery", instruction=ins)]
    return out


def encode(args):
    import sentence_transformers
    import torch
    import transformers

    import rdr
    from rdr import encoder as E

    if args.no_rope_fix:
        E.restore_float32_rotary = lambda model: None
    st = rdr.load_sentence_transformer(args.model, device=args.device)
    enc = rdr.Encoder(st, query_max_length=4096, document_max_length=512, batch_size=4, sort_by_length=False)
    q = enc.encode_queries(states()).float().cpu().numpy()
    d = enc.encode_documents(DOCS).float().cpu().numpy()
    np.savez(args.out, queries=q, documents=d, st=sentence_transformers.__version__, tf=transformers.__version__,
             torch=torch.__version__, rope_fix=not args.no_rope_fix)
    print(f"wrote {args.out}: sentence-transformers {sentence_transformers.__version__}, transformers "
          f"{transformers.__version__}, torch {torch.__version__}, rope fix {not args.no_rope_fix}")


def compare(args):
    a, b = np.load(args.a), np.load(args.b)
    ok = True
    for key in ("queries", "documents"):
        x, y = a[key], b[key]
        cos = (x * y).sum(1) / (np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1))
        print(f"{key:10s} min cosine {cos.min():.6f}  mean {cos.mean():.6f}  (n={len(cos)})")
        ok &= bool(cos.min() > args.threshold)
    print(f"{a['st']} vs {b['st']}: {'PASS' if ok else 'FAIL'} (threshold {args.threshold})")
    sys.exit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("encode")
    e.add_argument("--model", default="UKPLab/RDR-8B")
    e.add_argument("--device", default=None)
    e.add_argument("--out", required=True)
    e.add_argument("--no-rope-fix", action="store_true")
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--threshold", type=float, default=0.9999)
    args = ap.parse_args()
    encode(args) if args.cmd == "encode" else compare(args)


if __name__ == "__main__":
    main()

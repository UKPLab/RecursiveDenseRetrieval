#!/usr/bin/env python3
"""Write the sentence-transformers release folder of RDR-8B from a plain training checkpoint.

    python release/hf/make_st_model.py --checkpoint /path/to/checkpoint-2319 --out /path/to/RDR-8B \
        [--card /path/to/model-card]

The folder then loads with ``SentenceTransformer(out)`` and with ``rdr.RecursiveRetriever(out)``, and can be
uploaded as ``UKPLab/RDR-8B``. It contains the weights (bf16 safetensors) and the tokenizer (left padding). It
also holds the modules Transformer → Pooling(lasttoken) → Normalize, the root-query prompt of the multi-hop
suites for plain sentence-transformers use and, with ``--card``, the model card (that folder's ``README.md`` and
``assets/``). The model card lives in the Hugging Face model repository, not in this code repository.
"""
import argparse
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))

from rdr import instructions  # noqa: E402
from rdr.encoder import embedding_dimension, load_sentence_transformer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, help="plain Hugging Face checkpoint of the trained encoder")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--card", help="folder with the model card (README.md, optional assets/) to copy into --out")
    args = ap.parse_args()

    st = load_sentence_transformer(args.checkpoint, device=args.device, torch_dtype="bfloat16", max_seq_length=4096)
    # prefixes for plain sentence-transformers use (the root state); recursive states are rendered by `rdr`
    st.prompts = {
        "multihop_root": f"Instruct: {instructions.MULTIHOP_ROOT}\nQuery:",
        "document": "",
    }
    st.default_prompt_name = None
    st.similarity_fn_name = "cosine"
    st.save(args.out, safe_serialization=True)
    if args.card:
        shutil.copy(os.path.join(args.card, "README.md"), os.path.join(args.out, "README.md"))
        if os.path.isdir(os.path.join(args.card, "assets")):
            shutil.copytree(os.path.join(args.card, "assets"), os.path.join(args.out, "assets"), dirs_exist_ok=True)
    tok = st[0].tokenizer
    print(f"[release] wrote {args.out}: dim={embedding_dimension(st)} max_seq_length={st.max_seq_length} "
          f"padding_side={tok.padding_side}")


if __name__ == "__main__":
    main()

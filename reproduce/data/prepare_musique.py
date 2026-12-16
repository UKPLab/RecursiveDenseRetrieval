#!/usr/bin/env python3
"""Prepare the MuSiQue suite of the RDR paper (``<data-root>/musique/``, see reproduce/README.md section 2).

    python reproduce/data/prepare_musique.py --out data/musique

Writes, into ``--out``:
  musique.json          1,000 questions with ``paragraphs`` (``title``, ``paragraph_text``, ``is_supporting``)
  musique_corpus.json   11,656 passages (``title``, ``text``)

Source: the paper's files are byte-identical to the MuSiQue files of the HippoRAG 2 release, the Hugging Face
dataset ``osunlp/HippoRAG_2`` at revision 5ec05b38deecc3318bb432c69865959c56058990. HippoRAG 2 samples 1,000
questions from MuSiQue-Ans dev (2,417 answerable questions); the corpus is the union of their candidate paragraphs,
deduplicated. This script downloads both files at that revision, checks their sha256 against the paper's files and
prints the suite statistics. It changes nothing in the files.

Licences: MuSiQue is CC BY 4.0 (https://github.com/StonyBrookNLP/musique); cite MuSiQue and HippoRAG 2 when you use
these files.

Note: one question appears twice under two ids (3hop1__46571_87694_64412, 3hop1__64957_87694_64412). The package
loader keys by id, so both stay, as in the paper; code keyed by question text would collapse them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import statistics
from pathlib import Path

REPO = "osunlp/HippoRAG_2"
REVISION = "5ec05b38deecc3318bb432c69865959c56058990"
FILES = {
    "musique.json": "98ed4e21d3076532f6388d42320fb809599c63a0d8dffca8ece5e41922be6b46",
    "musique_corpus.json": "73157a03ce3f0b1a5673dd5dc12bb970c24976dbffc688af9eecdd758c97ffcb",
}
PAPER = {"queries": 1000, "corpus": 11656, "median_gold_passages": 2, "median_groups": 2}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="output directory (the suite's musique/ folder)")
    args = ap.parse_args()
    from huggingface_hub import hf_hub_download

    args.out.mkdir(parents=True, exist_ok=True)
    for name, want in FILES.items():
        src = Path(hf_hub_download(REPO, name, repo_type="dataset", revision=REVISION))
        dst = args.out / name
        shutil.copyfile(src, dst)
        got = sha256(dst)
        if got != want:
            raise SystemExit(f"{name}: sha256 {got} does not match the paper's file {want}")
        print(f"{name}: sha256 matches the paper's file")

    # Counts, computed exactly as rdr.evaluation.benchmarks.load_multihop("musique", ...) maps gold.
    samples = json.loads((args.out / "musique.json").read_text())
    corpus = json.loads((args.out / "musique_corpus.json").read_text())
    norm = lambda t: " ".join(str(t).split())  # noqa: E731
    texts = {norm(f"{x['title']}\n{x.get('paragraph_text', x.get('text', ''))}") for x in corpus}
    gold = []
    for s in samples:
        hits = {norm(f"{p['title']}\n{p.get('text', p.get('paragraph_text', ''))}") for p in s["paragraphs"]
                if p.get("is_supporting", True) is not False}
        gold.append(len(hits & texts))
    ours = {"queries": len(samples), "corpus": len(corpus), "median_gold_passages": statistics.median(gold),
            "median_groups": statistics.median(gold)}
    print(f"{'count':<24}{'ours':>8}{'paper':>8}")
    for k, v in PAPER.items():
        print(f"{k:<24}{ours[k]!s:>8}{v!s:>8}")
    print(f"queries without any gold passage: {sum(1 for g in gold if g == 0)} (paper: 0)")


if __name__ == "__main__":
    main()

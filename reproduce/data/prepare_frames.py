#!/usr/bin/env python3
"""Prepare the FRAMES suite of the RDR paper (``<data-root>/frames/``, see reproduce/README.md section 2).

    python reproduce/data/prepare_frames.py --out data/frames

Writes, into ``--out``:
  frames.json          813 questions (``question``, ``answer``, ``reasoning_types``, ``groups``: article -> doc ids)
  frames_corpus.json   ``{"docs": [{"id", "text"}]}``: 30,894 passages of 2,522 Wikipedia articles

Sources, pinned to a revision:
  * google/frames-benchmark, test.tsv: 824 questions with their Wikipedia links.
  * parasail-ai/frames-benchmark-wikipedia: the text of the 2,524 linked articles.

Construction:
  * Corpus: every non-empty article of the mirror, in its row order. The text is whitespace-normalised, split
    into sentences after ``.``, ``!`` or ``?`` and packed greedily into passages of at most 2,000 characters
    (a longer sentence is a passage of its own). Passage text is ``<article title>\\n<passage>``.
  * Questions: a link credits the article whose URL equals it (fragment removed). One group per article, named
    after the link's last path segment; recall credits any passage of the article. Questions with fewer than
    two linked articles in the mirror are dropped (11 of 824; most link mobile URLs).

The script checks the sha256 of both sources and of both output files against the paper's files.

Licences: the FRAMES questions are Apache-2.0 (https://huggingface.co/datasets/google/frames-benchmark); the
article text is Wikipedia text under CC BY-SA (https://huggingface.co/datasets/parasail-ai/frames-benchmark-wikipedia).
Cite FRAMES (Krishna et al.) when you use these files.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import statistics
from pathlib import Path

QUESTIONS = ("google/frames-benchmark", "58d9fb6330f3ab1316d1eca12e5e8ef23dcc22ef", "test.tsv",
             "4255093c93b595b5b04c7c8dde290b48ec87d72ca0fb0b760d9dd02740d669ff")
ARTICLES = ("parasail-ai/frames-benchmark-wikipedia", "7aae7084416224f1530aaae5b6fda673787f4122",
            "data/train-00000-of-00001.parquet",
            "90a3b5bcec47a4f10ffbbe884844e191b83f8c610a3cfcab4793f5beff8f680b")
OUTPUTS = {
    "frames.json": "6d0535ca3ee6676f14e8b256731f1b41a82c333f94ea3fb8cbfb03b3138c50f2",
    "frames_corpus.json": "4515619e5aa0198dc394f28c2fc4acb4a8085656bb741a4e338d7992ef0a2cba",
}
PAPER = {"queries": 813, "corpus": 30894, "median_passages": 34, "median_groups": 3, "passages_per_group": 12.98}
MAX_CHARS = 2000
MIN_GROUPS = 2


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(repo: str, revision: str, filename: str, want: str) -> Path:
    from huggingface_hub import hf_hub_download

    path = Path(hf_hub_download(repo, filename, repo_type="dataset", revision=revision))
    got = sha256(path)
    if got != want:
        raise SystemExit(f"{repo}/{filename}: sha256 {got} does not match the pinned file {want}")
    return path


def normalize(text: str) -> str:
    return " ".join(str(text).split())


def passages(text: str) -> list[str]:
    out, cur = [], ""
    for sentence in re.split(r"(?<=[.!?])\s+", normalize(text)):
        if not sentence:
            continue
        trial = f"{cur} {sentence}" if cur else sentence
        if cur and len(trial) > MAX_CHARS:
            out.append(cur)
            cur = sentence
        else:
            cur = trial
    if cur:
        out.append(cur)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="output directory (the suite's frames/ folder)")
    args = ap.parse_args()
    import pandas as pd

    questions = pd.read_csv(download(*QUESTIONS), sep="\t")
    articles = pd.read_parquet(download(*ARTICLES))

    docs, article_docs = [], []
    for row in articles.itertuples():
        ids = []
        for passage in passages(str(row.text or "")):
            doc_id = f"frames_{len(docs):06d}"
            docs.append({"id": doc_id, "text": f"{row.title}\n{passage}"})
            ids.append(doc_id)
        article_docs.append(ids)
    by_link: dict[str, int] = {}
    for i, link in enumerate(articles["link"]):
        by_link.setdefault(str(link).strip(), i)

    samples = []
    for _, row in questions.iterrows():
        groups: dict[str, list[str]] = {}
        for url in ast.literal_eval(row["wiki_links"]):
            url = url.strip().split("#")[0]
            art = by_link.get(url)
            if art is not None and article_docs[art]:
                groups.setdefault(url.rstrip("/").split("/")[-1], article_docs[art])
        if len(groups) >= MIN_GROUPS:
            samples.append({"question": normalize(row["Prompt"]), "answer": str(row["Answer"]),
                            "reasoning_types": str(row["reasoning_types"]), "groups": groups})

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "frames.json").write_text(json.dumps(samples), encoding="utf-8")
    (args.out / "frames_corpus.json").write_text(json.dumps({"docs": docs}), encoding="utf-8")
    for name, want in OUTPUTS.items():
        got = sha256(args.out / name)
        if got != want:
            raise SystemExit(f"{name}: sha256 {got} does not match the paper's file {want}")
        print(f"{name}: sha256 matches the paper's file")

    n_groups = [len(s["groups"]) for s in samples]
    n_passages = [sum(len(v) for v in s["groups"].values()) for s in samples]
    ours = {"queries": len(samples), "corpus": len(docs), "median_passages": statistics.median(n_passages),
            "median_groups": statistics.median(n_groups),
            "passages_per_group": round(sum(n_passages) / sum(n_groups), 2)}
    print(f"{'count':<20}{'ours':>8}{'paper':>8}")
    for k, v in PAPER.items():
        print(f"{k:<20}{ours[k]!s:>8}{v!s:>8}")


if __name__ == "__main__":
    main()

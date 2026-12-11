#!/usr/bin/env python3
"""Validate exact multi-hop evaluation inputs without loading a model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


FILES = {
    "musique": ("musique.json", "musique_corpus.json", "grithopper_sentence_to_doc_map.json"),
    "fanoutqa": (
        "fanoutqa_docs.jsonl",
        "fanoutqa_dev_corpus.json",
        "queries.tsv",
        "qrel_source_groups.tsv",
        "grithopper_sentence_to_doc_map.json",
    ),
    "browsecomp": (
        "doc_ids.json",
        "doc_texts.json",
        "queries.tsv",
        "qrel_evidence.txt",
        "qrel_golds.txt",
    ),
}


def json_value(path: Path):
    with path.open() as handle:
        return json.load(handle)


def nonempty_lines(path: Path) -> int:
    with path.open() as handle:
        return sum(1 for line in handle if line.strip())


def validate(dataset: str, root: Path) -> dict[str, object]:
    missing = [name for name in FILES[dataset] if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{dataset} is missing required files: {', '.join(missing)}")

    if dataset == "browsecomp":
        doc_ids = [str(value) for value in json_value(root / "doc_ids.json")]
        doc_texts = json_value(root / "doc_texts.json")
        queries = nonempty_lines(root / "queries.tsv")
        if len(doc_ids) != 100_195 or len(doc_texts) != len(doc_ids):
            raise ValueError("BrowseComp+ requires exactly 100,195 aligned documents")
        if len(set(doc_ids)) != len(doc_ids) or queries != 830:
            raise ValueError("BrowseComp+ requires unique document IDs and exactly 830 queries")
        return {"dataset": dataset, "documents": len(doc_ids), "queries": queries}

    if dataset == "fanoutqa":
        documents = nonempty_lines(root / "fanoutqa_docs.jsonl")
        official = len(json_value(root / "fanoutqa_dev_corpus.json"))
        queries = nonempty_lines(root / "queries.tsv")
        with (root / "qrel_source_groups.tsv").open() as handle:
            header = next(handle).rstrip("\n").split("\t")
            rows = [line.rstrip("\n").split("\t") for line in handle if line.strip()]
        if header[:4] != ["query_id", "group_id", "docid", "relevance"]:
            raise ValueError("unexpected FanOutQA source-group qrel header")
        groups = {(row[0], row[1]) for row in rows if len(row) >= 4 and int(row[3]) > 0}
        if documents != 40_209 or official != documents or queries != 310 or len(groups) != 2_138:
            raise ValueError(
                "FanOutQA requires 40,209 documents, 310 queries and 2,138 source groups"
            )
        memory_map = json_value(root / "grithopper_sentence_to_doc_map.json")
        if not isinstance(memory_map, dict) or not memory_map:
            raise ValueError("FanOutQA sentence-to-document map is empty or invalid")
        return {
            "dataset": dataset,
            "documents": documents,
            "queries": queries,
            "source_groups": len(groups),
            "memory_sentences": len(memory_map),
        }

    samples = json_value(root / "musique.json")
    corpus = json_value(root / "musique_corpus.json")
    memory_map = json_value(root / "grithopper_sentence_to_doc_map.json")
    if not isinstance(samples, list) or not samples or not isinstance(corpus, list) or not corpus:
        raise ValueError("MuSiQue samples/corpus must be non-empty JSON lists")
    if not isinstance(memory_map, dict) or not memory_map:
        raise ValueError("MuSiQue sentence-to-document map is empty or invalid")
    return {
        "dataset": dataset,
        "documents": len(corpus),
        "queries": len(samples),
        "memory_sentences": len(memory_map),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=tuple(FILES), required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(validate(args.dataset, args.data_dir), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

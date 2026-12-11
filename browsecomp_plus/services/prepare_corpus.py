"""Download the BrowseComp-Plus corpus (Tevatron/browsecomp-plus-corpus, 100,195 web pages) and write it as JSONL,
one document per line: {"docid": ..., "text": ...}, in the dataset's order. All services read this file.

    pip install datasets
    python prepare_corpus.py corpus.jsonl

The corpus is benchmark data: keep it local (the dataset card asks that it never appear online as plain text).
"""
import json
import sys

from datasets import load_dataset


def main():
    out = sys.argv[1]
    ds = load_dataset("Tevatron/browsecomp-plus-corpus", split="train")
    n = 0
    with open(out, "w") as f:
        for row in ds:
            f.write(json.dumps({"docid": str(row["docid"]), "text": row["text"]}, ensure_ascii=False) + "\n")
            n += 1
    print(f"{n} documents -> {out}")


if __name__ == "__main__":
    main()

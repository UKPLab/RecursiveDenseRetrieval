#!/usr/bin/env python3
"""Prepare TopiOCQA with the paper's 1M-passage corpus (``<data-root>/topiocqa_1m/``, see reproduce/README.md section 2).

    python reproduce/data/prepare_topiocqa.py --out data/topiocqa_1m

Writes, into ``--out``:
  queries.json   2,514 dev turns: ``qid`` ("<Conversation_no>_<Turn_no>"), ``conversation``, ``question``,
                 ``n_turns``, ``gold`` (the gold passage id)
  corpus.jsonl   1,000,000 passages (``id``, ``title``, ``text``): the 1,940 gold passages of the dev turns, then
                 998,060 passages sampled from the rest of the TopiOCQA Wikipedia corpus
  meta.json      counts and the sampling seed

Sources, pinned (Hugging Face datasets):
  turns    McGill-NLP/TopiOCQA, revision 66cd1dbf5577c653ecb99b385200f08e15e12f30, data/topiocqa_valid.jsonl
  corpus   McGill-NLP/TopiOCQA-wiki-corpus, revision 50ae3b82713b1a935190def03ce7e7e75a318636 (27 parquet files,
           25,700,592 passages, 7.45 GB)

Construction (as for the paper):
  * conversation: the previous turns and the current question, each as "User:\\n<text>" or "Assistant:\\n<text>",
    joined by a blank line.
  * corpus: one pass over the corpus files in order. Gold passages are kept; every other passage goes through a
    reservoir sample of size 1,000,000 - 1,940 with Python's ``random`` seeded with 42. Title is the passage's
    ``title`` (without ``sub_title``), text its ``contents``.
Every downloaded file and every output file is checked against its sha256; the output hashes are those of the files
used for the paper's runs. Peak memory is about 4 GB.

Licence: TopiOCQA is CC BY-NC-SA 4.0 (https://mcgill-nlp.github.io/topiocqa/), non-commercial use only; its corpus
passages are Wikipedia text. Use the prepared files under these terms and cite TopiOCQA.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import random
from pathlib import Path

QA_REPO, QA_REV = "McGill-NLP/TopiOCQA", "66cd1dbf5577c653ecb99b385200f08e15e12f30"
QA_FILE, QA_SHA = "data/topiocqa_valid.jsonl", "1bba9512b24b2e5de22704766dd80b1dc497bb7262799f66c3912e6f413ac1c6"
WIKI_REPO, WIKI_REV = "McGill-NLP/TopiOCQA-wiki-corpus", "50ae3b82713b1a935190def03ce7e7e75a318636"
WIKI_FILES = {
    "data/train-00000-of-00027.parquet": "0bb6c271549ed3d65aa19b287eb983d51e82b3b1f62bb16131fc43b9d56d722f",
    "data/train-00001-of-00027.parquet": "b1443c1f76fc1bd5216b6697aacd381f402c482179eeaae32a2d53af1c178b2c",
    "data/train-00002-of-00027.parquet": "10d37b3831c67de182f4ae131a49aa276e74d65511208397decb26d8298f4775",
    "data/train-00003-of-00027.parquet": "07b6181035464d0d11bc20b88e8e6758c698b11ed2a5344e7af35650db8b1cee",
    "data/train-00004-of-00027.parquet": "faad39b8aa7615733ef4e139bf4d8e2c075c0732334f0c4bef55f45b2abadcbf",
    "data/train-00005-of-00027.parquet": "af1e26321b9c347c84338e4960166e2c5795e2f5415fdeb6c71490b5c8906f0b",
    "data/train-00006-of-00027.parquet": "a409f605628fc02ccb4147334921dcc990809d7e33c9fc31079fb33f0eb87bbf",
    "data/train-00007-of-00027.parquet": "fdff527578a9e09c261868830f3db3c900d90677bb0b4fd6fe260a9a861f0ed2",
    "data/train-00008-of-00027.parquet": "22df87acf8ec18632f7f85f9c4dbf5076097ab174d1e26808c9bba87228e4952",
    "data/train-00009-of-00027.parquet": "a149a63c15d58a0ce334aa3956341cbeae2c341cd6075eebf3b65efbf00e5734",
    "data/train-00010-of-00027.parquet": "30fb2d6bdf499e02e334e1f0a38ff40a9ae5afce61ce70ab3081d469fd1224ad",
    "data/train-00011-of-00027.parquet": "bd79f98afcb0b302bbf40c3a3dcfca2e6b837836bfd638b5008be75b0f5fae8d",
    "data/train-00012-of-00027.parquet": "6751dfc61e6a7a9cf40293d0e6569a0baef1c574ef05075dfa6794b84fdc51a4",
    "data/train-00013-of-00027.parquet": "238897930aac6e3622cf21d3bd6e49cd111f4392f379269b2887610ac356f160",
    "data/train-00014-of-00027.parquet": "fe1eaf459a25fece8248f51c8a4ab2b5cfabb8c6e105b43ad0f96138f98ee40b",
    "data/train-00015-of-00027.parquet": "ce6b446b62f85cc50958473c05396d0f608adf57074b750693a323638c93c45b",
    "data/train-00016-of-00027.parquet": "bb898e613ef81a1be7a3bf6960960c0e66b4d5af94f160b40e8362024160003b",
    "data/train-00017-of-00027.parquet": "57f25fcc611090e0d3cea35808855771d104990616eee31b5ea6b0cfc747b9bb",
    "data/train-00018-of-00027.parquet": "2f682068a48f6f02ed8f32f9af834940ae44cd76f77fac41ca07fa64c0d82774",
    "data/train-00019-of-00027.parquet": "e670724756a6b0ed0593b77f7c039c25112092a1ca984b10e158e42ffd12e084",
    "data/train-00020-of-00027.parquet": "11bbe67be2415cde66bfd9376542208640ccb5421f45e9a295756927b3b1b548",
    "data/train-00021-of-00027.parquet": "1a1df420b7bba1e44f63c954a4529d3ae2f880c93bed5d4d84eef1b8ddb65464",
    "data/train-00022-of-00027.parquet": "8db916b17169680d6cc5d9f83842368627fd03ae15268e4adf9065c6c0c09dd3",
    "data/train-00023-of-00027.parquet": "6e244059beff97a4a26824e7116bf5d31bab0de9ffb0e0039b7988baa6fec7bc",
    "data/train-00024-of-00027.parquet": "fbf524d4158634e1c9521f971a88d9cd093c817f19017f927e39712ebc8c9b0d",
    "data/train-00025-of-00027.parquet": "4458d98187f96b128e13d27eed3c536af21c135a571890facc258923b6ae9175",
    "data/train-00026-of-00027.parquet": "614e3f26d6432f9c6fa81b95fb8b923682cf515eb31f548c6c6b2ed9724becd3",
}
SEED, TARGET = 42, 1_000_000
# sha256 of the files used for the paper's runs
OUTPUTS = {
    "queries.json": "1e24ea7328c675145fe620d06528a5b2d93ffc604ea32704226c9cd0a0540827",
    "corpus.jsonl": "126c7d41e4fa1155b915de654db02fa7b4231960f9d6e29e9042584be140731d",
    "meta.json": "eb531fcf15c6e45e26bc16589e363a184c8258cf466ae1ef3ad551e8ee4b1fad",
}
PAPER = {"queries": 2514, "gold": 1940, "corpus": 1_000_000, "full_corpus": 25_700_592}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(repo: str, name: str, revision: str, want: str) -> Path:
    from huggingface_hub import hf_hub_download

    path = Path(hf_hub_download(repo, name, repo_type="dataset", revision=revision))
    got = sha256(path)
    if got != want:
        raise SystemExit(f"{name}: sha256 {got} does not match the pinned file {want}")
    return path


def build_queries(path: Path) -> tuple[list[dict], set[str]]:
    queries, gold_ids = [], set()
    with path.open() as f:
        rows = [json.loads(line) for line in f]
    for r in rows:
        gp = r["Gold_passage"]
        if isinstance(gp, str):
            gp = ast.literal_eval(gp)
        gid = str(gp["id"])
        gold_ids.add(gid)
        ctx = r["Context"]
        if isinstance(ctx, str):
            ctx = ast.literal_eval(ctx)
        parts = [("User:\n" if j % 2 == 0 else "Assistant:\n") + str(t).strip() for j, t in enumerate(ctx)]
        parts.append("User:\n" + str(r["Question"]).strip())
        queries.append({"qid": f"{r['Conversation_no']}_{r['Turn_no']}", "conversation": "\n\n".join(parts),
                        "question": str(r["Question"]).strip(), "n_turns": len(ctx) // 2 + 1, "gold": [gid]})
    return queries, gold_ids


def build_corpus(files: list[Path], gold_ids: set[str]) -> tuple[list[dict], int, int]:
    import pyarrow.parquet as pq

    rng = random.Random(SEED)
    need = TARGET - len(gold_ids)
    kept_gold: dict[str, tuple[str, str]] = {}
    pool: list[tuple[str, str, str]] = []
    total = 0
    for fi, path in enumerate(files):
        t = pq.read_table(path, columns=["id", "title", "contents"])
        for _id, title, text in zip(t.column("id").to_pylist(), t.column("title").to_pylist(),
                                    t.column("contents").to_pylist()):
            total += 1
            s = str(_id)
            if s in gold_ids:
                kept_gold[s] = (str(title), str(text))
                continue
            if len(pool) < need:
                pool.append((s, str(title), str(text)))
            else:
                j = rng.randrange(total)
                if j < need:
                    pool[j] = (s, str(title), str(text))
        print(f"  file {fi + 1}/{len(files)}: {total:,} passages read, {len(kept_gold)} gold found", flush=True)
    docs = [{"id": k, "title": v[0], "text": v[1]} for k, v in kept_gold.items()]
    docs += [{"id": a, "title": b, "text": c} for a, b, c in pool]
    return docs, len(kept_gold), total


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="output directory (the suite's topiocqa_1m/ folder)")
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    queries, gold_ids = build_queries(download(QA_REPO, QA_FILE, QA_REV, QA_SHA))
    with (out / "queries.json").open("w") as f:
        json.dump(queries, f)

    files = [download(WIKI_REPO, name, WIKI_REV, want) for name, want in WIKI_FILES.items()]
    docs, n_gold, total = build_corpus(files, gold_ids)
    if n_gold != len(gold_ids):
        raise SystemExit(f"only {n_gold} of {len(gold_ids)} gold passages found in the corpus")
    with (out / "corpus.jsonl").open("w") as f:
        for d in docs:
            f.write(json.dumps(d) + "\n")
    meta = {"n_docs": len(docs), "n_gold": n_gold, "n_queries": len(queries), "full_corpus": total, "seed": SEED,
            "target": TARGET}
    with (out / "meta.json").open("w") as f:
        json.dump(meta, f, indent=2)

    for name, want in OUTPUTS.items():
        got = sha256(out / name)
        if got != want:
            raise SystemExit(f"{name}: sha256 {got} does not match the paper's file {want}")
        print(f"{name}: sha256 matches the paper's file")
    ours = {"queries": len(queries), "gold": n_gold, "corpus": len(docs), "full_corpus": total}
    print(f"{'count':<12}{'ours':>12}{'paper':>12}")
    for k, v in PAPER.items():
        print(f"{k:<12}{ours[k]:>12,}{v:>12,}")


if __name__ == "__main__":
    main()

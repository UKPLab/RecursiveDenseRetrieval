"""Model-free parity snapshot of every reproduce/configs run.

Each configuration's searches and readouts run end to end on a small fixed corpus with the deterministic
hashing encoder of ``conftest.py``: prompt rendering, the search engine, every selection rule, views and
readouts. The top-20 ids and scores of every (config, run, readout) are frozen in
``tests/data/parity_snapshot.json`` on macOS arm64. On that platform a refactoring must reproduce them
exactly (ids) and to 1e-6 (scores); see tests/test_parity_snapshot.py for why other platforms skip the check.

    python tests/parity_snapshot.py            # regenerate the snapshot (only for intended changes)
"""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))

import yaml  # noqa: E402

import rdr  # noqa: E402
from conftest import CORPUS, FakeEncoder  # noqa: E402

QUERIES = ["Who is the uncle of Clio Goldsmith?", "Where is the Eiffel Tower?",
           "What does gradient descent do?", "Which magazine did the brother of James Goldsmith found?",
           "topic 3 filler", "French actress born in 1957"]
INSTRUCTION = "Given a question, retrieve documents that answer it"
SNAPSHOT = HERE / "data" / "parity_snapshot.json"
TOP = 20


def run_configs():
    out = {}
    for path in sorted((HERE.parent / "reproduce" / "configs").glob("*.yaml")):
        cfg = yaml.safe_load(path.read_text())
        enc = FakeEncoder()
        retr = rdr.RecursiveRetriever(enc, prompts=cfg["prompts"], query_batch_size=2, inflight=1)
        index = retr.build_index(CORPUS, show_progress_bar=False)
        instr = None if cfg["prompts"] == "multi-hop" else INSTRUCTION
        for run in cfg["runs"]:
            search = rdr.make_search(run["search"])
            readouts = {name: rdr.make_readout(spec) for name, spec in run["readouts"].items()}
            views = sorted({v for r in readouts.values() for v in r.requirements().views})
            needs = any(r.requirements().needs_embeddings for r in readouts.values())
            travs = retr.traverse(QUERIES, index, search=search, instruction=instr, views=views, keep_embeddings=needs)
            for name, ro in readouts.items():
                ranks = retr.read(travs, index, ro)
                out[f"{path.stem}/{run['name']}/{name}"] = [
                    {"ids": r.ids[:TOP].tolist(), "scores": [float(x) for x in r.scores[:TOP]]} for r in ranks]
            out[f"{path.stem}/{run['name']}/#states"] = [t.num_states() for t in travs]
    return out


if __name__ == "__main__":
    SNAPSHOT.parent.mkdir(exist_ok=True)
    snap = run_configs()
    SNAPSHOT.write_text(json.dumps(snap, indent=0, sort_keys=True))
    print(f"wrote {len(snap)} entries to {os.path.relpath(SNAPSHOT)}")

"""Every configuration in reproduce/configs builds, and every expected value names a run/readout of it."""
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

from rdr import make_readout, make_search  # noqa: E402

CONFIGS = sorted((Path(__file__).resolve().parents[1] / "reproduce" / "configs").glob("*.yaml"))


@pytest.mark.parametrize("path", CONFIGS, ids=[p.stem for p in CONFIGS])
def test_config_builds(path):
    cfg = yaml.safe_load(path.read_text())
    runs = {r["name"]: r for r in cfg["runs"]}
    for r in runs.values():
        make_search(r["search"])
        for spec in r["readouts"].values():
            make_readout(spec)
    for key in cfg["expected"]:
        if key == "metric":
            continue
        run, readout = key.split("/")
        assert run in runs and readout in runs[run]["readouts"], f"{path.name}: {key} has no run/readout"


def _load_runner():
    import importlib.util

    spec = importlib.util.spec_from_file_location("reproduce_run", Path(__file__).resolve().parents[1] / "reproduce" / "run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("path", CONFIGS, ids=[p.stem for p in CONFIGS])
def test_runner_builds_every_readout(path):
    """reproduce/run.py builds every readout spec of every configuration (names and dicts)."""
    run = _load_runner()
    cfg = yaml.safe_load(path.read_text())
    for r in cfg["runs"]:
        for spec in r["readouts"].values():
            run.build_readout(spec)
    legacy = run.build_readout({"name": "path_product", "backfill_root_ranking": True})
    assert type(legacy).__name__ == "Backfill"


def _synthetic_multihop(root: Path) -> None:
    import json

    d = root / "musique"
    d.mkdir(parents=True)
    corpus = [{"title": f"T{i}", "paragraph_text": f"paragraph {i} about topic {i % 3} and Clio Goldsmith"} for i in range(30)]
    (d / "musique_corpus.json").write_text(json.dumps(corpus))
    qs = [{"id": f"m{j}", "question": f"Who is related to topic {j % 3}?",
           "paragraphs": [dict(corpus[j], is_supporting=True), dict(corpus[j + 1], is_supporting=False)]} for j in range(4)]
    (d / "musique.json").write_text(json.dumps(qs))


def test_runner_and_aggregator_end_to_end(tmp_path, monkeypatch):
    """reproduce/run.py + aggregate.py on a synthetic MuSiQue with the hashing encoder (no model, no GPU)."""
    import json
    import sys

    from conftest import FakeEncoder

    run = _load_runner()
    _synthetic_multihop(tmp_path / "data")
    monkeypatch.setattr(run.rdr, "Encoder", lambda *a, **k: FakeEncoder())
    cfg = Path(__file__).resolve().parents[1] / "reproduce" / "configs" / "multihop_tree.yaml"
    out = tmp_path / "results"
    for shard in (0, 1):
        monkeypatch.setattr(sys, "argv", ["run.py", "--config", str(cfg), "--data-root", str(tmp_path / "data"),
                                          "--out", str(out), "--suites", "musique", "--index-cache", str(tmp_path / "cache"),
                                          "--shard", str(shard), "--num-shards", "2"])
        run.main()
    files = sorted(out.glob("*.json"))
    assert len(files) == 2
    res = json.loads(files[0].read_text())
    assert {"tree/global", "tree/root", "tree/recovery", "tree/assembly", "tree/selected"} <= set(res["runs"])

    import importlib.util

    spec = importlib.util.spec_from_file_location("reproduce_aggregate", Path(__file__).resolve().parents[1] / "reproduce" / "aggregate.py")
    agg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(agg)
    merged, incomplete = agg.load(str(out), "multihop_tree")
    assert not incomplete and len(merged[("musique", "musique")]["qids"]) == 4
    assert agg.suite_score("musique", list(merged.values()), "tree/global", "recall@5") is not None

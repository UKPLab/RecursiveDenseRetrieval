"""Every reproduce/configs run reproduces the frozen model-free snapshot (see tests/parity_snapshot.py)."""
import json

import pytest

pytest.importorskip("yaml")

from parity_snapshot import SNAPSHOT, run_configs  # noqa: E402


def test_configs_match_frozen_snapshot():
    frozen = json.loads(SNAPSHOT.read_text())
    now = run_configs()
    assert sorted(now) == sorted(frozen), "the set of (config, run, readout) entries changed"
    for key, ref in frozen.items():
        got = now[key]
        if key.endswith("#states"):
            assert got == ref, key
            continue
        for q, (a, b) in enumerate(zip(got, ref)):
            assert a["ids"] == b["ids"], f"{key} query {q}: ranking changed"
            # float32 scores differ in the last bits across torch/BLAS builds (about 1e-8); rankings must match exactly
            assert a["scores"] == pytest.approx(b["scores"], rel=0, abs=1e-6), f"{key} query {q}: scores changed"

"""Every reproduce/configs run reproduces the frozen model-free snapshot (see tests/parity_snapshot.py).

The snapshot is a refactoring guard for the machine it was frozen on (macOS arm64). On other CPU/BLAS builds
float32 sums round differently in the last bits: documents with near-equal scores (gaps of about 1e-8)
swap places, and rank-based fusions (Borda, RRF) turn such swaps into different fused scores. The test
therefore runs only on the snapshot's platform; the configs themselves run on every platform in
tests/test_reproduce_configs.py.
"""
import json
import platform
import sys

import pytest

pytest.importorskip("yaml")

from parity_snapshot import SNAPSHOT, run_configs  # noqa: E402

SNAPSHOT_PLATFORM = ("darwin", "arm64")

pytestmark = pytest.mark.skipif(
    (sys.platform, platform.machine()) != SNAPSHOT_PLATFORM,
    reason="the parity snapshot is frozen on macOS arm64; near-ties order differently on other float32 builds",
)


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
            # torch/transformers versions differ in the last float32 bits (about 1e-8); rankings must match exactly
            assert a["scores"] == pytest.approx(b["scores"], rel=0, abs=1e-6), f"{key} query {q}: scores changed"

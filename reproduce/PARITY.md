# Parity of the `rdr` package with the paper

The package was checked query by query against the runs that produced the paper's numbers. The checks
used the same model (RDR-8B), the same data and the same cached document embeddings, so only the query
side is under test: state rendering, search, readout and metrics. This file summarizes the results; the
large per-query dumps are not part of the repository.

- **Package version:** the snapshot of 2026-09-25. Later changes only touched the encoder path (sentence-transformers
  loading, RoPE dtype, input stripping) and the BRIGHT root strings; a smoke run of the current package
  agrees with these results.
- **Protocol:** strided query shards, batch size 8, 4096-token states, 200 candidates per state; multi-hop with
  states grouped per query, single-hop per slot, as in the paper's runs.
- **Reading the tables:** each cell is *package / paper (difference)*. A dash means the paper prints no
  value for that cell.

## Multi-hop (Recall@5, all queries)

76 of 88 cells lie within ±0.3 Recall@5 of the paper.

| Config · run/readout | MuSiQue | BrowseComp+ | FanOutQA | FRAMES |
|---|---:|---:|---:|---:|
| `multihop_tree · tree/global` | 80.21 / 80.14 (+0.07) | 25.13 / 25.28 (-0.15) | 38.08 / 37.78 (+0.30) | 77.49 / 77.41 (+0.08) |
| `multihop_tree · tree/mdr` | 57.88 / 57.55 (+0.33) | 16.18 / 16.32 (-0.14) | 45.66 / 45.64 (+0.02) | 72.08 / 72.14 (-0.06) |
| `multihop_tree · tree/path_product` | 76.02 / 75.97 (+0.05) | 21.54 / 21.63 (-0.09) | 36.24 / 36.44 (-0.20) | 76.74 / 76.71 (+0.03) |
| `multihop_tree · tree/recovery` | 81.50 / 81.45 (+0.05) | 24.39 / 25.28 (-0.89) | 38.35 / 40.66 (-2.31) | 77.63 / 77.89 (-0.26) |
| `multihop_tree · tree/recovery_alone` | 80.61 / 80.47 (+0.14) | 24.08 / 24.73 (-0.65) | 37.34 / 40.31 (-2.97) | 76.45 / 76.22 (+0.23) |
| `multihop_tree · tree/root` | 58.59 / 58.51 (+0.08) | 16.92 / 16.87 (+0.05) | 28.35 / 28.63 (-0.28) | 66.71 / 66.77 (-0.06) |
| `multihop_tree · tree/selected` | 80.21 / 80.14 (+0.07) | 25.15 / 25.28 (-0.13) | 38.23 / 38.00 (+0.23) | 77.51 / 77.43 (+0.08) |
| `multihop_tree · tree/selected_noroot` | 76.12 / 76.27 (-0.15) | 25.27 / 25.17 (+0.10) | 39.39 / 39.30 (+0.09) | 70.52 / 70.62 (-0.10) |
| `multihop_inference_forms · beam10/global` | 79.03 / 79.03 (+0.00) | 25.30 / 25.00 (+0.30) | 37.18 / 37.00 (+0.18) | 76.06 / 76.09 (-0.03) |
| `multihop_inference_forms · beam13/beamdr` | 48.34 / 48.17 (+0.17) | 12.63 / 12.23 (+0.40) | 40.62 / 41.30 (-0.68) | 61.13 / 60.81 (+0.32) |
| `multihop_inference_forms · beam13/global` | 78.80 / 78.59 (+0.21) | 24.56 / 24.32 (+0.24) | 37.06 / 37.11 (-0.05) | 75.61 / 75.50 (+0.11) |
| `multihop_inference_forms · beam13/mdr` | 47.01 / 47.12 (-0.11) | 10.03 / 9.54 (+0.49) | 41.09 / 40.86 (+0.23) | 58.36 / 58.41 (-0.05) |
| `multihop_inference_forms · beam13/path_product` | 58.83 / 58.74 (+0.09) | 16.92 / 16.87 (+0.05) | 28.35 / 28.63 (-0.28) | 66.78 / 66.83 (-0.05) |
| `multihop_inference_forms · beam5/beamdr` | 55.30 / 55.51 (-0.21) | 15.48 / 15.35 (+0.13) | 44.63 / 45.09 (-0.46) | 69.09 / 69.24 (-0.15) |
| `multihop_inference_forms · beam5/global` | 80.26 / 80.27 (-0.01) | 25.89 / 25.60 (+0.29) | 37.42 / 37.57 (-0.15) | 76.13 / 76.01 (+0.12) |
| `multihop_inference_forms · beam5/mdr` | 53.81 / 53.94 (-0.13) | 13.21 / 13.17 (+0.04) | 44.21 / 44.41 (-0.20) | 67.53 / 67.37 (+0.16) |
| `multihop_inference_forms · beam5/path_product` | 58.98 / 58.89 (+0.09) | 16.92 / 16.87 (+0.05) | 28.35 / 28.63 (-0.28) | 66.78 / 66.83 (-0.05) |
| `multihop_inference_forms · chain/global` | 80.69 / 80.72 (-0.03) | 23.33 / 23.13 (+0.20) | 37.95 / 37.70 (+0.25) | 74.20 / 74.09 (+0.11) |
| `multihop_inference_forms · chain/interp_0.5` | 65.05 / 64.91 (+0.14) | 21.08 / 20.77 (+0.31) | 31.08 / 31.29 (-0.21) | 64.70 / 64.38 (+0.32) |
| `multihop_inference_forms · chain/interp_0.8` | 61.73 / 61.73 (+0.00) | 19.03 / 18.93 (+0.10) | 29.37 / 29.42 (-0.05) | 68.54 / 68.62 (-0.08) |
| `multihop_inference_forms · chain/terminal` | 36.57 / 36.27 (+0.30) | 17.69 / 17.46 (+0.23) | 28.96 / 28.98 (-0.02) | 46.29 / 46.06 (+0.23) |
| `multihop_inference_forms · feedback/state` | 49.34 / 49.35 (-0.01) | 20.87 / 21.14 (-0.27) | 32.44 / 32.17 (+0.27) | 50.19 / 49.93 (+0.26) |

- **Recovery rows on BrowseComp+ and FanOutQA** (`tree/recovery`, `tree/recovery_alone`). With the
  package default for the recovery view (the chain-recovery instruction, Table 7) they are below the paper:
  −0.89 and −2.31 for "+ recovery" (Table 1), and −0.65 and −2.97 for "recovery alone" (Table 20). With the
  continuation instruction as the view wording they come within 0.34: BrowseComp+ 24.62 / 24.94 and
  FanOutQA 40.58 / 40.78 (recovery alone / + recovery), against the paper's 24.73 / 25.28 and
  40.31 / 40.66. The search and every other readout are identical under both wordings. The
  configurations use the package default.
- **Chain-emission readouts** (`beamdr`, `mdr`) emit whole chains one after another, so a near tie between
  two chains reorders a block of the ranking. They show the largest per-query differences.
- **Numerics.** With harness-side patches for the paper's GPU numerics and tie order (not part of the
  package), the package reproduces the paper runs' traversals bitwise for every query on all four suites,
  e.g. MuSiQue 80.14 / 58.51 and FanOutQA 37.78 / 28.63 for `tree/global` / `tree/root`.

## Single-hop (nDCG@10, Tables 24 and 27)

The final aggregation is from 2026-09-26. CoIR uses the paper's 17,901-query sample; 31 of its 34 shards were
done (16,401 queries).

| `singlehop_readouts` · run/readout | NanoBEIR | BRIGHT | TopiOCQA | ToolRet | CoIR |
|---|---:|---:|---:|---:|---:|
| `tree/root` | 66.73 / 66.55 (+0.18) | 28.98 / 28.99 (-0.01) | 63.51 / 63.37 (+0.14) | 46.32 / 46.44 (-0.12) | 77.88 / 78.56 (-0.68) |
| `tree/global` | 68.15 / 68.13 (+0.02) | 30.77 / 30.81 (-0.04) | 70.86 / 70.79 (+0.07) | 48.17 / 48.11 (+0.06) | 78.55 / 78.87 (-0.32) |
| `tree/path_product` | 67.25 / 67.20 (+0.05) | 29.74 / 29.63 (+0.11) | 66.56 / 66.31 (+0.25) | 47.13 / 47.24 (-0.11) | 77.49 / 77.87 (-0.38) |
| `tree/mdr` | 61.01 / 60.93 (+0.08) | 28.25 / 28.14 (+0.11) | 51.51 / 51.45 (+0.06) | 44.14 / 44.31 (-0.17) | 72.23 / 72.56 (-0.33) |
| `tree/selected` | 68.05 / 68.05 (+0.00) | 30.75 / 30.68 (+0.07) | 70.74 / 70.68 (+0.06) | 48.17 / 48.01 (+0.16) | 78.19 / 78.50 (-0.31) |
| `chain/global` | 67.25 / 67.21 (+0.04) | 30.40 / 30.34 (+0.06) | 66.87 / 66.86 (+0.01) | 46.99 / 46.91 (+0.08) | 78.25 / 78.44 (-0.19) |
| `chain/terminal` | 64.76 / 64.66 (+0.10) | 29.73 / 29.86 (-0.13) | 56.55 / 56.47 (+0.08) | 43.71 / 43.94 (-0.23) | 76.05 / 76.63 (-0.58) |
| `chain/interp_0.8` | 66.82 / 66.90 (-0.08) | 29.23 / 29.25 (-0.02) | 66.41 / 66.25 (+0.16) | 46.76 / 46.66 (+0.10) | 78.07 / 78.79 (-0.72) |
| `chain/interp_0.5` | 66.85 / 66.95 (-0.10) | 29.64 / 29.62 (+0.02) | 67.00 / 66.93 (+0.07) | 46.58 / 46.59 (-0.01) | 77.85 / 78.68 (-0.83) |
| `chain/interp_0.2` | 66.16 / 66.19 (-0.03) | 29.75 / 29.89 (-0.14) | 62.56 / 62.50 (+0.06) | 45.39 / 45.51 (-0.12) | 77.12 / 77.77 (-0.65) |
| `feedback/state` | 64.46 / 64.60 (-0.14) | 29.00 / 28.92 (+0.08) | 46.46 / 46.44 (+0.02) | 45.56 / 45.62 (-0.06) | 77.11 / 77.96 (-0.85) |
| `doc_as_query/global` | 64.80 / 64.73 (+0.07) | 29.21 / 29.27 (-0.06) | 61.81 / 61.70 (+0.11) | 41.74 / 41.85 (-0.11) | 77.49 / 77.60 (-0.11) |
| `doc_as_query/cor` | 47.13 / 46.96 (+0.17) | 17.37 / 17.48 (-0.11) | 48.04 / 47.95 (+0.09) | 30.31 / 30.28 (+0.03) | 42.22 / 42.18 (+0.04) |
| `beam5/beamdr` | 43.73 / 43.41 (+0.32) | 19.56 / 19.42 (+0.14) | 30.00 / 29.85 (+0.15) | 30.75 / 30.59 (+0.16) | 65.19 / 63.90 (+1.14) |
| `beam5/mdr` | 42.60 / 42.42 (+0.18) | 19.65 / 19.52 (+0.13) | 26.81 / 26.88 (-0.07) | 30.25 / 29.97 (+0.28) | 64.44 / 63.28 (+1.12) |
| `beam13/global` | 68.91 / 68.93 (-0.02) | 30.99 / 31.01 (-0.02) | 71.63 / 71.55 (+0.08) | 47.84 / 47.94 (-0.10) | 78.80 / 78.56 (+0.14) |
| `beam13/path_product` | 66.73 / 66.67 (+0.06) | 28.98 / 28.98 (+0.00) | 63.51 / 63.38 (+0.13) | 46.32 / 46.33 (-0.01) | 78.61 / 78.05 (+0.16) |
| `beam13/beamdr` | 40.42 / 39.91 (+0.51) | 16.65 / 16.49 (+0.16) | 30.54 / 30.29 (+0.25) | 28.25 / 28.37 (-0.12) | 63.80 / 62.55 (+1.00) |
| `beam13/mdr` | 38.14 / 38.05 (+0.09) | 16.56 / 16.31 (+0.25) | 25.89 / 25.86 (+0.03) | 27.17 / 27.38 (-0.21) | 62.30 / 61.34 (+1.01) |

- **NanoBEIR, BRIGHT, TopiOCQA, ToolRet.** The tree, chain, joint-feedback, document-as-query and
  beam/global arms lie within ±0.25 nDCG@10, and the chain-emission readouts within ±0.51. Of the queries,
  88–98% have the identical score.
- **CoIR.** The same arms lie between −0.85 and +0.16, and the chain-emission readouts up to +1.14.
- **Not checked:** the shallow-breadth runs (`singlehop_breadth`), the single-hop continuation runs
  (`singlehop_continuation`) and BRIGHT-Pro.

## Regression tests

- `tests/test_golden.py` pins the readout equations and the selection rules on hand-built traversals:
  the global readout, z-agreement, path product, RRF, Borda, CombMNZ, chain order and dedup.
- `tests/test_parity_snapshot.py` runs every configuration in `reproduce/configs` end to end with a
  deterministic hashing encoder and compares all rankings with a frozen snapshot.

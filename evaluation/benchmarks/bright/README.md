# BRIGHT

Official 12-domain BRIGHT v1.1 evaluation with full corpora and per-query
excluded IDs. Metric: NDCG@10.

- Data: downloaded automatically from pinned `mteb/BRIGHT` revision.
- One GPU: `TASK_FILTER=biology bash run.sh` (omit the filter for all domains).
- Eight GPUs: `bash run_8gpu.sh`.
- Backend: `../../standard/standard_eval.py`.

The wrapper is intentionally tiny: all standard benchmarks share the same
encoding, caching, recovery and trajectory implementation, while the adapter in
`standard_eval.py` retains BRIGHT's IDs, exclusions and domain instructions.

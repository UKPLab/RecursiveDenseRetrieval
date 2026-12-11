# NanoBEIR

All 13 official `sentence-transformers/NanoBEIR-en` tasks with per-split and
macro-average reporting. Metric: NDCG@10.

- Data: downloaded automatically from `sentence-transformers/NanoBEIR-en`.
- One GPU: `bash run.sh`.
- Eight GPUs: `bash run_8gpu.sh`.
- Backend: `../../standard/standard_eval.py`.

# CoIR

Code retrieval evaluation with official parent-task aggregation; the language
subtasks of CodeSearchNet and CSN-CCR are averaged into their parent scores.
Metric: NDCG@10.

- Data: downloaded automatically from the `CoIR-Retrieval/*` repositories.
- One GPU: `bash run.sh`.
- Eight GPUs: `bash run_8gpu.sh`.
- Backend: `../../standard/standard_eval.py`.

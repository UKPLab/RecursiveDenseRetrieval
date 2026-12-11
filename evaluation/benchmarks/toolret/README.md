# ToolRet

All ToolRet query tasks over the complete tool corpus. Results are reported per
query group, per tool category and as a macro mean. Metric: NDCG@10.

- Data: downloaded automatically from `mangopy/ToolRet-Tools` and
  `mangopy/ToolRet-Queries`.
- Run: `bash run.sh` (or `bash run_8gpu.sh`; the suite remains one task because
  all 35 groups share one corpus/cache and must have one writer).
- Backend: `../../standard/standard_eval.py`.

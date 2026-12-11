# MuSiQue

Recursive multi-hop document retrieval with document-only and dual-document
settings plus a separate `baseline_b3` / `recovery_b3_r1` / compute-matched
`b4` recovery ablation. Submitted by `../../multihop/slurm/submit_all.sh`; the
corpus is encoded once and reused. Metrics: recall at 1/5/10/20/50/100.

- Local one-GPU entry point: `bash run.sh` after setting the variables in
  `../../multihop/README.md`.
- Data: exact prepared project files; run `../../multihop/validate_data.py`.
- Backend: `../../multihop/multihop_eval.py`.

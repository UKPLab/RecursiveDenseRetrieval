# BrowseComp+

Exact 830-query, 100,195-document evaluation using both evidence and gold
qrels. This benchmark is document-only: it has no memory/knowledge-graph
channel. Submitted by `../../multihop/slurm/submit_all.sh`. Metrics: evidence
and gold recall at 1/5/10/20/50/100.

- Local one-GPU entry point: `bash run.sh` after setting the variables in
  `../../multihop/README.md`.
- Data: exact prepared 100,195-document corpus plus decrypted 830-query topics
  and qrels; run `../../multihop/validate_data.py`.
- Backend: `../../multihop/multihop_eval.py`.

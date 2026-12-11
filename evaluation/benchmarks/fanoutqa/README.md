# FanOutQA

Official source-group retrieval over exactly 40,209 documents. Submitted by
`../../multihop/slurm/submit_all.sh`. Metrics: source-group recall at
1/5/10/20/50/100.

- Local one-GPU entry point: `bash run.sh` after setting the variables in
  `../../multihop/README.md`.
- Data: exact prepared project corpus, 2,138 source-group qrels and derived
  sentence-to-document map; run `../../multihop/validate_data.py`.
- Backend: `../../multihop/multihop_eval.py`.

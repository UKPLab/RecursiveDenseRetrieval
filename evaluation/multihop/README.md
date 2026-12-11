# Recursive multi-hop evaluation

`multihop_eval.py` contains the MuSiQue, FanOutQA and BrowseComp+ loaders,
training-aligned recursive search and exact cache validation.

The RDR-8B mode is `--encoder-type dataset552_raw` (raw documents):

- raw passage text;
- `Instruct: ...\nQuery: {text}` queries;
- left padding, last-token pooling and L2 normalization.

`dataset5_embedding` is retained only to reproduce the historical no-space
query ablation. `dataset5` uses instructed documents (`Represent this text.`)
and `grithopper` is the GritLM compatibility path.

Data contracts (validated before launch):

- MuSiQue: the prepared document, query, qrel and optional memory files used by
  the project pipeline.
- FanOutQA: `fanoutqa_docs.jsonl`, `fanoutqa_dev_corpus.json`, `queries.tsv`
  and `qrel_source_groups.tsv`; the evaluator checks exactly 40,209 documents.
- BrowseComp+: `doc_ids.json`, `doc_texts.json`, `queries.tsv`,
  `qrel_evidence.txt`, `qrel_golds.txt`; it checks 830 queries and 100,195
  unique documents.

The exact `grithopper_sentence_to_doc_map.json` used for MuSiQue and FanOutQA
is a derived project artifact, not a file supplied by the public benchmark.
Likewise, FanOutQA uses the project's exact 2,138 source-group qrels. Until a
versioned evaluation-data bundle is published, a fresh clone needs these files
copied into the data directory; the evaluator cannot reconstruct them from a
similar public split without changing the protocol. This is an explicit data
release dependency, not missing evaluator code.

Validate a prepared directory without loading a model:

```bash
python validate_data.py --dataset musique --data-dir /path/to/musique
python validate_data.py --dataset fanoutqa --data-dir /path/to/fanoutqa
python validate_data.py --dataset browsecomp --data-dir /path/to/browsecomp_exact
```

Run one dataset locally on a single GPU (the benchmark-folder `run.sh` files
forward to the same command):

```bash
export DATA_DIR=/path/to/musique
export CHECKPOINT=/path/to/checkpoint-1450
export BASE_MODEL=Qwen/Qwen3-Embedding-8B
export MODEL_TAG=RDR-8B-checkpoint-1450
export OUTPUT_DIR=/path/to/results/musique/$MODEL_TAG
export CACHE_DIR=/path/to/cache
bash run_dataset.sh musique
```

Use `slurm/submit_all.sh` for the complete checkpoint campaign. It submits one
additional MuSiQue recovery-ablation job over the same encoded corpus
(`baseline_b3`, `recovery_b3_r1`, and the compute-matched `b4` control).

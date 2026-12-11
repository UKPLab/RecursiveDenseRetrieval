# Standard retrieval evaluation

`standard_eval.py` evaluates BRIGHT, CoIR, NanoBEIR and ToolRet from the
official public datasets. It preserves corpus IDs, qrels and BRIGHT excluded
IDs, and saves top-30 trajectories for diagnosis.

All four adapters call `datasets.load_dataset` directly. A first evaluation
therefore downloads the requested public dataset automatically. For a CPU-only
download/contract check before reserving GPUs:

```bash
python download_data.py --benchmark all --cache-dir /path/to/hf-cache
python download_data.py --benchmark bright --task-filter biology --cache-dir /path/to/hf-cache
```

Required environment variables are `MODEL_PATH`, `BASE_MODEL`, `OUTPUT_ROOT`
and `CACHE_ROOT`. Optional variables include `TASK_FILTER`, `BATCH_SIZE`,
`PASSAGE_BATCH_SIZE`, `QUERY_MAX_LENGTH`, `PASSAGE_MAX_LENGTH`, `MODEL_TAG`, `ENABLE_RECOVERY`,
`ENABLE_COUPLING_SWEEP`, `GPU_FAISS` and `DOCUMENT_INSTRUCTION`.

For RDR-8B, leave `DOCUMENT_INSTRUCTION` empty (raw documents). The launcher always adds
`--trainer-query-space`; set `LEGACY_QUERY_NO_SPACE=1` only for the historical
format ablation.

The 5.5.2 defaults use query length 4096 and passage length 2048. Keeping these
separate avoids silently evaluating long corpora with a training-mismatched
passage truncation policy.

Examples:

```bash
TASK_FILTER=biology bash standard/run_suite.sh bright
bash standard/run_8gpu.sh nanobeir
```

`GPU_FAISS=1` requests GPU search. The pip requirements install portable
`faiss-cpu`; when a CUDA-enabled FAISS build is absent, the evaluator logs a
warning and falls back to exact float32 CPU search without changing metrics.

The eight-GPU launcher uses disjoint task filters and merges after all workers
finish. It never lets two processes write the same task directory.

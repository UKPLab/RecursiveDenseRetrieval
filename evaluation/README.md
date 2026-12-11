# Recursive Dense Retrieval — evaluation package

Trainer-free evaluation code for the final RDR-8B checkpoint (trained on RRW with raw
documents). This folder is self-contained and has no dependency on the `rdr` package.

## Included benchmarks

| Benchmark | Metric / protocol | Executable entry point | Data acquisition from a fresh clone |
|---|---|---|---|
| BRIGHT (12 domains) | official NDCG@10, full corpus, excluded IDs | `benchmarks/bright/run.sh` | automatic public download |
| CoIR | official parent-task aggregation | `benchmarks/coir/run.sh` | automatic public download |
| NanoBEIR (13 tasks) | NDCG@10 | `benchmarks/nanobeir/run.sh` | automatic public download |
| ToolRet (35 query groups) | NDCG@10, per task/category | `benchmarks/toolret/run.sh` | automatic public download |
| MuSiQue | recall at 1/5/10/20/50/100 | `benchmarks/musique/run.sh` | prepared exact bundle required |
| FanOutQA | official source-group recall | `benchmarks/fanoutqa/run.sh` | prepared exact bundle required |
| BrowseComp+ | exact corpus, evidence/gold recall | `benchmarks/browsecomp_plus/run.sh` | prepared exact bundle required |

## RDR-8B encoding contract

The defaults are deliberate and must be kept aligned with training:

```text
Query:    Instruct: {task instruction}\nQuery: {query}
Document: {raw document text}
Pooling:  left padding + last non-padding token + L2 normalization
Lengths:  query 4096 tokens; passage 2048 tokens
```

Recovery queries use:

```text
Instruct: The previously retrieved document is a distractor. Given the query and this incorrect document, retrieve the correct document that satisfies the query.
Query: {query}
Retrieved Context:
Document 1: {provisional top-1 document}
```

The historical `Query:{query}` (no space) format remains available only as an
explicit compatibility ablation. It is not the 5.5.2 default.

## Layout

- `standard/`: one evaluator for BRIGHT, CoIR, NanoBEIR and ToolRet, plus
  single-GPU and eight-GPU launchers.
- `multihop/`: recursive retrieval evaluator and portable SLURM launchers.
- `benchmarks/`: executable per-benchmark entry points plus data/metric notes.

## Environment

Python 3.10–3.12 with PyTorch, Transformers, Datasets, NumPy, tqdm and FAISS is
the supported setup. Install the environment used by the project, then install
any absent evaluation dependencies:

```bash
pip install -r requirements-eval.txt
python preflight.py
```

Checkpoint directories may contain only `model.safetensors` and tokenizer
files. In that case pass `--base-model` so the configuration is loaded from the
base model.

## Quick start: standard suites

```bash
export MODEL_PATH=/path/to/checkpoint-1450
export BASE_MODEL=/path/to/Qwen3-Embedding-8B
export OUTPUT_ROOT=/path/to/results
export CACHE_ROOT=/path/to/cache

bash standard/run_suite.sh bright
bash standard/run_suite.sh coir
bash standard/run_suite.sh nanobeir
bash standard/run_suite.sh toolret
```

The same commands are exposed from each benchmark folder, so a user does not
need to know which shared evaluator implements it:

```bash
bash benchmarks/bright/run.sh       # one GPU
bash benchmarks/bright/run_8gpu.sh  # one eight-GPU node
```

BRIGHT, CoIR, NanoBEIR and ToolRet are downloaded automatically from their
public Hugging Face repositories. To download and validate data before booking
a GPU, run `python standard/download_data.py --benchmark all --cache-dir
/path/to/cache` (or select one benchmark/task).

`run_suite.sh` defaults to raw documents, the trainer-exact query delimiter,
recovery, the expanded coupling sweep, trajectory output and reusable corpus
caches. Use `TASK_FILTER=biology` for a small diagnostic.

For one eight-GPU node:

```bash
bash standard/run_8gpu.sh bright
```

## Quick start: SLURM multi-hop suite

Copy `multihop/slurm/campaign.env.example` to `campaign.env`, fill the paths,
transfer/verify the checkpoint if needed, and submit:

```bash
source multihop/slurm/campaign.env
bash multihop/slurm/submit_all.sh
```

The submission graph encodes each corpus once and makes retrieval depend on
that cache. MuSiQue and FanOutQA evaluate recursive document retrieval;
BrowseComp+ is document-only by design.

Unlike the four standard suites, the exact multi-hop protocol consumes derived
corpora, qrels and sentence-to-document provenance maps. These files are not
silently substituted with similarly named public data. Run
`python multihop/validate_data.py --dataset <name> --data-dir <path>` before
submission; see `multihop/README.md` for the exact manifest and provenance.

## Result artifacts

Standard tasks write `metrics.json`, `trajectories.jsonl.gz`, corpus mmap and
metadata. The suite aggregate is `summary.json`. Multi-hop runs write their
own `summary.json` plus cache manifests. Keep the complete output directory
when sharing results so scores remain auditable.

# Reproducing the paper

> `reproduce/` holds one configuration per group of tables. The runner performs one traversal per search and reads it with every readout of those tables, so readouts are compared on identical states (Appendix E). The aggregator prints each value next to the paper's.

Web page (interactive, with animations): https://ukplab.github.io/RecursiveDenseRetrieval/docs/reproduce/
All docs as Markdown: https://ukplab.github.io/RecursiveDenseRetrieval/llms.txt

| Config | Tables | Suites | Metric |
| --- | --- | --- | --- |
| multihop_tree.yaml | 1, 3, 15 (tree prefixes), 19, 20, 21 | MuSiQue, BrowseComp+, FanOutQA, FRAMES | Recall@5 (@10) |
| multihop_inference_forms.yaml | 3, 15 (breadth), 30, 32, 33 | same | Recall@5 |
| singlehop_tree.yaml | 2, 6 | BRIGHT, NanoBEIR, ToolRet, CoIR, TopiOCQA | nDCG@10 |
| singlehop_readouts.yaml | 3, 24, 27 | same, CoIR on the seeded 17,901-query sample | nDCG@10 |
| singlehop_continuation.yaml | 14 | BRIGHT, NanoBEIR, ToolRet, TopiOCQA | nDCG@10 |
| singlehop_breadth.yaml | 2 (ablation) | BRIGHT, NanoBEIR, ToolRet, CoIR, TopiOCQA | nDCG@10 |

```bash
pip install -e ".[eval]"

python reproduce/run.py --config reproduce/configs/multihop_tree.yaml \
    --model UKPLab/RDR-8B --data-root data/ --out results/ \
    --encode-device cuda:0 --index-device cuda:1 --shard 0 --num-shards 8 --exact

python reproduce/aggregate.py --config reproduce/configs/multihop_tree.yaml --results results/
```

## Data

The single-hop suites load from the Hugging Face Hub with the paper's repositories, splits, pinned revisions and instruction strings. TopiOCQA and the multi-hop suites read prepared files from `--data-root`; `reproduce/README.md` lists their layout. The data is not redistributed: a script per suite in `reproduce/data/` downloads it from the public source and checks it against the sha256 of the paper's files; the FanOutQA script follows. BrowseComp+ decrypts its queries on your machine: keep that folder local, the benchmark asks that its data never appears online as plain text. Relevance labels follow the paper: supporting paragraphs (MuSiQue), evidence documents (BrowseComp+, not its smaller gold set; evidence is the harder setting), and any passage of a relevant source group (FanOutQA, FRAMES).

```bash
python reproduce/data/prepare_musique.py    --out data/musique
python reproduce/data/prepare_browsecomp.py --out data/browsecomp    # decrypts locally; keep it private
python reproduce/data/prepare_frames.py     --out data/frames
python reproduce/data/prepare_topiocqa.py   --out data/topiocqa_1m   # CC BY-NC-SA 4.0
```

## Exact mode

- `--exact` reproduces the batch composition of the paper's query states: fixed consecutive encoder batches, states grouped per query (multi-hop) or one encoder call per slot (single-hop). bf16 embeddings depend slightly on which texts share a batch. Document embeddings are computed anew in either mode, so a few near-tied ranks can still differ.
- Budgets as in the paper: query states up to 4096 tokens (2048 in the shallow breadth configuration), documents 512 tokens (multi-hop passages) or 8192 tokens (single-hop corpora).
- `--shard i --num-shards n` splits the queries; the aggregator only reports a task when all of its shards are present.

## What is not in the package

- Training and the RRW training data.
- LLM reranking (Appendix I) and the baselines with other encoders.
- BRIGHT-Pro, which is scored with the benchmark's official evaluation code.

Scores are compared per cell; the aggregation follows the paper (task macro for NanoBEIR and BRIGHT, 35-group macro for ToolRet, ten-dataset macro for CoIR, query mean for TopiOCQA and the multi-hop suites). See [Evaluation](https://ukplab.github.io/RecursiveDenseRetrieval/docs/evaluation.md).

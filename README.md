<p align="center">
  <img src="https://raw.githubusercontent.com/UKPLab/RecursiveDenseRetrieval/main/assets/rdr_logo.png" alt="RDR logo" width="96">
</p>

<h1 align="center">Recursive Dense Retrieval</h1>

<p align="center">
  One instruction-conditioned encoder, recursive search, and a global readout,<br>
  for single-hop and multi-hop retrieval.
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.18472"><img src="https://img.shields.io/badge/arXiv-2612.18472-b31b1b?logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://ukplab.github.io/RecursiveDenseRetrieval/"><img src="https://img.shields.io/badge/Website-RDR-1f6feb?logo=googlechrome&logoColor=white" alt="Website"></a>
  <a href="https://huggingface.co/UKPLab/RDR-8B"><img src="https://img.shields.io/badge/Hugging%20Face-UKPLab%2FRDR--8B-FFD21E?logo=huggingface&logoColor=black" alt="Model on Hugging Face"></a>
  <a href="https://ukplab.github.io/RecursiveDenseRetrieval/docs/"><img src="https://img.shields.io/badge/Docs-API%20%26%20guides-4c51bf?logo=readthedocs&logoColor=white" alt="Docs"></a>
  <a href="https://youtu.be/URnn6EVX2gU"><img src="https://img.shields.io/badge/Video-YouTube-FF0000?logo=youtube&logoColor=white" alt="Video"></a>
  <a href="https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue" alt="License"></a>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.18472">Paper</a> ·
  <a href="https://ukplab.github.io/RecursiveDenseRetrieval/docs/quickstart/">Quickstart</a> ·
  <a href="https://ukplab.github.io/RecursiveDenseRetrieval/combinations/">Combinations</a> ·
  <a href="#rdr-in-agents-skill-mcp-and-browsecomp-plus">Agent skill &amp; MCP</a> ·
  <a href="https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/REPRODUCE.md">Reproduce the paper</a>
</p>

<details>
<summary><b>Cite RDR (BibTeX)</b></summary>

```bibtex
@misc{erker2026recursivedenseretrieval,
  title         = {Recursive Dense Retrieval},
  author        = {Erker, Justus-Jonas and Paul, Indraneil and Yadav, Nishchay and Reimers, Nils and Glava{\v{s}}, Goran and Gurevych, Iryna},
  year          = {2026},
  eprint        = {2612.18472},
  archivePrefix = {arXiv},
  primaryClass  = {cs.IR},
  url           = {https://arxiv.org/abs/2612.18472}
}
```

</details>

---

RDR is a dense retriever that decides itself what to retrieve next. An instruction, the query and the documents
observed so far form a **state**. The encoder maps each state to one query vector, which searches a fixed document
index. Each retrieved document can be appended to the state and encoded again. Repeating this builds a retrieval
tree, and the **global readout** scores every retained candidate with all states of the tree. There is no query
decomposition and no LLM call during retrieval: the next query is an embedding of what has been found so far.

Because the instruction is part of the state, one encoder does both jobs. With the *recovery* instruction it
refines a single-hop query. With the *continuation* instruction it follows a multi-hop evidence chain.

## Installation

```bash
pip install git+https://github.com/UKPLab/RecursiveDenseRetrieval            # imports as `rdr`
# benchmark loaders for reproduce/:  pip install "recursive-dense-retrieval[eval] @ git+https://github.com/UKPLab/RecursiveDenseRetrieval"
# MCP server of the agent skill:      pip install "recursive-dense-retrieval[mcp] @ git+https://github.com/UKPLab/RecursiveDenseRetrieval"
```

The distribution is `recursive-dense-retrieval`; the import name is `rdr`. Do not `pip install rdr`: that is an
unrelated PyPI project which also installs a module named `rdr` and overwrites this package's `rdr/__init__.py`.

- **Requirements.** Python ≥ 3.10, PyTorch ≥ 2.3, sentence-transformers 3.x–6.x and transformers ≥ 4.51.1.
- **Model.** [UKPLab/RDR-8B](https://huggingface.co/UKPLab/RDR-8B) is fine-tuned from Qwen3-Embedding-8B. It
  loads as a sentence-transformers model (last-token pooling, normalized, 4096 dimensions) and needs about 16 GB
  of GPU memory in bf16.
- **Hardware.** Everything also runs on CPU, slowly. Weights load in bf16 on every device by default (about 16 GB
  of RAM); pass `torch_dtype="float32"` for fp32 (about 32 GB).
- **Cost.** The default search, RDR(4, 3), encodes up to 40 states per query: about 1 s per MuSiQue query on one
  A100-80GB, after the documents have been encoded once.

## Quickstart

```python
from rdr import RecursiveRetriever

retriever = RecursiveRetriever("UKPLab/RDR-8B")        # multi-hop prompts, TreeSearch(4, 3), GlobalReadout()
docs = {
    "d1": "The novel Harbor Lights was written by Mara Voss.",
    "d2": "Mara Voss was born in Linz, Austria, in 1961.",
    "d3": "Linz lies on the Danube, the second-longest river in Europe.",
}
index = retriever.build_index(docs)                      # every document is encoded once

query = "Which river flows through the birthplace of the author of Harbor Lights?"
hits = retriever.search(query, index, top_k=3)
for hit in hits:
    print(hit["corpus_id"], round(hit["score"], 3), docs[hit["corpus_id"]])
```

`search` returns the hits ranked by score, in the format of sentence-transformers' `semantic_search`. Each hit is
a dictionary with three keys:

- `corpus_id`: the document's id from your corpus, e.g. `"d3"`;
- `score`: its readout score (higher ranks first);
- `index`: its row in the index; `index.text(hit["index"])` returns the stored text.

A list of queries returns one such list of hits per query.

**Change the search, keep the readout.** The global readout is the default for every search. Realized outputs,
such as a beam's chains, must be requested explicitly:

```python
from rdr import ChainSearch, BeamSearch, ProbabilityChain, recovery_fusion

retriever.search(query, index, search=ChainSearch(depth=4))                                  # 4 states
retriever.search(query, index, search=BeamSearch(width=5))                                   # beam, global readout
retriever.search(query, index, search=BeamSearch(width=5), readout=ProbabilityChain())       # BeamDR's output
retriever.search(query, index, readout=recovery_fusion())                                    # + recovery view
```

**Single-hop.** Use the recovery instruction at every context level, and the benchmark's own root instruction:

```python
from rdr import RecursiveRetriever, instructions

retriever = RecursiveRetriever("UKPLab/RDR-8B", prompts="single-hop")
hits = retriever.search(query, index, instruction=instructions.root_for("nanobeir", "NanoSciFact"))
```

**Two GPUs.** Keep the encoder and the exact fp16 index search on separate devices. Query batches overlap:
while one batch is encoded, the next is searched.

```python
retriever = RecursiveRetriever("UKPLab/RDR-8B", encode_device="cuda:0", index_device="cuda:1")
```

## Many recursive retrieval methods, one package

Besides RDR's own tree search and global readout, `rdr` implements the search and readout strategies of other
iterative dense retrieval methods, so that they can be compared under the same encoder and index. Among them are
beam search as in MDR and BeamDR, pseudo-relevance feedback as in ANCE-PRF, refinement chains as in DC-PRF,
document-as-query expansion as in COR, and rank fusion such as RRF and Borda. Every search can be combined with
every readout.

<p align="center">
  <img src="https://raw.githubusercontent.com/UKPLab/RecursiveDenseRetrieval/main/assets/search_readout_families.png" width="92%" alt="Search and readout strategies under the same encoder">
</p>

*Five search and readout families under the same encoder (Figure 2 of the paper). The numbers are the change over
the root query in multi-hop Recall@5 and single-hop nDCG@10.*

The docs describe every [search strategy](https://ukplab.github.io/RecursiveDenseRetrieval/docs/search/) and
[readout](https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/) with an animation, as well as
[prompts](https://ukplab.github.io/RecursiveDenseRetrieval/docs/concepts/states/),
[devices and batching](https://ukplab.github.io/RecursiveDenseRetrieval/docs/execution/) and the
[benchmark loaders](https://ukplab.github.io/RecursiveDenseRetrieval/docs/evaluation/). The
[API reference](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/) lists every class and parameter.
**Is a method missing? Pull requests are welcome.**

## Results

**Multi-hop retrieval**, Recall@5 (Table 1 of the paper):

| Model / configuration | MuSiQue | BrowseComp+ | FanOutQA | FRAMES |
|---|---:|---:|---:|---:|
| Qwen3-Embedding-8B, q₀ | 63.16 | 14.70 | 26.79 | 67.80 |
| GRITHopper-7B, recursive | 78.55 | 12.98 | 31.96 | 74.08 |
| RDR(1, 0) (q₀) | 58.51 | 16.87 | 28.63 | 66.77 |
| **RDR(4, 3)** | **80.14** | **25.28** | **37.78** | **77.41** |
| + recovery (z-agreement) | 81.45 | 25.28 | 40.66 | 77.89 |
| + Assembly | 79.62 | 23.63 | 49.29 | 79.20 |

Relevance labels differ per benchmark (paper, Appendix A.1 and A.3). MuSiQue credits supporting paragraphs, and
FanOutQA and FRAMES credit any passage of a relevant source group. BrowseComp+ credits its **evidence** documents
(`qrel_evidence`, 6.10 per query), as its official evaluator does, not the smaller gold set (`qrel_golds`, 2.90 per
query, a subset of evidence). Recall against evidence is the harder setting, so BrowseComp+ numbers are only
comparable with other results on evidence qrels.

**Single-hop retrieval**, nDCG@10 (Table 2 of the paper; BRIGHT-Pro reports α-nDCG@10):

| Model / configuration | BRIGHT | NanoBEIR | ToolRet | CoIR | TopiOCQA | Avg. | BRIGHT-Pro |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-Embedding-8B | 23.17 | 71.74 | 44.72 | 79.93 | 59.40 | 55.79 | 43.76 |
| BGE-Reasoner-8B | 36.97 | 60.90 | 42.26 | 65.32 | 41.85 | 49.46 | 61.82 |
| RDR(1, 0) (q₀, no context) | 29.02 | 66.55 | 46.45 | 78.77 | 63.37 | 56.83 | 55.92 |
| **RDR(4, 3)** | 30.84 | 68.13 | 48.04 | 78.88 | 70.79 | **59.34** | 61.13 |

**Search × readout** under one encoder (Table 3). Multi-hop is mean Recall@5 over four suites; single-hop is
mean nDCG@10 over five suites:

| Search / readout | Multi-hop | Single-hop |
|---|---:|---:|
| Root query | 42.70 | 56.78 |
| as in ANCE-PRF: joint feedback / single vector | 38.15 | 52.71 |
| as in DC-PRF: chain / last state, root-interpolated | 44.68 | 57.57 |
| as in BeamDR: beam (W=5) / probability chain | 46.30 | n/a |
| as in COR: document-as-query tree / rank fusion | 30.08 | n/a |
| chain / global readout | 53.91 | 57.95 |
| beam (W=13) / global readout | 53.88 | 59.60 |
| **RDR: learned tree / global readout** | **55.15** | **59.34** |

The [configurator](https://ukplab.github.io/RecursiveDenseRetrieval/combinations/) lists every measured combination
per suite.

## RDR in agents: skill, MCP and BrowseComp-Plus

**Skill** in the Agent Skills format (Claude Code, Codex, OpenCode, Cursor, pi and others), installed with
[skills](https://github.com/vercel-labs/skills). It gives an assistant RDR's search tools, as an MCP server or as
Python functions, for any question:

```bash
npx skills add UKPLab/RecursiveDenseRetrieval
```

**MCP server** without the skill installer: build an index once, then serve `recursive_search`, `search` and
`get_document` on stdio (`--http 8765` for streamable HTTP). Client configs for Claude Code, Codex, OpenCode and
Cursor are in [`skills/recursive-dense-retrieval/references/harness.md`](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/skills/recursive-dense-retrieval/references/harness.md).

```bash
python skills/recursive-dense-retrieval/scripts/rdr_tools.py index corpus.jsonl ./rdr_index
python skills/recursive-dense-retrieval/scripts/rdr_tools.py serve ./rdr_index
```

**BrowseComp-Plus:** [`browsecomp_plus/`](https://github.com/UKPLab/RecursiveDenseRetrieval/tree/main/browsecomp_plus) holds the agent harnesses (pi and OpenCode), the
retrieval services, the official evaluation and all results by query id. In this additional experiment, which is not
part of the paper, DeepSeek V4.1 Flash in pi with RDR as the dense search tool reaches 85.18% accuracy against 81.93% with Qwen3-Embedding-8B. With BM25 keyword search added to
both, the two are level (88.80% vs. 88.19%). No benchmark text and no agent trajectories are published. Agent runs
depend on the LLM and its sampling, so they are not meant to be reproduced exactly; the retrieval experiments
below are.
[`browsecomp_plus/own_collection/`](https://github.com/UKPLab/RecursiveDenseRetrieval/tree/main/browsecomp_plus/own_collection) runs the same agent setup on your own collection.

## Reproducing the retrieval experiments

Every number in the paper's retrieval tables comes from retrieval alone: the encoder, the search and the readout,
with no LLM and no agent harness. These runs are meant to be reproduced exactly.
[`REPRODUCE.md`](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/REPRODUCE.md) reproduces the RDR-8B
numbers of Tables 1–3 and of the appendix tables read from the same runs, with Python code. It shows the exact
prompts the encoder reads for each dataset, with real first- and second-hop samples, and how to configure your own
runs. [`reproduce/`](https://github.com/UKPLab/RecursiveDenseRetrieval/tree/main/reproduce) holds one configuration
per table, a runner and an aggregator that compares the results with the paper. The single-hop suites load from the
Hugging Face Hub; [`reproduce/README.md`](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/reproduce/README.md)
explains how to prepare the multi-hop data from the public sources.

## Citation

If you use RDR, RDR-8B or the `rdr` package, please cite the paper
([arXiv:2612.18472](https://arxiv.org/abs/2612.18472)):

```bibtex
@misc{erker2026recursivedenseretrieval,
  title         = {Recursive Dense Retrieval},
  author        = {Erker, Justus-Jonas and Paul, Indraneil and Yadav, Nishchay and Reimers, Nils and Glava{\v{s}}, Goran and Gurevych, Iryna},
  year          = {2026},
  eprint        = {2612.18472},
  archivePrefix = {arXiv},
  primaryClass  = {cs.IR},
  url           = {https://arxiv.org/abs/2612.18472}
}
```

## License

Apache-2.0 (see [LICENSE](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/LICENSE)). RDR-8B is fine-tuned from Qwen3-Embedding-8B (Apache-2.0).

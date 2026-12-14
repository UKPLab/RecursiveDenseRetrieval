<p align="center">
  <img src="assets/rdr_logo.png" alt="RDR logo" width="96">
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
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue" alt="License"></a>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.18472">Paper</a> ·
  <a href="https://ukplab.github.io/RecursiveDenseRetrieval/docs/quickstart/">Quickstart</a> ·
  <a href="https://ukplab.github.io/RecursiveDenseRetrieval/combinations/">Combinations</a> ·
  <a href="#rdr-in-agents-skill-mcp-and-browsecomp-plus">Agent skill &amp; MCP</a> ·
  <a href="REPRODUCE.md">Reproduce the paper</a>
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

RDR is a dense retriever that searches recursively. An instruction, the query and the documents observed so far
form a **state**. The encoder maps each state to one query vector, which searches a fixed document index. Each
retrieved document can be appended to the state and encoded again. Repeating this builds a retrieval tree. The
**global readout** then scores every retained candidate with all states of the tree.

Because the instruction is part of the state, one encoder does both jobs. With the *recovery* instruction it
refines a single-hop query. With the *continuation* instruction it follows a multi-hop evidence chain.

The package `rdr` implements this operator. Dense retrieval, pseudo-relevance feedback, refinement chains, beam
retrieval and document-as-query expansion are all instances of it:

<p align="center">
  <img src="assets/search_readout_families.png" width="92%" alt="Search and readout strategies under the same encoder">
</p>

*Search and readout strategies under the same encoder (Figure 2 of the paper):*

- *(a) Pseudo-relevance feedback encodes observations jointly into one query vector.*
- *(b) As in DC-PRF, a refinement chain reads out its last state, interpolated with the root.*
- *(c) Beam retrievers return realized paths, each document scored by its own chain.*
- *(d) Promoting retrieved documents to queries fuses parallel lists by rank.*
- *(e) RDR scores every retained candidate with all learned states.*

*The numbers are the change over the root query in multi-hop Recall@5 and single-hop nDCG@10.*

## Installation

```bash
pip install git+https://github.com/UKPLab/RecursiveDenseRetrieval
# benchmark loaders for reproduce/:  pip install "recursive-dense-retrieval[eval] @ git+https://github.com/UKPLab/RecursiveDenseRetrieval"
```

- **Requirements.** Python ≥ 3.10, PyTorch ≥ 2.1, sentence-transformers 3.x–6.x and transformers ≥ 4.51.
- **Model.** [UKPLab/RDR-8B](https://huggingface.co/UKPLab/RDR-8B) is fine-tuned from Qwen3-Embedding-8B. It
  loads as a sentence-transformers model (last-token pooling, normalized, 4096 dimensions) and needs about 16 GB
  of GPU memory in bf16.
- **Hardware.** Everything also runs on CPU in fp32.

## Quickstart

```python
from rdr import RecursiveRetriever

retriever = RecursiveRetriever("UKPLab/RDR-8B")        # multi-hop prompts, TreeSearch(4, 3), GlobalReadout()
index = retriever.build_index({
    "d1": "The novel Harbor Lights was written by Mara Voss.",
    "d2": "Mara Voss was born in Linz, Austria, in 1961.",
    "d3": "Linz lies on the Danube, the second-longest river in Europe.",
})
hits = retriever.search("Which river flows through the birthplace of the author of Harbor Lights?", index, top_k=3)
# [{"corpus_id": ..., "score": ..., "index": ...}, ...]  (semantic_search-style hits)
```

**Change the search, keep the readout.** The global readout is the default for every search. Realized outputs,
such as a beam's chains, must be requested explicitly:

```python
from rdr import ChainSearch, BeamSearch, ProbabilityChain, recovery_fusion

retriever.search(queries, index, search=ChainSearch(depth=4))                                  # 4 states
retriever.search(queries, index, search=BeamSearch(width=5))                                   # beam, global readout
retriever.search(queries, index, search=BeamSearch(width=5), readout=ProbabilityChain())       # BeamDR's output
retriever.search(queries, index, readout=recovery_fusion())                                    # + recovery view
```

**Single-hop.** Use the recovery instruction at every context level, and the benchmark's own root instruction:

```python
from rdr import RecursiveRetriever, instructions

retriever = RecursiveRetriever("UKPLab/RDR-8B", prompts="single-hop")
hits = retriever.search(queries, index, instruction=instructions.root_for("nanobeir", "NanoSciFact"))
```

**Two GPUs.** Keep the encoder and the exact fp16 index search on separate devices. Query batches overlap:
while one batch is encoded, the next is searched.

```python
retriever = RecursiveRetriever("UKPLab/RDR-8B", encode_device="cuda:0", index_device="cuda:1")
```

## What is in the package

| | |
|---|---|
| **Search strategies** (which states form) | `TreeSearch` (RDR(H, b), default H=4, b=3), `ChainSearch`, `BreadthSearch` (RDR(2, m)), `BeamSearch` (as in MDR/BeamDR), `DocAsQuerySearch` (as in COR), `JointFeedback` (as in ANCE-PRF), `DenseSearch` |
| **Readouts** (how scores become a ranking) | `GlobalReadout` (Eq. 1, default); realized: `PathProduct`, `ProbabilityChain`, `SequenceSum`, `ChainOrder`, `TerminalState`; fusion: `RRF`, `PostOrderRRF`, `Borda`, `CombMNZ`, `MaxOverStates`; model-based: `RootInterpolation`, `Assembly`, `StateReadout`; views: `recovery_fusion`, `ZAgreement`; wrappers: `Restrict`, `Backfill` |
| **Prompts** | presets `"multi-hop"`, `"single-hop"`, `"single-hop-continuation"`, `"bright-pro"`; instructions by key (`rdr.instructions`); fully custom `PromptConfig` |
| **Execution** | level-synchronous batching, separate encode and index devices, in-flight query batches, CPU fallback, exact reproduction mode |
| **Index** | `DenseIndex` (exact, fp16 on GPU or CPU) behind the `rdr.index.Index` protocol; optional `FaissIndex` (`pip install "recursive-dense-retrieval[faiss]"`) |
| **Reproduction variants** | `reproduce/compat.py` (repository only, not in the package): GRITHopper-style trees (`LegacyTreeSearch`) and other per-state score maps (`NormalizedGlobalReadout`) |
| **Evaluation** | Recall@k over gold groups, nDCG@k, α-nDCG@k; loaders for BRIGHT, NanoBEIR, CoIR, ToolRet, TopiOCQA, MuSiQue, BrowseComp+, FanOutQA, FRAMES |

Every class and parameter is documented in the [API reference](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/).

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
Cursor are in [`skills/recursive-dense-retrieval/references/harness.md`](skills/recursive-dense-retrieval/references/harness.md).

```bash
python skills/recursive-dense-retrieval/scripts/rdr_tools.py index corpus.jsonl ./rdr_index
python skills/recursive-dense-retrieval/scripts/rdr_tools.py serve ./rdr_index
```

**BrowseComp-Plus:** [`browsecomp_plus/`](browsecomp_plus/) holds the agent harnesses (pi and OpenCode), the
retrieval services, the official evaluation and all results by query id. With DeepSeek V4.1 Flash in pi, RDR as the
dense search tool reaches 85.18% accuracy against 81.93% with Qwen3-Embedding-8B. With BM25 keyword search added to
both, the two are level (88.80% vs. 88.19%). No benchmark text and no agent trajectories are published.
[`browsecomp_plus/own_collection/`](browsecomp_plus/own_collection/) runs the same agent setup on your own collection.

## Reproducing the paper

[`REPRODUCE.md`](REPRODUCE.md) reproduces every table with Python code. It shows the exact prompts the encoder
reads for each dataset, with real first- and second-hop samples, and how to configure your own runs.
[`reproduce/`](reproduce/) holds one configuration per table, a runner that reads each saved traversal with every
readout of that table, and an aggregator that compares the results with the paper. See
[`reproduce/README.md`](reproduce/README.md) for data preparation and the exact batching mode.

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

Apache-2.0 (see [LICENSE](LICENSE)). RDR-8B is fine-tuned from Qwen3-Embedding-8B (Apache-2.0).

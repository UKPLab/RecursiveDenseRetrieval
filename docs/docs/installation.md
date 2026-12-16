# Installation

> Install from GitHub. rdr builds on sentence-transformers and PyTorch, and runs on GPUs or CPU.

Web page (interactive, with animations): https://ukplab.github.io/RecursiveDenseRetrieval/docs/installation/
All docs as Markdown: https://ukplab.github.io/RecursiveDenseRetrieval/llms.txt

```bash
pip install git+https://github.com/UKPLab/RecursiveDenseRetrieval

# with the benchmark loaders used in reproduce/ (datasets, pyyaml)
pip install "recursive-dense-retrieval[eval] @ git+https://github.com/UKPLab/RecursiveDenseRetrieval"

# with the MCP server of the agent skill
pip install "recursive-dense-retrieval[mcp] @ git+https://github.com/UKPLab/RecursiveDenseRetrieval"

# from a clone, editable
git clone https://github.com/UKPLab/RecursiveDenseRetrieval
cd RecursiveDenseRetrieval && pip install -e ".[eval,dev]"
```

```python
import rdr
print(rdr.__version__)
```

The distribution is `recursive-dense-retrieval`; the import name is `rdr`. Do not run `pip install rdr`: that is an unrelated PyPI project which also installs a module named `rdr` and overwrites this package.

## Requirements

- Python ≥ 3.10, PyTorch ≥ 2.3, sentence-transformers 3.x–6.x, transformers ≥ 4.51.1.
- **The model.** [UKPLab/RDR-8B](https://huggingface.co/UKPLab/RDR-8B) is fine-tuned from Qwen3-Embedding-8B and loads as a sentence-transformers model (last-token pooling, normalized, 4096 dimensions). Its bf16 weights need about 16 GB of GPU memory.
- **The index.** Documents are encoded once. The exact search keeps the vectors in fp16 on the index device: 1M documents take 8.2 GB. A second GPU for the index keeps the encoder's GPU free ([Devices & batching](https://ukplab.github.io/RecursiveDenseRetrieval/docs/execution.md)).
- **CPU.** Everything runs on CPU, which is practical for small models and tests, and slow for an 8B encoder. Weights load in bf16 on every device by default (RDR-8B: about 16 GB of RAM); pass `torch_dtype="float32"` for fp32 (about 32 GB).

## What RDR does not need

No LLM, reader or reranker: every search state is one encoder call plus one lookup in the fixed index. The index is never re-encoded during search, so it can be built offline and reused.

Continue with the [Quickstart](https://ukplab.github.io/RecursiveDenseRetrieval/docs/quickstart.md).

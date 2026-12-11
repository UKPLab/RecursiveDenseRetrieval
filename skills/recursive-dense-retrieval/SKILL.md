---
name: recursive-dense-retrieval
description: Search a fixed document collection with Recursive Dense Retrieval (RDR, model UKPLab/RDR-8B) - index a corpus once, then call recursive_search, search and get_document from Python, the command line, or a long-running MCP server that an interactive assistant (Claude Code, Codex, OpenCode, Cursor) uses for any question. Use when you or an assistant need evidence that spans several connected documents (a bridge entity, a chain of facts), or to add RDR search to a RAG pipeline.
---

# Recursive Dense Retrieval (RDR)

RDR is a dense retriever that searches recursively. It embeds the question, retrieves documents, then embeds the
question together with the documents found so far to retrieve the next ones. One call builds a small search tree
(4 levels, 3 branches per state) and ranks every document it reached with all states of the tree (the global
readout). It only embeds: no LLM runs inside the retriever.

Paper results, multi-hop Recall@5 (Table 1): MuSiQue 80.1 vs 63.2 for Qwen3-Embedding-8B, BrowseComp-Plus 25.3 vs
14.7, FanOutQA 37.8 vs 26.8, FRAMES 77.4 vs 67.8.

## The three tools

| Need | Tool | What it runs |
|---|---|---|
| A question that needs several connected documents | `recursive_search(question, top_k=20)` | multi-hop preset, `TreeSearch(4, 3)`, global readout |
| A short lookup: a name, keywords, one sub-question | `search(query, top_k=20)` | single-hop preset (recovery tree, the paper's single-hop protocol) |
| The full text of a hit | `get_document(doc_id)` | — |

`scripts/rdr_tools.py` implements all three on top of the `rdr` package. Each hit is
`{"doc_id", "title", "score", "text"}`, with the best passage of each document as `text`.

## Setup (once per corpus)

1. Install: `pip install git+https://github.com/UKPLab/RecursiveDenseRetrieval` (and `pip install mcp` for the
   server). RDR-8B needs about 16 GB of GPU memory in bf16; it also runs on CPU in fp32, slowly.
2. Write the collection as JSONL, one document per line: `{"id": "...", "text": "...", "title": "..."}`
   (title optional).
3. Build the index (a new, empty directory):
   `python scripts/rdr_tools.py index corpus.jsonl ./rdr_index`
   Documents are split into passages of 300 words (`--chunk-words`); RDR's multi-hop passages were at most 512
   tokens. The title is repeated on every passage. Scores are max-pooled per document, so each document appears
   once in the results.
4. Check with a real question:
   `python scripts/rdr_tools.py search ./rdr_index "the complete question"` (add `--single` for `search`).

## Connect it to a harness

- **MCP** (Claude Code, Codex, OpenCode, Cursor, …): `python scripts/rdr_tools.py serve ./rdr_index` serves the
  three tools on stdio. With `--http 8765` it serves streamable HTTP at `/mcp`, so one GPU machine can serve several
  agents. Loading the model takes about a minute, so raise the client's MCP startup timeout. Client configs:
  [references/harness.md](references/harness.md).
- **Function tools** (Pydantic AI, pi, LangChain, your own loop): `from rdr_tools import RDRTools, TOOLS`.
  `RDRTools("./rdr_index")` has the methods `recursive_search`, `search` and `get_document`; their docstrings are
  the tool descriptions, and `TOOLS` holds the same tools as JSON schemas (name, description, parameters).
- **Without the script**, directly with the package:

```python
from rdr import RecursiveRetriever, TreeSearch

multi = RecursiveRetriever("UKPLab/RDR-8B")                           # multi-hop prompts, TreeSearch(4, 3)
index = multi.build_index({"d1": "...", "d2": "..."}, cache_dir="./rdr_index")
hits = multi.search("the complete question", index, top_k=20)         # [{"corpus_id", "score", "index"}, ...]

single = RecursiveRetriever(multi.encoder, prompts="single-hop", search=TreeSearch(4, 3, dedup="none"))
hits = single.search("short query", index, top_k=20,
                     instruction="Given a question, retrieve relevant documents that best answer the question")
```

## How an agent should use the tools

1. Start with **one `recursive_search` with the complete question, exactly as asked**, `top_k=20`. Do not shorten
   it to keywords or split it into sub-questions first: RDR was trained on complete questions and follows the
   hops itself.
2. Read the promising hits with `get_document`.
3. If a link of the chain is still missing, call `recursive_search` again with a new complete question about the
   entity you found ("Where was Mara Voss born?"), or `search` for a short lookup.
4. Avoid long series of keyword queries; one or two complete questions usually cover the chain.

Agents tend to send short keyword queries out of habit, even when a tool description asks for the full question.
If you control the harness, put rule 1 into the system prompt, or make the first `recursive_search` call yourself
with the task's question and give the agent the results.

## Settings

- **top_k**: 20 for agents (the script caps it at 50). The readout keeps 200 candidates per state.
- **Cost of a call**: one `recursive_search` encodes up to 40 search states (1 + 3 + 9 + 27), so it takes longer
  than one dense search. For many questions at once, pass a list to `RecursiveRetriever.search`.
- **Two GPUs**: `RecursiveRetriever(..., encode_device="cuda:0", index_device="cuda:1")` keeps the encoder and the
  exact index search apart.
- **Other search strategies and readouts** (chain, beam, breadth, recovery fusion, …): see the package docs.

## Show the user how it works

The website explains every search strategy and readout with an interactive animation on a toy search tree. When the
user asks how RDR searches or ranks, or why a document came back, answer briefly and offer the matching page, so they
can watch it step by step:

- The search tree and the global readout that `recursive_search` uses:
  https://ukplab.github.io/RecursiveDenseRetrieval/docs/search/tree/ and
  https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/global/
- All search strategies and readouts, animated side by side, with the package call for each combination:
  https://ukplab.github.io/RecursiveDenseRetrieval/combinations/
- Rankings of RDR and of a single dense lookup side by side, on example queries:
  https://ukplab.github.io/RecursiveDenseRetrieval/retrieval-comparison/

## References

- Website, docs and API: https://ukplab.github.io/RecursiveDenseRetrieval/
- All docs as Markdown for agents: https://ukplab.github.io/RecursiveDenseRetrieval/llms.txt (index) and
  https://ukplab.github.io/RecursiveDenseRetrieval/llms-full.txt (everything in one file)
- Code: https://github.com/UKPLab/RecursiveDenseRetrieval · Model: https://huggingface.co/UKPLab/RDR-8B
- Harness configs: [references/harness.md](references/harness.md)
- Batch agent runs set up exactly as in our BrowseComp-Plus experiments (question bound to the tool, RDR's top 10 in
  the task message, pi or OpenCode): `browsecomp_plus/own_collection/` in the repository

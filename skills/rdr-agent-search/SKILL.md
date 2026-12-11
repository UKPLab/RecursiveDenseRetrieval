---
name: rdr-agent-search
description: Run an LLM agent on questions over a fixed document collection with RDR-8B as its search tool, set up exactly as in our BrowseComp-Plus experiments - pi (our main setup), OpenCode or Claude Code; one task directory per question with a question-bound recursive_retrieve, retrieve for the agent's own complete questions, get_document, optional BM25 keyword_search, and RDR's top 10 placed in the task message. Use for batch or benchmark agent runs, or to reproduce or extend our BrowseComp-Plus results. For an always-on search tool in an interactive assistant, use the recursive-dense-retrieval skill instead.
---

# RDR as an agent's search tool

This skill sets up an agent the way our BrowseComp-Plus runs did. The full record is in `browsecomp_plus/` of the
repository (code, results, paired tests).

**Results on BrowseComp-Plus** (830 questions, official judge, DeepSeek V4.1 Flash in pi):
- **Without keyword search:** 85.2% with this setup vs. 81.9% with Qwen3-Embedding-8B as the dense tool.
- **With BM25 keyword search added:** 88.8% vs. 88.2%.
- **Cost:** RDR needed the fewest search calls and the least money per question in both comparisons.

For an always-on search tool in an interactive assistant (any question, no per-question setup), use the
`recursive-dense-retrieval` skill instead.

## The tools the agent gets

| Tool | What it runs |
|---|---|
| `recursive_retrieve(hypothesis_doc_id?, top_k=5)` | RDR's multi-hop tree (4 levels × 3 branches, global readout) for **the task's question, loaded at start**: the agent cannot shorten it to keywords. With `hypothesis_doc_id`, the tree starts from the question plus that document, encoded with RDR's trained continuation instruction, and the document is not returned again. |
| `retrieve(query, top_k=5)` | RDR's single-hop tree for a complete question of the agent's own. |
| `keyword_search(query, top_k=5)` | Optional (`--bm25`): BM25 with Lucene syntax (phrases, AND / OR / NOT, wildcards, `title:`). It complements dense search on names, numbers and exact phrases. |
| `get_document(doc_id)` | The whole document (up to 60,000 characters). |

**The task message** (`prepare`) names the tools, places RDR's top 10 for the full question before the question
(the seed), and asks for `FINAL ANSWER:` and `EVIDENCE:` lines.

**Exact wording:** every description and schema is in `scripts/agent_tools.py`, word for word as in the runs.

**Why bind the question to the tool:** agents tend to send short keyword queries even when a tool description asks
for the full question. RDR was trained on complete questions and follows the hops itself.

## Setup (once per collection)

1. **Install:**
   - `pip install git+https://github.com/UKPLab/RecursiveDenseRetrieval`.
   - **GPU:** RDR-8B needs one GPU with about 40 GB for serving: 16 GB of weights in bf16, plus states of up to
     4,096 tokens.
2. **Write the collection as JSONL:** `{"id": "...", "text": "...", "title": "..."}`, title optional.
3. **Index:** `python scripts/rdr_service.py index corpus.jsonl ./rdr_index`.
   - **Default:** one passage per document (`"<title>\n<text>"`, first 512 tokens), as in the runs.
   - **Long documents:** add `--chunk-words 300`. Each document is then split into passages, scored by its best
     passage, and shown with it.
4. **Serve:** `python scripts/rdr_service.py serve ./rdr_index --port 8310` (about a minute to load), then
   `export RDR_URL=http://127.0.0.1:8310`.
5. **Optional keyword search:** build and serve BM25 with `browsecomp_plus/services/bm25_index.sh` and
   `bm25_service.py`. They read the same `corpus.jsonl` and need Java 21 and Pyserini 1.2.0. Then
   `export BM25_URL=http://127.0.0.1:8320` and pass `--bm25` below.

## Per question

```bash
python scripts/agent_tools.py prepare --question-file q.txt --out task/ [--bm25] [--intro "about 100,000 web pages"]
```

`prepare` writes:
- **`task/prompt.txt`:** the task message with the seed.
- **`task/opencode.json`:** the MCP server, with OpenCode's own tools off.
- **`task/claude_mcp.json`:** the MCP server for Claude Code.
- **`task/pi_spec.json`:** written when you pass `--pi-base-url` and `--pi-model`.
- **`task/tool_calls.jsonl`:** filled with every tool call as the agent works.

The MCP server knows the question, so prepare a new task directory for each question. Then run the agent:

- **pi** (our main setup; 1.4.0, through its SDK; pi has no MCP client, so `scripts/pi_agent.mjs` is one):
  - **Install next to the script:**
    `npm install --save-exact @earendil-works/pi-coding-agent@1.4.0 "typebox@$(npm view @earendil-works/pi-coding-agent@1.4.0 dependencies.typebox)"`.
  - **Run:** `LLM_API_KEY=... node scripts/pi_agent.mjs task/pi_spec.json`.
  - **Output:** the answer and the whole conversation go to `task/pi_result.json`.
- **OpenCode** (the runs used 1.19.3):
  `OPENCODE_CONFIG=task/opencode.json opencode run --format json --auto "$(cat task/prompt.txt)"`.
  - **Model:** add your provider and model to the config, or use your default.
  - **Tool names:** OpenCode prefixes the tool names with `retrieval_`.
- **Claude Code:**
  `claude -p "$(cat task/prompt.txt)" --mcp-config task/claude_mcp.json --strict-mcp-config --allowedTools "mcp__retrieval__recursive_retrieve,mcp__retrieval__retrieve,mcp__retrieval__keyword_search,mcp__retrieval__get_document"`.
  - **Other tools:** also disallow file, shell and web tools (`--disallowedTools`) if the agent must stay inside the
    collection.
- **Any other MCP client:** start `python scripts/agent_tools.py mcp --question-file task/question.txt` (stdio) and
  send `task/prompt.txt` as the user message.
- **Try a tool by hand:** `python scripts/agent_tools.py call --question-file q.txt recursive_retrieve '{"top_k": 10}'`.

## Settings that mattered in the runs

- **Harness:**
  - pi beat OpenCode by 3–4 points with the same tools and LLM.
  - No sampling parameters were sent (the endpoint's defaults; DeepSeek reasons by default).
  - Context window 131,072 tokens; compaction on.
  - 45 minutes and 3M tokens per question.
- **One hypothesis document, not several:** in a 60-question check, two hypothesis documents retrieved worse than
  one, even when both were correct.
- **Search calls are slower than a single dense search:** a `recursive_retrieve` or `retrieve` call encodes up to 40
  search states. With many agents on one GPU, calls queue (the service handles one request at a time), so allow for
  that in time limits.

## References

- Our runs: `browsecomp_plus/README.md` (results, paired tests, how to rerun, what was checked).
- RDR package and paper: https://ukplab.github.io/RecursiveDenseRetrieval/ ·
  https://github.com/UKPLab/RecursiveDenseRetrieval.

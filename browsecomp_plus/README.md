# BrowseComp-Plus experiments: RDR as an agent's search tool

This folder holds everything behind our BrowseComp-Plus agent numbers: the agent harnesses (OpenCode and pi), the
tools and their exact wording, the retrieval services (RDR-8B, the Qwen3-Embedding-8B control, BM25), the conversion
to the benchmark's run format, the call of the official evaluator, and the results with paired tests. You can rerun
every setup with it. To run the same agent setup on your own document collection, see
[`own_collection/`](own_collection/).

BrowseComp-Plus ([paper](https://arxiv.org/abs/2508.06600), [code](https://github.com/texttron/BrowseComp-Plus))
has 830 questions over a fixed corpus of 100,195 web pages. An agent searches the corpus with tools and must end with
an answer. The official evaluator judges the answers with Qwen3-32B.

**Benchmark data is not in this folder.** The dataset card asks that benchmark data never appear online as plain
text. The scripts download the corpus and read the decrypted queries from your machine. Everything they write
(traces, trajectories, converted runs) contains benchmark text, so keep it local. Results here are per query id only.

## Results

Official judge, all 830 questions, one run per question and setup. The question order was random but the same in
every setup. The runs ended between late November and 10 December 2026. Incomplete runs count as wrong.

| Setup (label) | LLM | Harness | Search tools | Accuracy | Correct | Evidence recall | Search calls / q | get_document / q | Input tokens / q (cached) | Output tokens / q (reasoning) | $ / q | $ total |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `deepseek_pi_rdr_rseed_bm25` | DeepSeek V4.1 Flash | pi | RDR + seed + BM25 | **88.80** | 737 | 88.92 | 20.61 | 2.57 | 493,644 (35%) | 27,326 (75%) | 0.0532 | 44.15 |
| `deepseek_pi_qwen_bm25` | DeepSeek V4.1 Flash | pi | Qwen + BM25 | 88.19 | 732 | 90.18 | 26.47 | 2.53 | 575,499 (31%) | 32,190 (70%) | 0.0651 | 54.02 |
| `deepseek_pi_rdr_rseed` | DeepSeek V4.1 Flash | pi | RDR + seed | 85.18 | 707 | 87.39 | 20.59 | 3.20 | 570,629 (33%) | 35,662 (75%) | 0.0640 | 53.15 |
| `deepseek_pi_bm25_only` | DeepSeek V4.1 Flash | pi | BM25 only | 84.70 | 703 | 87.58 | 34.38 | 2.57 | 687,533 (25%) | 47,674 (62%) | 0.0858 | 71.21 |
| `deepseek_pi_qwen` | DeepSeek V4.1 Flash | pi | Qwen | 81.93 | 680 | 88.45 | 38.55 | 3.25 | 808,187 (25%) | 62,302 (60%) | 0.1024 | 85.03 |
| `deepseek_opencode_rdr_rseed` | DeepSeek V4.1 Flash | OpenCode | RDR + seed | 81.08 | 673 | 86.37 | 24.88 | 4.29 | 666,191 (67%) | 27,693 (89%) | 0.0396 | 32.89 |
| `deepseek_opencode_qwen` | DeepSeek V4.1 Flash | OpenCode | Qwen | 78.55 | 652 | 88.57 | 44.94 | 3.86 | 936,328 (67%) | 30,927 (85%) | 0.0537 | 44.59 |
| `deepseek_opencode_qwen_qseed` | DeepSeek V4.1 Flash | OpenCode | Qwen + seed | 77.95 | 647 | 84.55 | 39.02 | 4.05 | 872,627 (57%) | 31,195 (86%) | 0.0621 | 51.58 |
| `glm_opencode_rdr_rseed` | GLM-5.3 Flash | OpenCode | RDR + seed | 78.19 | 649 | 76.99 | 12.49 | 2.74 | 479,658 (44%) | 26,393 (91%) | 0.0597 | 49.54 |
| `glm_opencode_qwen` | GLM-5.3 Flash | OpenCode | Qwen | 74.46 | 618 | 76.50 | 20.89 | 2.40 | 697,515 (53%) | 29,232 (92%) | 0.0750 | 62.29 |
| `glm_opencode_qwen_qseed` | GLM-5.3 Flash | OpenCode | Qwen + seed | 72.53 | 602 | 71.68 | 17.04 | 2.57 | 626,428 (51%) | 30,193 (92%) | 0.0706 | 58.63 |

- **Accuracy and recall:** from the official evaluator (percent). Evidence recall is the share of the question's
  evidence documents among all documents the agent's searches returned.
- **Search calls:** `recursive_retrieve` + `retrieve` + `keyword_search` (the leaderboard's "Search Calls").
  `get_document` calls are counted separately.
- **Tokens:** summed over all model requests of a question. Cached = the share of input tokens served from the
  provider's prompt cache; reasoning = the share of output tokens that were reasoning.
- **$:** list-price equivalents from the logged token counts. DeepSeek V4.1 Flash: $0.14 per million uncached input
  tokens, $0.0028 cached, $0.28 output. GLM-5.3 Flash: $0.15 / $0.03 / $0.50. The models ran on a hosted
  OpenAI-compatible endpoint provided to us, so these are not bills.
- **Not in the table:** wall-clock time. It depended on the endpoint's load, which varied by a factor of two over the
  runs.

Data: [`results/summary.json`](results/summary.json) (also has the exit statuses per setup),
[`results/paired_official.json`](results/paired_official.json), and per query id
[`results/submissions/`](results/submissions/) (leaderboard format: `query_id`, `correct`, `recall`; drafts, not
submitted).

### Paired comparisons

Same 830 questions, official judge.
- **Difference:** accuracy of A minus accuracy of B, in points. ± is the standard error of the per-question
  difference.
- **Won / lost:** questions only A / only B answered correctly.
- **p:** two-sided exact sign test on won vs. lost.

| A | B | Difference | Won / lost | p |
|---|---|---|---|---|
| **RDR vs. Qwen3-Embedding-8B, no BM25** | | | | |
| pi, DeepSeek: RDR + seed | Qwen | **+3.25 ± 1.23** | 66 / 39 | 0.011 |
| OpenCode, DeepSeek: RDR + seed | Qwen | +2.53 ± 1.27 | 66 / 45 | 0.057 |
| OpenCode, DeepSeek: RDR + seed | Qwen + seed | +3.13 ± 1.31 | 72 / 46 | 0.021 |
| OpenCode, GLM: RDR + seed | Qwen | **+3.73 ± 1.42** | 85 / 54 | 0.011 |
| OpenCode, GLM: RDR + seed | Qwen + seed | +5.66 ± 1.32 | 85 / 38 | < 0.001 |
| **With BM25 keyword search** | | | | |
| pi, DeepSeek: RDR + seed + BM25 | Qwen + BM25 | +0.60 ± 0.99 | 36 / 31 | 0.63 |
| pi, DeepSeek: RDR + seed + BM25 | RDR + seed | +3.61 ± 1.17 | 63 / 33 | 0.003 |
| pi, DeepSeek: Qwen + BM25 | Qwen | +6.27 ± 1.25 | 81 / 29 | < 0.001 |
| **BM25 alone (control)** | | | | |
| pi, DeepSeek: BM25 only | RDR + seed + BM25 | −4.10 ± 1.12 | 27 / 61 | < 0.001 |
| pi, DeepSeek: BM25 only | Qwen + BM25 | −3.49 ± 1.16 | 32 / 61 | 0.003 |
| pi, DeepSeek: BM25 only | RDR + seed | −0.48 ± 1.29 | 55 / 59 | 0.78 |
| pi, DeepSeek: BM25 only | Qwen | +2.77 ± 1.40 | 79 / 56 | 0.058 |
| **Harness and seed** | | | | |
| DeepSeek, RDR + seed: pi | OpenCode | +4.10 ± 1.37 | 82 / 48 | 0.004 |
| DeepSeek, Qwen: pi | OpenCode | +3.37 ± 1.30 | 73 / 45 | 0.013 |
| OpenCode, DeepSeek: Qwen + seed | Qwen | −0.60 ± 1.14 | 42 / 47 | 0.67 |
| OpenCode, GLM: Qwen + seed | Qwen | −1.93 ± 1.31 | 51 / 67 | 0.17 |

### What the numbers say

1. **Without keyword search, RDR beats the Qwen3-Embedding-8B control.**
   - **All three harness and LLM combinations:** +2.5 to +3.7 points. Significant with pi and with GLM; with
     OpenCode and DeepSeek, p = 0.057.
   - **Fewer calls:** RDR needs 40–47% fewer search calls than Qwen.
   - **Not the seed:** giving Qwen the same kind of seed (its own top 10 in the prompt) does not help Qwen.
2. **With BM25 added, RDR and Qwen tie on accuracy** (88.80 vs. 88.19, p = 0.63). RDR + seed + BM25 is still the
   cheapest of the two: 22% fewer search calls and 18% lower cost per question.
3. **BM25 alone matches RDR alone** (84.70 vs. 85.18, p = 0.78) and beats Qwen alone by 2.8 points (p = 0.058).
   - **Dense retrieval on top of BM25** adds 3.5–4.1 points, with either dense retriever.
   - **The benchmark suits keyword search:** BrowseComp-Plus questions are full of rare names, dates and exact
     details.
4. **The harness matters as much as the retriever:** pi beats OpenCode by 3.4–4.1 points with the same LLM and tools.

## The setups

Every setup gives the agent its search tools and `get_document`, and nothing else: no file, shell or web tools.
The wording of every tool is in [`agent/tools.py`](agent/tools.py).

| Setup (`--setups`) | Tools | Seed in the task message |
|---|---|---|
| `qwen` | `retrieve` (Qwen3-Embedding-8B), `get_document` | none |
| `qwen_qseed` | as `qwen` | Qwen's top 10 for the question |
| `rdr_rseed` | `recursive_retrieve`, `retrieve` (RDR single-hop), `get_document` | RDR's top 10 for the question (multi-hop tree) |
| `qwen_bm25` | `retrieve` (Qwen), `keyword_search` (BM25), `get_document` | none |
| `rdr_rseed_bm25` | `recursive_retrieve`, `retrieve` (RDR), `keyword_search`, `get_document` | RDR's top 10 |
| `bm25_only` | `keyword_search`, `get_document` | none |

The tools:
- **`recursive_retrieve(hypothesis_doc_id?, top_k=5)`:** RDR-8B's multi-hop tree search, as in the paper: 4 levels,
  3 branches per state, global readout over all states.
  - **Bound to the question:** it always searches for the question being answered, verbatim, so the agent cannot
    shorten it to keywords.
  - **With `hypothesis_doc_id`:** the tree starts from the question plus that document, encoded with RDR's trained
    continuation instruction. The document itself is not returned.
- **`retrieve(query, top_k=5)`:** a search for the agent's own query.
  - **In the RDR setups:** RDR-8B's single-hop tree (the paper's single-hop protocol). The description asks for a
    complete natural-language question.
  - **In the Qwen setups:** Qwen3-Embedding-8B dense search, described as semantic search.
- **`keyword_search(query, top_k=5)`:** BM25 (Lucene) with Lucene's query syntax: phrases, proximity, AND / OR /
  NOT, `+` / `-`, wildcards, fuzzy matching, `title:`. The description says plainly that it matches words, not
  meaning.
- **`get_document(doc_id)`:** the whole document, up to 60,000 characters.

Every search tool returns `top_k ≤ 20` distinct documents. Each hit shows its id, source type, title and best passage
(2,400 characters). The seed is the same output for the full question, with 10 documents, placed before the question.

The task message ([`tools.PROMPT`](agent/tools.py)):
- **Contents:** names the tools, gives the question and the context window (131,072 tokens), and asks for
  `FINAL ANSWER: …` and `EVIDENCE: <document ids>`.
- **Not asked for:** a confidence. That is why the submissions leave the calibration error empty: the evaluator
  would assign every answer the default confidence of 100.

### Harnesses

- **pi** ([`agent/pi_agent.mjs`](agent/pi_agent.mjs)): `@earendil-works/pi-coding-agent` 1.4.0 through its SDK.
  - **Defaults:** pi's default system prompt and agent loop, with only the MCP tools active.
  - **Model settings:** `max_tokens` 32,000; compaction on, reserving 32,768 tokens.
  - **Sampling:** no sampling or thinking parameters are sent, so the endpoint's defaults apply. DeepSeek V4.1 Flash
    reasons by default.
  - **Tools:** pi has no MCP client, so the driver is one. It takes the tools from `mcp_server.py` unchanged.
- **OpenCode** (`run.py`): OpenCode 1.19.3, `opencode run --pure --format json --auto`.
  - **Environment:** an empty working directory, with all of OpenCode's own tools off except `todowrite`.
  - **Tool names:** OpenCode prefixes the MCP tool names with `retrieval_`.
  - **Model settings:** output limit 32,768 tokens; auto-compaction with a 32,768-token buffer.
  - **Sampling:** OpenCode chooses it itself. It sent none to DeepSeek; to GLM it sent temperature 0.5 and
    `max_tokens` 32,000.
- **Both harnesses:**
  - 45-minute wall-clock limit per question.
  - A 3,000,000-token limit per question (input + output, summed over requests), enforced by
    [`agent/usage_proxy.py`](agent/usage_proxy.py).
  - A run counts as completed if the agent stopped on its own with a final text.

### Retrieval services

| Service | Model and index | Endpoints |
|---|---|---|
| [`services/rdr_service.py`](services/rdr_service.py) | `UKPLab/RDR-8B` with the `rdr` package of this repo: `TreeSearch(4, 3, dedup="level")`, `GlobalReadout(temperature=0.05, top_k=200)`, 200 candidates per state, states up to 4,096 tokens, exact search over float16 vectors. Index: [`rdr_index.py`](services/rdr_index.py), one vector per document, passage `"<docid>\n<text>"` (8,000 characters, 512 tokens) | `/multihop`, `/multihop_from_doc`, `/singlehop`, `/doc` |
| [`services/qwen_service.py`](services/qwen_service.py) | Qwen3-Embedding-8B, the benchmark's official prebuilt document index (`Tevatron/browsecomp-plus-indexes`); queries with the instruction "Given a question, retrieve the relevant documents needed to answer it.", 512 tokens | `/search`, `/doc` |
| [`services/bm25_service.py`](services/bm25_service.py) | BM25 (Lucene via Pyserini 1.2.0, k1 0.9, b 0.4), index from [`bm25_index.sh`](services/bm25_index.sh): contents + title, positions stored, English analyzer | `/search`, `/doc` |

All three serve the same document texts. `get_document` reads from the setup's own service, or from `DOC_URL`.

## Rerunning

**Requirements:**
- **GPUs:** one GPU with 40 GB or more for RDR-8B, one for Qwen3-Embedding-8B, and four for the Qwen3-32B judge.
- **Software:** Java 21 for BM25, and Node 22 for the agents.
- **Model access:** an OpenAI-compatible endpoint serving the agent's LLM.

**1. Data** (kept local):
```bash
python services/prepare_corpus.py data/corpus.jsonl            # 100,195 documents from Tevatron/browsecomp-plus-corpus
git clone https://github.com/texttron/BrowseComp-Plus && cd BrowseComp-Plus && git checkout 0469490
# decrypt the queries with the benchmark's own script (see its README) -> data/browsecomp_plus_decrypted.jsonl
```

**2. Services:**
```bash
pip install -e ..                                     # the rdr package of this repo
python services/rdr_index.py data/corpus.jsonl data/rdr_index            # about 1 GPU-hour
python services/rdr_service.py --corpus data/corpus.jsonl --index data/rdr_index --port 8310 &
huggingface-cli download Tevatron/browsecomp-plus-indexes --repo-type dataset --include "qwen3-embedding-8b/*" --local-dir data/indexes
pip install faiss-cpu transformers && python services/qwen_service.py --corpus data/corpus.jsonl --index data/indexes/qwen3-embedding-8b --port 8300 &
pip install pyserini==1.2.0 && bash services/bm25_index.sh data/corpus.jsonl data/bm25
python services/bm25_service.py --index data/bm25/index --corpus data/corpus.jsonl --port 8320 &
export RDR_URL=http://127.0.0.1:8310 QWEN_URL=http://127.0.0.1:8300 BM25_URL=http://127.0.0.1:8320
```

**3. Agents and the model endpoint:**
```bash
npm install -g opencode-ai@1.19.3                     # OpenCode
cd agent && npm install --save-exact @earendil-works/pi-coding-agent@1.4.0 \
    "typebox@$(npm view @earendil-works/pi-coding-agent@1.4.0 dependencies.typebox)" && cd ..
UPSTREAM_BASE_URL=https://<your endpoint>/v1 LLM_API_KEY=<key> python agent/usage_proxy.py --dir usage &
```
The proxy keeps the key and logs tokens and $ per question. The agents talk to it with a dummy key.

**4. Run, for example the two pi setups with RDR:**
```bash
python agent/run.py --run-dir runs/pi_rdr --harness pi --setups rdr_rseed,rdr_rseed_bm25 \
  --queries data/browsecomp_plus_decrypted.jsonl --model deepseek-v4-1-flash-1017 \
  --llm-base-url 'http://127.0.0.1:8600/j/{run}/{job}/v1' --usage-dir usage --conc 12
```
- **The other setups:** `--harness opencode` and the setups of the table.
- **Model ids:** use the model id your endpoint serves. Ours were `deepseek-v4-1-flash-1017` and `glm-5-3-flash`.
- **Resuming:** a rerun with the same `--run-dir` continues where it stopped.

**5. Judge and summarize:**
```bash
python evaluation/to_run_format.py --out bcp_runs --label deepseek_pi_rdr_rseed --setup rdr_rseed \
  --model deepseek-v4-1-flash-1017 --harness "pi 1.4.0" runs/pi_rdr
BCP_REPO=BrowseComp-Plus BCP_QUERIES=data/browsecomp_plus_decrypted.jsonl bash evaluation/judge.sh bcp_runs evals
python evaluation/summarize.py --runs bcp_runs --evals evals --out my_results
```

**How the official evaluator was run:**
- **Code:** [`evaluation/judge.sh`](evaluation/judge.sh) runs `scripts_evaluation/evaluate_run.py` of BrowseComp-Plus
  at commit `0469490` (md5 `01b18e4e9b68e7b099de90bccf5d7440`), unchanged.
- **Judge settings:** Qwen/Qwen3-32B in vLLM, the BrowseComp grader prompt, thinking off, temperature 0.7, top-p
  0.8, top-k 20, at most 4,096 output tokens. These are all the evaluator's defaults.
- **Scoring:** incomplete runs count as wrong. Evidence recall uses the official `topics-qrels/qrel_evidence.txt`.
- **Run format:** [`evaluation/to_run_format.py`](evaluation/to_run_format.py) writes one file per query. The status
  is completed only if the agent ended with a final text. `retrieved_docids` holds the seed and every search result;
  documents only opened with `get_document` are not added.

## How this folder was checked, and what differs from our runs

- **Checked against the code of our runs:**
  - **Tool lists and task messages:** identical for all six setups, with and without a seed. The seed block is
    identical too.
  - **MCP server output:** byte-identical to the server of our runs on 22 test calls per setup against mock services,
    error cases included. The one difference: a service failure (HTTP 5xx) names the renamed endpoint (`/singlehop`).
  - **RDR service:** same hits, scores and errors as the service of our runs on all endpoints. Checked on a toy corpus
    with the test suite's stand-in encoder; RDR-8B itself was not run for this check.
- **Changed for the release:**
  - Endpoint names, the MCP server's name, the provider's display name, and how the API key reaches the agent.
    None of these is visible to the model.
  - The proxy logs only usage. Our runs logged every request in full.
- **The `rdr` package:** our runs used the copy installed on our cluster at the time, which has the same API. Its
  numerical identity with this repo's version was not rechecked on a GPU.
- **Order and passes:** the question order was random (seed 1). For three setups a few questions were run in a
  second pass; `to_run_format.py` takes several run directories for that.
- **One run per question:** run-to-run variance is not measured. The paired tests account for question difficulty,
  not for sampling noise.
- **Time-outs and crashes:** they count as wrong and depend on our serving setup, not only on the method.
  - **pi:** pi + RDR + seed hit the 45-minute limit 65 times, pi + Qwen 11 times, in the same run with the
    questions interleaved. RDR's tree search encodes up to 40 states per call, and all agents shared one GPU whose
    requests were served one at a time, so RDR calls queued. Read this as a property of our serving, not of RDR's
    speed.
  - **OpenCode:** it exited with an error on 51–112 questions per DeepSeek setup.
  - **Details:** exit statuses per setup are in `summary.json`.
- **Second judge:** as a cross-check we also judged every answer with our own DeepSeek V4.1 Flash judge.
  - **Agreement:** 96.6–98.3% with the official judge, which was the stricter of the two. That judge is not part of
    this folder.
  - **Where to find it:** `summary.json` reports it as `accuracy_ours_deepseek_judge` and `judge_agreement`.
- **Contamination:** not checked. DeepSeek V4.1 Flash and GLM-5.3 Flash are newer than the benchmark, and we did not
  run a closed-book control (the LLM without tools).

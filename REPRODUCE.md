# Reproducing the paper with `rdr`

This guide reproduces the paper's RDR-8B numbers with the `rdr` package. It covers the multi-hop results
(Table 1), the single-hop results (Table 2), search × readout (Table 3) and the appendix tables that are
read from the same runs. Every section has Python code that uses the package API directly. The same runs
are also available as YAML configurations for the command-line runner ([`reproduce/`](reproduce/README.md)).

It also shows what the encoder actually reads: for one real query per benchmark, the exact text of the
first-hop and second-hop states.

**Contents**

1. [Setup](#1-setup)
2. [How a state is passed to the encoder](#2-how-a-state-is-passed-to-the-encoder) (prompts per dataset, with real samples)
3. [Table 1: multi-hop retrieval](#3-table-1-multi-hop-retrieval)
4. [Table 2: single-hop retrieval](#4-table-2-single-hop-retrieval)
5. [Table 3: search × readout](#5-table-3-search--readout)
6. [Appendix tables](#6-appendix-tables)
7. [Configure your own run](#7-configure-your-own-run)
8. [Exact mode, numerics and parity](#8-exact-mode-numerics-and-parity)
9. [Package entry points](#9-package-entry-points)

**What the package does not reproduce.**

- Training (the RRW data and recipes are released separately).
- The baselines with other encoders: Qwen3-Embedding-8B, ReasonIR, Octen, BGE-Reasoner, ChatRetriever,
  CoveR, and GRITHopper's own method.
- LLM reranking (Appendix I).
- BRIGHT-Pro, which the paper evaluates with the benchmark's official code.

The package can run other sentence-transformers encoders through the same search and readouts. Those runs
are not part of the configurations and were not checked against the paper.

---

## 1. Setup

```bash
pip install "recursive-dense-retrieval[eval] @ git+https://github.com/UKPLab/RecursiveDenseRetrieval"
```

- **Model.** [UKPLab/RDR-8B](https://huggingface.co/UKPLab/RDR-8B) (Qwen3-Embedding-8B fine-tuned on RRW).
  It loads as a sentence-transformers model. The bf16 weights take about 16 GB; with activations at 4096-token
  states (8192-token single-hop documents) the runs below need an 80 GB GPU. A second GPU for the fp16
  document index (`index_device=`) speeds up the search.
- **Data.**
  - The single-hop suites (BRIGHT, NanoBEIR, CoIR, ToolRet) load from the Hugging Face Hub with the paper's
    repositories, splits and instructions. BRIGHT is pinned to the paper's revision; NanoBEIR, CoIR and ToolRet
    load the current Hub revision.
  - TopiOCQA (1M-passage corpus) and the four multi-hop suites read prepared files from a data directory.
    The file formats are listed in [`reproduce/README.md`, section 2](reproduce/README.md#2-data), and their
    construction (query samples, chunking, corpus selection) in Appendix A.1 of the paper. The data is not
    redistributed; a script per suite in [`reproduce/data/`](reproduce/data/) downloads it from the public source
    and checks it against the paper's files: `prepare_musique.py`, `prepare_browsecomp.py` (decrypts the queries
    locally; keep the output private), `prepare_frames.py` and `prepare_topiocqa.py`, each run as
    `python reproduce/data/prepare_<suite>.py --out data/<directory>`. The FanOutQA script follows.
- **Cost.**
  - **Document encoding** is a one-off cost, cached with `cache_dir=`. For example, the 11,656 MuSiQue
    passages take about 5 minutes on one A100. TopiOCQA's 1M passages dominate the single-hop cost.
  - **Search.** An RDR(4, 3) tree on MuSiQue takes about 1 s per query on one A100-80GB. That figure
    excludes document encoding and the optional recovery view.
- **Memory.** `RecursiveRetriever(MODEL, ...)` loads the model each time it is called. The code below loads
  it once and shares it through `rdr.Encoder` objects. Single-hop documents are encoded with up to 8192
  tokens, so use a small document batch: `document_batch_size=8` fits on an 80 GB GPU. The default is 32,
  which is meant for 512-token passages.

All code below shares these helpers:

```python
import os
from collections import defaultdict

import numpy as np

import rdr
from rdr import (RecursiveRetriever, TreeSearch, ChainSearch, BreadthSearch, BeamSearch, DocAsQuerySearch,
                 JointFeedback, GlobalReadout, RootReadout, PathProduct, ProbabilityChain, SequenceSum,
                 TerminalState, StateReadout, RootInterpolation, Assembly, PostOrderRRF, Backfill, Restrict,
                 recovery_fusion, recovery_view_readout)
from rdr.evaluation import benchmarks as B
from rdr.evaluation.metrics import ndcg_at_k, recall_at_k

MODEL = "UKPLab/RDR-8B"
DATA = "data"                 # prepared multi-hop suites and TopiOCQA (reproduce/README.md, section 2)
CACHE = "index_cache"         # document embeddings, one directory per model and corpus

# Load the model once; every retriever below shares it. Each encoder sets one protocol's token budgets.
ST = rdr.load_sentence_transformer(MODEL)                                         # bf16, about 16 GB
ENC_MH = rdr.Encoder(ST, query_max_length=4096, document_max_length=512)          # multi-hop passages
ENC_SH = rdr.Encoder(ST, query_max_length=4096, document_max_length=8192,         # single-hop corpora
                     document_batch_size=8)


def ranked_ids(task, ranking):
    return [task.corpus_ids[i] for i in ranking.ids.tolist()]


def recall(task, rankings, k=5):
    """Multi-hop: mean Recall@k over gold groups; queries without gold are skipped."""
    vals = [recall_at_k(ranked_ids(task, r), task.gold_groups[q], k)
            for q, r in zip(task.query_ids, rankings) if task.gold_groups.get(q)]
    return 100 * float(np.mean(vals))


def ndcg10(task, rankings):
    """Single-hop: per-query nDCG@10 with binary gains."""
    return [ndcg_at_k(ranked_ids(task, r), task.qrels.get(q, {}), 10) for q, r in zip(task.query_ids, rankings)]


def suite_score(suite, per_task):
    """The paper's suite aggregation (Appendix A.1). per_task: [(task, per-query values), ...]."""
    if suite == "topiocqa":                       # query mean
        return 100 * float(np.mean([v for _, vals in per_task for v in vals]))
    if suite == "toolret":                        # macro over the 35 query groups
        by = defaultdict(list)
        for t, vals in per_task:
            for q, v in zip(t.query_ids, vals):
                by[t.query_groups[q]].append(v)
        return 100 * float(np.mean([np.mean(v) for v in by.values()]))
    if suite == "coir":                           # ten-dataset macro over subsplit means
        by = defaultdict(list)
        for t, vals in per_task:
            by[t.parent].append(np.mean(vals))
        return 100 * float(np.mean([np.mean(v) for v in by.values()]))
    return 100 * float(np.mean([np.mean(vals) for _, vals in per_task]))   # BRIGHT, NanoBEIR: task macro


def index_for(retr, task):
    cache = os.path.join(CACHE, os.path.basename(MODEL), task.cache_key or task.name)
    return retr.build_index(task.corpus_texts, ids=task.corpus_ids, cache_dir=cache)
```

---

## 2. How a state is passed to the encoder

A **state** is the instruction ι, the query q and the documents observed on its path:
`s = [ι; q; ctx(O_s)]` (Section 3 of the paper). `rdr.StateRenderer` turns a state into one string, and the encoder
embeds that string as it is. The package adds no sentence-transformers prompt.

- **Documents** are indexed raw: no instruction and no prefix. Multi-hop passages use up to 512 tokens and
  the single-hop corpora up to 8192 tokens.
- **A rendered state** is capped at 4096 tokens.

The paper uses two rendering contracts, available as prompt presets:

| | Multi-hop: `prompts="multi-hop"` | Single-hop: `prompts="single-hop"` |
|---|---|---|
| Suites | MuSiQue, BrowseComp+, FanOutQA, FRAMES | BRIGHT, NanoBEIR, ToolRet, CoIR, TopiOCQA |
| Root instruction (level 1) | shared: `Retrieve the first document needed to begin answering this multi-hop question.` | the benchmark's own (`rdr.instructions.root_for(...)`). For ToolRet, each query's own instruction from the dataset |
| Update instruction (levels ≥ 2) | **continuation**. It *replaces* the root instruction in the `Instruct:` line | **recovery**. It is *appended after the query*; the `Instruct:` line keeps the benchmark instruction |
| Head line | `Instruct: {instruction}` + newline + `Query:{query}` (no space after `Query:`) | `Instruct: {instruction}` + newline + `Query: {query}` |
| Observations | `Document 1: …`, `Document 2: …`, in path order | one observation: `Retrieved Context:` + `Document 1: …`. Two or more: `Incorrect document 1: …`, `Incorrect document 2: …` |
| Per-observation cap | 512 tokens | none (whitespace stripped) |
| Optional second view | **recovery view**: the last observation is written as `Retrieved (incorrect):` under the chain-recovery instruction | — |

The single-hop layout also has two variants that use the **continuation** instruction instead of recovery:
`prompts="single-hop-continuation"` (Table 14) and `prompts="bright-pro"`. BRIGHT-Pro itself is not part of the
package; the paper evaluates it with the benchmark's official code. Its root string `instructions.BRIGHT_PRO_ROOT`
already starts with `Instruct: `, so passing it as `instruction=` repeats that prefix.

The update instructions, verbatim (`rdr.instructions`, Table 7 / Appendix A.5):

| Key | Used for | Text |
|---|---|---|
| `continuation` | multi-hop tree, single-hop continuation, BRIGHT-Pro | Given the question and the documents already retrieved, retrieve the next document needed to continue answering it. |
| `recovery` | single-hop tree | The previously retrieved document is a distractor or partial observation. Given the query and this document, retrieve the document that fully satisfies the information need. |
| `recovery_multihop` | multi-hop recovery view (optional) | The previously retrieved document is a distractor. Given the question and this incorrect document, retrieve the correct document that continues the chain. |

The root instructions of every benchmark are in `rdr.instructions`:

- `BRIGHT_ROOTS`, `NANOBEIR_ROOTS` and `COIR_ROOTS`.
- `TOPIOCQA_ROOT` and `MULTIHOP_ROOT`.
- `instructions.root_for(benchmark, task)` returns the right one.

These are the strings that produced the paper's numbers, including the benchmarks' own spelling (e.g.
CoIR's "retrieval code").

### Real samples

The strings below are the package's output for the first query of each task. The multi-hop states are the
states that RDR-8B's RDR(4, 3) tree actually formed (saved from the parity runs, Section 8). The single-hop
second hop observes the root's top-ranked document. **Long documents are shortened here with `[…]`**; the
encoder sees the full document up to the token caps above.

To print the states of your own run, keep the rendered text (with `retr`, `task` and `index` from Section 3):

```python
travs = retr.traverse(task.query_texts[:1], index, search=TreeSearch(4, 3),
                      instruction=task.query_instructions[:1], views=["recovery"], keep_text=True)
t = travs[0]
for s in t.states[:4]:
    print(f"--- level {s.level}, role {s.role}, observed {[index.ids[i] for i in s.path]}\n{s.text}")
for s in t.views["recovery"][:2]:
    print(f"--- recovery view, level {s.level}\n{s.text}")
```

Without a model, the renderer alone produces the same strings. The 512-token observation cap needs the
tokenizer and is applied by the retriever:

```python
from rdr import PromptConfig, StateRenderer

r = StateRenderer(PromptConfig.preset("multi-hop"))
r.render(question, [], "root")                              # level 1
r.render(question, [doc_a], "continuation")                  # level 2
r.render(question, [doc_a, doc_b], "recovery_view")          # recovery view of the selection doc_b
StateRenderer(PromptConfig.preset("single-hop")).render(query, [doc], "recovery", instruction=benchmark_instruction)
```

#### MuSiQue (multi-hop, continuation)

This is query 0 of the MuSiQue suite. The root ranks the first supporting paragraph third. The chain shown
first observes a non-supporting list page (level 2). It then observes the supporting "FC Barcelona"
paragraph (level 3).

<details><summary>Level 1 (root), level 2 and level 3</summary>

Level 1:

```text
Instruct: Retrieve the first document needed to begin answering this multi-hop question.
Query:When was the person who Messi's goals in Copa del Rey compared to get signed by Barcelona?
```

Level 2: the continuation instruction replaces the root instruction, and the observation follows the query.

```text
Instruct: Given the question and the documents already retrieved, retrieve the next document needed to continue answering it.
Query:When was the person who Messi's goals in Copa del Rey compared to get signed by Barcelona?
Document 1: List of La Liga top scorers
La Liga's all - time top goalscorer is Barcelona's Lionel Messi, who also holds the record for most goals scored in a season with 50 goals in 2011 - 12. Athletic Bilbao's Telmo Zarra, who was the competition's all - time top scorer until 2014, was top scorer in six seasons between 1945 and 1953. Four other players -- Lionel Messi, Real Madrid's Alfredo Di Stéfano, Quini of Sporting de Gijón and Barcelona, and Hugo Sánchez of Atlético Madrid and Real Madrid -- each finished as top scorer in five seasons.
```

Level 3: the path grows by one document. Level 4 adds `Document 3: …` in the same way.

```text
Instruct: Given the question and the documents already retrieved, retrieve the next document needed to continue answering it.
Query:When was the person who Messi's goals in Copa del Rey compared to get signed by Barcelona?
Document 1: List of La Liga top scorers
La Liga's all - time top goalscorer is Barcelona's Lionel Messi, who also holds the record for most goals scored in a season with 50 goals in 2011 - 12. Athletic Bilbao's Telmo Zarra, who was the competition's all - time top scorer until 2014, was top scorer in six seasons between 1945 and 1953. Four other players -- Lionel Messi, Real Madrid's Alfredo Di Stéfano, Quini of Sporting de Gijón and Barcelona, and Hugo Sánchez of Atlético Madrid and Real Madrid -- each finished as top scorer in five seasons.
Document 2: FC Barcelona
In June 1982, Diego Maradona was signed for a world record fee of £5 million from Boca Juniors. In the following season, under coach Luis, Barcelona won the Copa del Rey, beating Real Madrid. However, Maradona's time with Barcelona was short-lived and he soon left for Napoli. At the start of the 1984–85 season, Terry Venables was hired as manager and he won La Liga with noteworthy displays by German midfielder Bernd Schuster. The next season, he took the team to their second European Cup final, only to lose on penalties to Steaua Bucureşti during a dramatic evening in Seville.
```
</details>

<details><summary>The optional recovery view of the same selections (Table 1 "+ recovery", Appendix D.1)</summary>

The recovery view re-encodes every realized selection a second time and marks its last observation as
incorrect. It does this whether or not that document is relevant. The view never changes which states the
search expands; its scores are fused with the primary readout by z-agreement.

Recovery view of the level-2 selection:

```text
Instruct: The previously retrieved document is a distractor. Given the question and this incorrect document, retrieve the correct document that continues the chain.
Query:When was the person who Messi's goals in Copa del Rey compared to get signed by Barcelona?
Retrieved (incorrect):
List of La Liga top scorers
La Liga's all - time top goalscorer is Barcelona's Lionel Messi, who also holds the record for most goals scored in a season with 50 goals in 2011 - 12. Athletic Bilbao's Telmo Zarra, who was the competition's all - time top scorer until 2014, was top scorer in six seasons between 1945 and 1953. Four other players -- Lionel Messi, Real Madrid's Alfredo Di Stéfano, Quini of Sporting de Gijón and Barcelona, and Hugo Sánchez of Atlético Madrid and Real Madrid -- each finished as top scorer in five seasons.
```

Recovery view of the level-3 selection. The earlier observations stay `Document N:`, and only the last one
is marked:

```text
Instruct: The previously retrieved document is a distractor. Given the question and this incorrect document, retrieve the correct document that continues the chain.
Query:When was the person who Messi's goals in Copa del Rey compared to get signed by Barcelona?
Document 1: List of La Liga top scorers
La Liga's all - time top goalscorer is Barcelona's Lionel Messi, who also holds the record for most goals scored in a season with 50 goals in 2011 - 12. Athletic Bilbao's Telmo Zarra, who was the competition's all - time top scorer until 2014, was top scorer in six seasons between 1945 and 1953. Four other players -- Lionel Messi, Real Madrid's Alfredo Di Stéfano, Quini of Sporting de Gijón and Barcelona, and Hugo Sánchez of Atlético Madrid and Real Madrid -- each finished as top scorer in five seasons.
Retrieved (incorrect):
FC Barcelona
In June 1982, Diego Maradona was signed for a world record fee of £5 million from Boca Juniors. In the following season, under coach Luis, Barcelona won the Copa del Rey, beating Real Madrid. However, Maradona's time with Barcelona was short-lived and he soon left for Napoli. At the start of the 1984–85 season, Terry Venables was hired as manager and he won La Liga with noteworthy displays by German midfielder Bernd Schuster. The next season, he took the team to their second European Cup final, only to lose on penalties to Steaua Bucureşti during a dramatic evening in Seville.
```
</details>

#### FanOutQA and FRAMES (multi-hop, coverage)

Both use the same multi-hop contract. FanOutQA passages are Wikipedia chunks, so tables appear as text.

<details><summary>FanOutQA query 0: level 1 and level 2</summary>

```text
Instruct: Retrieve the first document needed to begin answering this multi-hop question.
Query:What is the batting hand of each of the first five picks in the 1998 MLB draft?
```

```text
Instruct: Given the question and the documents already retrieved, retrieve the next document needed to continue answering it.
Query:What is the batting hand of each of the first five picks in the 1998 MLB draft?
Document 1: 1998 Major League Baseball draft :: First round selections :: part 02 :: chunk_0001
| Pick | Player | Team | Position | School | | --- | --- | --- | --- | --- | | 1 | [Pat Burrell](/wiki/Pat_Burrell "Pat Burrell") | [Philadelphia Phillies](/wiki/Philadelphia_Phillies "Philadelphia Phillies") | […]
```

FRAMES query 0, level 1:

```text
Instruct: Retrieve the first document needed to begin answering this multi-hop question.
Query:If my future wife has the same first name as the 15th first lady of the United States' mother and her surname is the same as the second assassinated president's mother's maiden name, what is my future wife's name?
```
</details>

**BrowseComp+** uses the same contract as the other multi-hop suites. We do not print a BrowseComp+ query or
document here, because the benchmark asks that its examples are not published in plain text.

#### NanoBEIR, BRIGHT, CoIR, ToolRet (single-hop, recovery)

The `Instruct:` line keeps the benchmark instruction at every level. At level 2 the recovery instruction
follows the query, then `Retrieved Context:` and the observed document.

<details><summary>NanoSciFact query 514: level 1 and level 2 (the observed document is relevant)</summary>

```text
Instruct: Given a scientific claim, retrieve documents that support or refute the claim
Query: High dietary calcium intakes are unnecessary for prevention of secondary hyperparathyroidism in subjects with 25(OH)D levels above 75 nmol/liter.
```

```text
Instruct: Given a scientific claim, retrieve documents that support or refute the claim
Query: High dietary calcium intakes are unnecessary for prevention of secondary hyperparathyroidism in subjects with 25(OH)D levels above 75 nmol/liter.
The previously retrieved document is a distractor or partial observation. Given the query and this document, retrieve the document that fully satisfies the information need.
Retrieved Context:
Document 1: CONTEXT Adequate vitamin D status for optimum bone health has received increased recognition in recent years; however, the ideal intake is not known. Serum 25-hydroxyvitamin D is the generally accepted indicator of vitamin D status, but no universal reference level has been reached. OBJECTIVE To […]
```
</details>

<details><summary>BRIGHT biology query 0: level 2 (the observed document is the root's top-1, not relevant; its second-ranked document is)</summary>

The level-1 state is the same text without the last three parts (the recovery line, `Retrieved Context:` and
the document).

```text
Instruct: Given a Biology post, retrieve relevant passages that help answer the post
Query: Claim in article about why insects are attracted to light
In this article they are addressing the reason insects are attracted to light when they say
Heat radiation as an attractive component is refuted by the effect of LED lighting, which supplies negligible infrared radiation yet still entraps vast numbers of insects.
I don't see why attraction to LEDs shows they're not seeking heat. Could they for example be evolutionarily programmed to associate light with heat? So that even though they don't encounter heat near/on the LEDs they still "expect" to?
The previously retrieved document is a distractor or partial observation. Given the query and this document, retrieve the document that fully satisfies the information need.
Retrieved Context:
Document 1: were the earliest organisms to produce and sense sounds. Hearing has evolved independently at least 19 times in different insect groups.
Most insects, except some cave crickets, are able to perceive light and dark. Many have acute vision capable of detecting small and rapid movements. The eyes may […]
```
</details>

<details><summary>CoIR cosqa: level 2, and the layout with two observations (levels 3–4)</summary>

```text
Instruct: Given a question about coding, retrieval code or passage that can solve user's question
Query: sort by a token in string python
The previously retrieved document is a distractor or partial observation. Given the query and this document, retrieve the document that fully satisfies the information need.
Retrieved Context:
Document 1: def _process_and_sort(s, force_ascii, full_process=True):
    """Return a cleaned string with token sorted."""
    # pull tokens
    ts = utils.full_process(s, force_ascii=force_ascii) if full_process else s
    tokens = ts.split()

    # sort tokens and join
    sorted_string = u" […]
```

With two or more observations, the single-hop layout drops the `Retrieved Context:` header and labels each
document `Incorrect document N:`. The second document here only illustrates the format: it is the root's
second-ranked document, not the selection the level-2 state made.

```text
Instruct: Given a question about coding, retrieval code or passage that can solve user's question
Query: sort by a token in string python
The previously retrieved document is a distractor or partial observation. Given the query and this document, retrieve the document that fully satisfies the information need.
Incorrect document 1: def _process_and_sort(s, force_ascii, full_process=True):
    """Return a cleaned string with token sorted."""
    # pull tokens
    ts = utils.full_process(s, force_ascii=force_ascii) if […]
Incorrect document 2: def sort_nicely(l):
    """Sort the given list in the way that humans expect."""
    convert = lambda text: int(text) if text.isdigit() else text
    alphanum_key = lambda key: [convert(c) for c in […]
```
</details>

<details><summary>ToolRet: the root instruction is the query's own instruction from the dataset</summary>

```text
Instruct: Given an `average speed calculation` task, retrieve tools that compute the average speed for a journey by processing inputs such as distances and speeds for each segment, and returning the overall average speed for the entire journey.
Query: Dave rode 30 miles at 10 miles per hour and 10 miles at 30 miles per hour. What was his average speed, in miles per hour, for the entire ride?
The previously retrieved document is a distractor or partial observation. Given the query and this document, retrieve the document that fully satisfies the information need.
Retrieved Context:
Document 1: {"name": "calculate_average_speed(distances, speeds)", "description": "def calculate_average_speed(distances, speeds):\n    \"\"\"\n    Calculates the average speed for a journey with multiple segments at different speeds.\n\n    Parameters:\n    distances (list of float): The distances covered in […]
```
</details>

#### TopiOCQA (single-hop, conversations)

The query is the serialized dialogue up to the current user turn, as `User:` / `Assistant:` blocks.

<details><summary>TopiOCQA query 2_3: level 2</summary>

```text
Instruct: Given a conversation, retrieve the next turn
Query: User:
the primary high energy molecule in human metabolism is

Assistant:
Adenosine triphosphate (ATP)

User:
what is catabolism?

Assistant:
It is the set of metabolic processes that breaks down large molecules.

User:
which hormones are related to it?
The previously retrieved document is a distractor or partial observation. Given the query and this document, retrieve the document that fully satisfies the information need.
Retrieved Context:
Document 1: Catabolism
There are many signals that control catabolism. Most of the known signals are hormones and the molecules involved in metabolism itself. Endocrinologists have traditionally classified many of the hormones as anabolic or catabolic, depending on which part of metabolism they stimulate. The […]
```
</details>

#### Other state types

- **Single-hop with continuation** (`prompts="single-hop-continuation"`, Table 14; `prompts="bright-pro"`).
  This is the same layout as recovery. The update line after the query is the continuation instruction:

  ```text
  Instruct: Given a scientific claim, retrieve documents that support or refute the claim
  Query: High dietary calcium intakes are unnecessary for prevention of secondary hyperparathyroidism in subjects with 25(OH)D levels above 75 nmol/liter.
  Given the question and the documents already retrieved, retrieve the next document needed to continue answering it.
  Retrieved Context:
  Document 1: CONTEXT Adequate vitamin D status for optimum bone health has received increased recognition in recent years; however, the ideal intake is not known. Serum 25-hydroxyvitamin D is the generally accepted indicator of […]
  ```

- **Joint feedback** (`JointFeedback(m=3)`, as in ANCE-PRF). The root's instruction and query are followed by
  the root's top-3 documents, encoded together into one vector. No update instruction is added:

  ```text
  Instruct: Given a scientific claim, retrieve documents that support or refute the claim
  Query: High dietary calcium intakes are unnecessary for prevention of secondary hyperparathyroidism in subjects with 25(OH)D levels above 75 nmol/liter.
  Retrieved Context:
  Document 1: CONTEXT Adequate vitamin D status for optimum bone health has received increased recognition in recent years; however, the ideal intake is not known. Serum […]
  Document 2: Recent evidence suggests that vitamin D intakes above current recommendations may be associated with better health outcomes. However, optimal serum […]
  Document 3: BACKGROUND Knowledge gaps have contributed to considerable variation among international dietary recommendations for vitamin D.   OBJECTIVE We aimed to […]
  ```

- **Document-as-query** (`DocAsQuerySearch`, as in COR). Child states are not rendered at all: they search
  with the selected document's own index vector.

---

## 3. Table 1: multi-hop retrieval

This is one RDR(4, 3) traversal per suite. All four RDR rows of Table 1 are readouts of the same traversal.
The rows are the single-step root, the global readout, the recovery view fused by z-agreement, and
Assembly.

```python
retr = RecursiveRetriever(ENC_MH, prompts="multi-hop")   # 4096-token states, 512-token passages, 200 candidates per state
readouts = {
    "RDR(1, 0) (single-step)": RootReadout(),
    "RDR(4, 3)": GlobalReadout(),                         # Equation 1, the primary readout
    "+ recovery (z-agreement)": recovery_fusion(),        # needs the recovery view (views=["recovery"])
    "+ Assembly": Assembly(pool=50, n=10),                # set-conditioned selection from the tree's top-50
}
for suite in ("musique", "browsecomp", "fanoutqa", "frames"):
    task = B.load_multihop(suite, f"{DATA}/{suite}")[0]
    index = index_for(retr, task)
    travs = retr.traverse(task.query_texts, index, search=TreeSearch(4, 3),
                          instruction=task.query_instructions, views=["recovery"])
    for name, ro in readouts.items():
        ranks = retr.read(travs, index, ro)
        print(f"{suite:10s} {name:26s} R@5 {recall(task, ranks, 5):6.2f}  R@10 {recall(task, ranks, 10):6.2f}")
```

Expected values (Recall@5 / Recall@10):

| Row | MuSiQue | BrowseComp+ | FanOutQA | FRAMES |
|---|---:|---:|---:|---:|
| RDR(1, 0) (single-step) | 58.51 / 65.99 | 16.87 / 23.10 | 28.63 / 42.72 | 66.77 / 76.83 |
| RDR(4, 3) | 80.14 / 87.41 | 25.28 / 33.38 | 37.78 / 57.07 | 77.41 / 86.28 |
| + recovery (z-agreement) | 81.45 / 87.56 | 25.28 / 35.02 | 40.66 / 60.26 | 77.89 / 87.21 |
| + Assembly | 79.62 / 82.86 | 23.63 / 30.23 | 49.29 / 63.52 | 79.20 / 83.43 |

The Assembly row was not part of the parity checks (Section 8).

The same run, from the command line:

```bash
python reproduce/run.py --config reproduce/configs/multihop_tree.yaml --model UKPLab/RDR-8B --data-root data/ --out results/
python reproduce/aggregate.py --config reproduce/configs/multihop_tree.yaml --results results/
```

The configuration `multihop_tree.yaml` reads this traversal with 16 readouts, which also cover Tables 3b,
15, 19, 20 and 21 (Section 6).

**Relevance labels** (Appendix A.1 and A.3):

- MuSiQue credits supporting paragraphs.
- BrowseComp+ credits its evidence documents (`qrel_evidence`), as the official evaluator does, not the smaller
  gold set (`qrel_golds`, a subset of evidence). Evidence is the harder setting.
- FanOutQA and FRAMES credit any passage of a relevant source group.

**Recovery view wording.** The configurations use the package default for the recovery view: the
chain-recovery instruction (`recovery_multihop` above) on all four suites.

- **With the default.** The package reproduces the printed MuSiQue and FRAMES recovery rows. On
  BrowseComp+ and FanOutQA it is below the printed rows: −0.89 and −2.31 Recall@5 for "+ recovery"
  (Table 1), and −0.65 and −2.97 for "recovery alone" (Table 20).
- **With the continuation instruction as the view wording.** "+ recovery" gives BrowseComp+ 24.94 and
  FanOutQA 40.78, against the printed 25.28 and 40.66, that is within 0.34 and 0.12.
- **The primary traversal and every other readout** are the same with either wording.

To run the continuation variant:

```python
cfg = rdr.PromptConfig.preset("multi-hop", instructions={"recovery_view": rdr.instructions.CONTINUATION})
retr = RecursiveRetriever(ENC_MH, prompts=cfg)
```

---

## 4. Table 2: single-hop retrieval

The recovery tree uses the benchmark instruction at the root and the recovery instruction at every
context-bearing level. Two settings differ from the multi-hop protocol:

- **`dedup="none"`**: every state selects its own top-3, so a complete tree always has 1 + 3 + 9 + 27 = 40
  states. The multi-hop default merges duplicate selections per level.
- **8192-token document budget** for the single-hop corpora.

```python
retr = RecursiveRetriever(ENC_SH, prompts="single-hop")
tree = TreeSearch(4, 3, dedup="none")
loaders = {"bright": B.load_bright, "nanobeir": B.load_nanobeir, "toolret": B.load_toolret, "coir": B.load_coir,
           "topiocqa": lambda: B.load_topiocqa(f"{DATA}/topiocqa_1m")}
scores = {}
for suite, load in loaders.items():
    per_task = {"root": [], "global": [], "global_h2": [], "global_h3": []}
    for task in load():
        index = index_for(retr, task)
        exclude = [index.positions(task.excluded_ids.get(q, ())) or None for q in task.query_ids]  # BRIGHT's excluded ids
        travs = retr.traverse(task.query_texts, index, search=tree, instruction=task.query_instructions,
                              exclude=exclude)
        for name, ro in (("root", RootReadout()), ("global", GlobalReadout()),
                         ("global_h2", GlobalReadout(levels=[1, 2])), ("global_h3", GlobalReadout(levels=[1, 2, 3]))):
            per_task[name].append((task, ndcg10(task, retr.read(travs, index, ro))))
    scores[suite] = {name: round(suite_score(suite, v), 2) for name, v in per_task.items()}
    print(suite, scores[suite])
print("Avg.", {name: round(np.mean([scores[s][name] for s in loaders]), 2) for name in ("root", "global")})
```

Expected nDCG@10. Avg. weights the five suites equally; BRIGHT-Pro is not part of it and not part of the
package.

| Row | BRIGHT | NanoBEIR | ToolRet | CoIR | TopiOCQA | Avg. |
|---|---:|---:|---:|---:|---:|---:|
| RDR(1, 0) (single-step, no context): `root` | 29.02 | 66.55 | 46.45 | 78.77 | 63.37 | 56.83 |
| RDR(4, 3) (shared tree): `global` | 30.84 | 68.13 | 48.04 | 78.88 | 70.79 | 59.34 |

These are the values printed in Table 2. The parity checks (Section 8) cover the variants of Tables 24 and
27, which differ slightly from Table 2: there the package gives BRIGHT 30.77 (Table 27: 30.81) and ToolRet
48.17 (the per-query run, 48.11). Full CoIR (all 20 subsplits) was not checked. On the 17,901-query sample,
the package is 0.68 (root) and 0.32 (tree) below the paper.

**Suite conventions** (Appendix A.1), as implemented by `suite_score`:

- BRIGHT includes all twelve domains, macro-averaged.
- NanoBEIR is the 13-task macro.
- ToolRet is the macro over its 35 query groups.
- CoIR is the ten-dataset macro over all 20 subsplits.
- TopiOCQA is the query mean over 2,514 queries.

`global_h2` and `global_h3` are prefixes of the same traversal. On TopiOCQA they give the prefix ladder of
Table 6: 70.75 and 70.81, then 70.79 for the full tree.

**Shallow-breadth ablation** (the bottom block of Table 2). RDR(2, m) is the root plus m independently
observed root candidates. It is a separate single-observation configuration with a 2048-token state budget:

```python
retr2 = RecursiveRetriever(rdr.Encoder(ST, query_max_length=2048, document_max_length=8192, document_batch_size=8),
                           prompts="single-hop")
for m in (2, 8, 16):
    search = BreadthSearch(m)        # then read out with GlobalReadout(), as above
```

| Row | BRIGHT | NanoBEIR | ToolRet | CoIR | TopiOCQA | Avg. |
|---|---:|---:|---:|---:|---:|---:|
| RDR(2, 2) | 29.90 | 67.49 | 47.62 | 78.79 | 64.00 | 57.56 |
| RDR(2, 8) | 30.16 | 67.96 | 48.08 | 78.84 | 66.49 | 58.31 |
| RDR(2, 16) | 30.35 | 68.01 | 47.99 | 78.84 | 66.73 | 58.38 |

The breadth configuration has not been checked against the paper's breadth runs yet
(`reproduce/configs/singlehop_breadth.yaml`).

From the command line, use `reproduce/configs/singlehop_tree.yaml` and `singlehop_breadth.yaml` with the
commands of Section 3.

---

## 5. Table 3: search × readout

Every search runs once per suite, and all of its readouts read that traversal (Appendix E). Some readouts
need extra state:

- `RootInterpolation` (DC-PRF) needs the state vectors: `keep_embeddings=True`.
- The single-hop realized readouts are completed with the root ranking: `Backfill(PathProduct())`.
- The single-hop column samples CoIR to at most 1,000 queries per subsplit (17,901 queries, seed 20260924).

```python
def run_grid(retr, tasks, runs, metric):
    """runs: {name: (search, {row: readout})}. Returns {row: [(task, per-query values or suite recall)]}."""
    out = defaultdict(list)
    for task in tasks:
        index = index_for(retr, task)
        exclude = [index.positions(task.excluded_ids.get(q, ())) or None for q in task.query_ids]
        for search, readouts in runs.values():
            needs = any(ro.requirements().needs_embeddings for ro in readouts.values())
            travs = retr.traverse(task.query_texts, index, search=search, instruction=task.query_instructions,
                                  exclude=exclude, keep_embeddings=needs)
            for row, ro in readouts.items():
                out[row].append((task, metric(task, retr.read(travs, index, ro))))
    return out


# (a) inference forms of prior work and (b) readout versus search, multi-hop: mean Recall@5 over four suites
MH_RUNS = {
    "tree": (TreeSearch(4, 3), {"Root query": RootReadout(), "RDR: learned tree / global readout": GlobalReadout(),
                                "learned tree / path product": PathProduct()}),
    "chain": (ChainSearch(4), {"as in DC-PRF: chain / last state, root-interpolated": RootInterpolation(0.8),
                               "chain / terminal state": TerminalState(), "chain / global readout": GlobalReadout()}),
    "feedback": (JointFeedback(3), {"as in ANCE-PRF: joint feedback / single vector": StateReadout(level=2)}),
    "beam5": (BeamSearch(5, 4), {"as in BeamDR (W=5)": ProbabilityChain(), "as in MDR (W=5)": SequenceSum()}),
    "beam13": (BeamSearch(13, 4), {"as in BeamDR (W=13)": ProbabilityChain(), "as in MDR (W=13)": SequenceSum(),
                                   "beam (W=13) / path product": PathProduct(), "beam (W=13) / global readout": GlobalReadout()}),
    "doc_as_query": (DocAsQuerySearch(4, 3), {"as in COR: document-as-query tree / rank fusion": PostOrderRRF(),
                                              "document-as-query tree / global readout": GlobalReadout()}),
}
retr = RecursiveRetriever(ENC_MH, prompts="multi-hop")
tasks = [B.load_multihop(s, f"{DATA}/{s}")[0] for s in ("musique", "browsecomp", "fanoutqa", "frames")]
mh = run_grid(retr, tasks, MH_RUNS, lambda task, ranks: recall(task, ranks, 5))
for row, vals in mh.items():
    print(f"{row:55s} {np.mean([v for _, v in vals]):6.2f}")

# single-hop: mean nDCG@10 over five suites (recovery instruction, dedup="none", CoIR sample)
SH_RUNS = {
    "tree": (TreeSearch(4, 3, dedup="none"), {"Root query": RootReadout(), "RDR: learned tree / global readout": GlobalReadout(),
                                              "learned tree / path product": Backfill(PathProduct())}),
    "chain": (ChainSearch(4, dedup="none"), {"as in DC-PRF: chain / last state, root-interpolated": RootInterpolation(0.8),
                                             "chain / terminal state": TerminalState(), "chain / global readout": GlobalReadout()}),
    "feedback": (JointFeedback(3), {"as in ANCE-PRF: joint feedback / single vector": StateReadout(level=2)}),
    "beam13": (BeamSearch(13, 4), {"beam (W=13) / path product": Backfill(PathProduct()),
                                   "beam (W=13) / global readout": GlobalReadout()}),
    "doc_as_query": (DocAsQuerySearch(4, 3, dedup="none"), {"document-as-query tree / global readout": GlobalReadout()}),
}
retr = RecursiveRetriever(ENC_SH, prompts="single-hop")
suite_tasks = {"nanobeir": B.load_nanobeir(), "bright": B.load_bright(), "toolret": B.load_toolret(),
               "coir": [t.sample(1000, seed=20260924) for t in B.load_coir()],
               "topiocqa": B.load_topiocqa(f"{DATA}/topiocqa_1m")}
per_suite = {s: run_grid(retr, ts, SH_RUNS, ndcg10) for s, ts in suite_tasks.items()}
for row in per_suite["nanobeir"]:
    print(f"{row:55s} {np.mean([suite_score(s, per_suite[s][row]) for s in suite_tasks]):6.2f}")
```

Expected (Table 3). Multi-hop is the mean Recall@5 over four suites; single-hop is the mean nDCG@10 over five
suites.

| Search / readout | Multi-hop | Single-hop |
|---|---:|---:|
| Root query | 42.70 | 56.78 |
| as in ANCE-PRF: joint feedback / single vector | 38.15 | 52.71 |
| as in DC-PRF: chain / last state, root-interpolated | 44.68 | 57.57 |
| as in BeamDR: beam (W = 5 / 13) / probability chain | 46.30 / 40.63 | n/a |
| as in MDR: beam (W = 5 / 13) / sequence sum | 44.72 / 38.98 | n/a |
| as in COR: document-as-query tree / rank fusion | 30.08 | n/a |
| RDR: learned tree / global readout | 55.15 | 59.34 |
| chain / terminal state | 32.19 | 54.31 |
| chain / global readout | 53.91 | 57.95 |
| beam (W = 13) / path product | 42.77 | 56.68 |
| beam (W = 13) / global readout | 53.88 | 59.60 |
| learned tree / path product | 52.69 | 57.65 |
| document-as-query tree / global readout | 40.41 | 55.03 |

The single-hop beam, chain-emission and COR readouts are listed in Table 24 and in
`singlehop_readouts.yaml`; Table 3 prints them as n/a. They return chains, not one ranking.

Per-suite values are in Tables 19, 21, 24, 27, 30, 32 and 33. The configurations are
`multihop_inference_forms.yaml` and `multihop_tree.yaml` (multi-hop) and `singlehop_readouts.yaml`
(single-hop).

---

## 6. Appendix tables

Each configuration stores the paper's value for every cell it covers, with the table it comes from
(`expected:` and `expected_r10:` in the YAML). Every stored value was checked against the current paper source.

| Table | What | Configuration | Run / readout keys |
|---|---|---|---|
| 5 | Matched root-to-tree comparison, RDR-8B columns | `singlehop_tree` | `tree/root`, `tree/global` |
| 6 | TopiOCQA prefix ladder, RDR-8B column | `singlehop_tree` | `tree/global_h2`, `tree/global_h3`, `tree/global` |
| 14 | Single-hop continuation geometry | `singlehop_continuation` | `tree/global_h2`, `tree/global_h3`, `tree/global` |
| 15 | Multi-hop depth and breadth at matched budgets | `multihop_tree`, `multihop_inference_forms` | `tree/global_h2`, `tree/global_h3`; `breadth12/global`, `breadth39/global` |
| 19 | Readout and recovery interaction (A, A+R, C, C+R) | `multihop_tree` | `tree/path_product`, `tree/path_recovery`, `tree/global`, `tree/recovery` |
| 20 | Recovery view alone | `multihop_tree` | `tree/recovery_alone` |
| 21 | Readout ladder on the shared traversal | `multihop_tree` | `tree/global`, `tree/selected`, `tree/selected_noroot`, `tree/mdr`, `tree/rrf`, `tree/rrf_level`, `tree/rrf_postorder`, `tree/borda` |
| 24, 27 | Single-hop inference forms and readouts | `singlehop_readouts` | all keys |
| 30 | Multi-hop inference forms (chain, DC-PRF, ANCE-PRF, beams) | `multihop_inference_forms` | `chain/*`, `feedback/state`, `beam*/*` |
| 32 | Document-as-query expansion | `multihop_inference_forms` | `doc_as_query/global`, `doc_as_query/cor` |
| 33 | Beam search, W = 5 and 13 | `multihop_inference_forms` | `beam5/*`, `beam13/*` |

The Python form of any row follows from its configuration. The `search:` entry is a
`rdr.make_search(...)` spec and each `readouts:` entry a `rdr.make_readout(...)` spec. For example,
`{name: global, levels: [1, 2]}` is `GlobalReadout(levels=[1, 2])`, the RDR(2, 3) prefix of an RDR(4, 3) run.
`{name: backfill, readout: {name: restrict, readout: global}}` is `Backfill(Restrict(GlobalReadout()))`, the
single-hop readout B.

**Not covered by the configurations:**

- The stock-encoder columns of Tables 5 and 6.
- The GRITHopper tree (Table 13).
- The context-budget controls of Tables 11 and 16 (m = 12, 39).
- The operation counts and wall-clock times of Tables 17–18 (the times depend on hardware).
- The bootstrap intervals of Tables 22, 26 and 28.
- The breakdowns that follow from per-query or per-task values of the runs above: MuSiQue by number of gold
  documents (Table 23) and the BRIGHT domains (Table 29).
- The single-hop continuation readouts and inference forms (Tables 25 and 31).
- The matched candidate pools (Table 34).
- LLM reranking (Tables 35–36).
- The training tables (8–10, 12).

---

## 7. Configure your own run

A run has four parts:

- a **prompt preset** (or your own `PromptConfig`),
- a **root instruction** per query,
- a **search**,
- a **readout**.

`RecursiveRetriever.search` returns sentence-transformers-style hits. `traverse` + `read` keep the
traversal, so you can read it out several ways.

The examples reuse the encoders of Section 1. A standalone script can pass the model name instead, e.g.
`RecursiveRetriever(MODEL, prompts="single-hop", document_max_length=8192)`. That form keeps the default
document batch size.

**Single-hop NanoBEIR with the recovery tree** (the Table 2 protocol on one task):

```python
retr = RecursiveRetriever(ENC_SH, prompts="single-hop")
task = B.load_nanobeir(selected={"NanoSciFact"})[0]
index = index_for(retr, task)
hits = retr.search(task.query_texts, index, top_k=10, search=TreeSearch(4, 3, dedup="none"),
                   instruction=rdr.instructions.root_for("nanobeir", "NanoSciFact"))
# hits[i] = [{"corpus_id": ..., "score": ..., "index": ...}, ...] for query i
```

**Multi-hop continuation on MuSiQue, or on your own passages.** The defaults are the paper's multi-hop
protocol: the multi-hop preset, `TreeSearch(4, 3)` and `GlobalReadout()`.

```python
retr = RecursiveRetriever(ENC_MH)
index = retr.build_index({"p1": "The novel Harbor Lights was written by Mara Voss.",
                          "p2": "Mara Voss was born in Linz, Austria, in 1961.",
                          "p3": "Linz lies on the Danube, the second-longest river in Europe."})
hits = retr.search("Which river flows through the birthplace of the author of Harbor Lights?", index, top_k=3)
```

**BRIGHT, reasoning-intensive** (first hop: the benchmark instruction; levels ≥ 2: recovery). BRIGHT lists
documents that must never be retrieved for a query; pass them as `exclude`.

```python
retr = RecursiveRetriever(ENC_SH, prompts="single-hop")
task = B.load_bright(selected={"biology"})[0]
index = index_for(retr, task)
exclude = [index.positions(task.excluded_ids.get(q, ())) or None for q in task.query_ids]
hits = retr.search(task.query_texts, index, top_k=10, search=TreeSearch(4, 3, dedup="none"),
                   instruction=rdr.instructions.root_for("bright", "biology"), exclude=exclude)
```

**Continuation instead of recovery on a single-hop task** (Table 14). The layout stays the single-hop one:

```python
retr = RecursiveRetriever(ENC_SH, prompts="single-hop-continuation")
```

**Your own instructions and layout.** Start from a preset and override fields. `instructions` replaces only
the roles you give:

```python
cfg = rdr.PromptConfig.preset(
    "single-hop",
    root="Given a legal question, retrieve the statute that answers it",       # default root instruction
    instructions={"recovery": rdr.instructions.RECOVERY},                       # the update at levels >= 2
)
retr = RecursiveRetriever(ENC_SH, prompts=cfg)
print(rdr.StateRenderer(cfg).render("Can my landlord keep the deposit?", ["§ 551 BGB ..."], "recovery"))
```

**Cheaper operating points** (Section 5.3 of the paper):

```python
GlobalReadout(levels=[1, 2, 3])      # RDR(3, 3): read a prefix of an RDR(4, 3) run, or search with TreeSearch(3, 3)
ChainSearch(4)                       # one chain of four encodings, still read out globally (single-hop: dedup="none")
BreadthSearch(8)                     # RDR(2, 8): 1 + 8 encodings in two rounds (single-hop, 2048-token states)
```

**Two GPUs, sharding and a YAML configuration.**

- Put the encoder and the fp16 index search on separate devices:
  `RecursiveRetriever(ENC_MH, index_device="cuda:1")`, with the model loaded on `cuda:0`. Query batches
  then overlap.
- To shard, slice the queries.
- Any of the runs above can be written as a configuration for `reproduce/run.py`:

```yaml
name: my_run
prompts: single-hop
suites: [nanobeir]
query_max_length: 4096
document_max_length: 8192
runs:
  - name: tree
    search: {name: tree, depth: 4, branching: 3, dedup: none}
    readouts: {root: root, global: global, rdr33: {name: global, levels: [1, 2, 3]}}
expected:
  metric: ndcg@10
```

---

## 8. Exact mode, numerics and parity

**Exact mode.** The bf16 embeddings depend slightly on which texts share an encoder batch. By default the
package sorts states by length, which is faster, and the results differ from the paper by small amounts.
The batch composition of the paper's query states is reproduced with fixed consecutive batches, one engine
batch, and states grouped per query (multi-hop) or per slot (single-hop). This is `--exact` in
`reproduce/run.py`. Document embeddings are computed anew in either mode, so a few near-tied ranks can
still differ:

```python
enc = rdr.Encoder(ST, query_max_length=4096, document_max_length=512, batch_size=8, sort_by_length=False)
retr = RecursiveRetriever(enc, prompts="multi-hop", query_batch_size=10**9, inflight=1,
                          encode_grouping="query")          # "slot" for the single-hop presets
```

**Parity with the paper.** The package was checked query by query against the runs that produced the
paper's numbers, using the same model, data and cached document embeddings.

- **Multi-hop**: 76 of 88 checked readout cells lie within ±0.3 Recall@5 of the paper.
  - Checked: the single-step root, the global readout, path product, B and B without root, MDR sequence sum,
    recovery alone and + recovery of the RDR(4, 3) tree, and the chain, joint-feedback and beam arms of
    `multihop_inference_forms` (Tables 1, 19–21, 30, 33).
  - Not checked: Table 1 "+ Assembly", A+R of Table 19 (`path_recovery`), the RRF and Borda rows of Table 21,
    Table 15 (`global_h2`, `global_h3`, `breadth12`, `breadth39`) and the document-as-query runs of Table 32.
  - Table 1's single-step and RDR(4, 3) rows agree within ±0.30 Recall@5 and ±0.28 Recall@10.
  - With harness-side patches for the paper's GPU numerics and tie order (not part of the package), the
    traversals are bitwise identical to the paper's runs for every query.
  - The exception is the recovery rows on BrowseComp+ and FanOutQA (Section 3, recovery view wording).
- **Single-hop** (Tables 24 and 27, final aggregation 2026-09-26):
  - On NanoBEIR, BRIGHT, TopiOCQA and ToolRet, 14 of the checked arms are within ±0.25 nDCG@10 of the paper,
    with 88–98% of the queries identical. These are the tree, chain, joint-feedback, document-as-query and
    beam/global arms.
  - The chain-emission readouts (BeamDR, MDR) are within ±0.51. They reorder whole chains when chain scores
    are nearly tied.
  - CoIR was checked on 31 of the 34 shards of the 17,901-query sample (16,401 queries). There the same
    arms lie between −0.85 and +0.16, and the chain-emission readouts up to +1.14.
  - The shallow-breadth runs and BRIGHT-Pro were not checked.

The remaining per-query differences come from encoder numerics and from exactly tied fp16 scores ordered
differently. Every checked cell is listed in [`reproduce/PARITY.md`](reproduce/PARITY.md).

**The code in this guide** was run as written, on small subsets, with RDR-8B on one A100 (2026-10-01):

- 12 queries per task and reduced corpora, except for MuSiQue, which used the full corpus;
- NanoSciFact, BRIGHT pony and biology, CoIR cosqa, ToolRet and TopiOCQA for the single-hop cells.

Every cell completed. On the 12 MuSiQue queries, the Table 1 cell matches the parity runs query by query
(global readout and + recovery 12/12, single-step 11/12).

---

## 9. Package entry points

| Component | Where | Role |
|---|---|---|
| `RecursiveRetriever` | `rdr/retriever.py` | model + prompts + search + readout; `build_index`, `search`, `traverse`, `read` |
| `Encoder`, `load_sentence_transformer` | `rdr/encoder.py` | wraps any `SentenceTransformer` (last-token pooling, normalized); batching, devices, token truncation |
| `DenseIndex`, `Index` | `rdr/index.py` | exact cosine search over cached fp16 document vectors; `positions()` for exclusions; save/load; the `Index` protocol |
| `FaissIndex` | `rdr/index_faiss.py` | FAISS behind the same protocol (extra `[faiss]`); exact only with `factory="Flat"` |
| `compat` | `reproduce/compat.py` | reproduction-only variants of earlier runs (`LegacyTreeSearch`, `NormalizedGlobalReadout`); importing it registers the `compat.*` names |
| `PromptConfig`, `StateRenderer`, presets | `rdr/prompts.py` | state rendering (Section 2); `PromptConfig.preset(...)` |
| `rdr.instructions` | `rdr/instructions.py` | the instruction strings and `root_for(benchmark, task)` |
| Search strategies | `rdr/search/strategies.py` | `TreeSearch`, `ChainSearch`, `BreadthSearch`, `BeamSearch`, `DocAsQuerySearch`, `JointFeedback`, `DenseSearch` |
| Search engine | `rdr/search/engine.py` | level-synchronous batching over queries, views (recovery), exclusions |
| Readouts | `rdr/readout/` | `GlobalReadout` (Eq. 1), realized, fusion, model-based, views, `Restrict`/`Backfill` wrappers |
| Registry | `rdr/registry.py` | `make_search` / `make_readout` from names or dicts (the YAML specs) |
| Benchmarks and metrics | `rdr/evaluation/` | the paper's loaders (`Task`), Recall@k over gold groups, nDCG@k, α-nDCG@k |
| Command-line runner | `reproduce/run.py`, `reproduce/aggregate.py` | one traversal per search, every readout of a table, comparison with the stored paper values |

The full API reference is generated from the code: <https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/>.

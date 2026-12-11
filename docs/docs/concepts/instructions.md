# Instructions

> Every state starts with an instruction. The root uses the benchmark's retrieval instruction; every context-bearing level uses one update instruction, continuation or recovery.

Web page (interactive, with animations): https://ukplab.github.io/RecursiveDenseRetrieval/docs/concepts/instructions/
All docs as Markdown: https://ukplab.github.io/RecursiveDenseRetrieval/llms.txt

**Continuation** asks for evidence that is still missing given the observed documents. It drives the multi-hop trees and BRIGHT-Pro. **Recovery** treats the observed document as a distractor or partial observation and asks again for the document that satisfies the need. It drives the single-hop trees. Because the instruction is part of the state, the same observations encoded under the two roles give two views, which the optional [recovery fusion](https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/recovery-fusion.md) combines.

```python
from rdr import instructions

instructions.get("continuation")               # evidence completion (multi-hop, BRIGHT-Pro)
instructions.get("recovery")                   # relevance refinement (single-hop)
instructions.get("recovery_multihop")          # the optional recovery view of a multi-hop tree
instructions.root_for("bright", "biology")     # a benchmark's root instruction
instructions.root_for("coir", "cosqa")
```

## Update instructions (levels ≥ 2)

| key | instruction |
| --- | --- |
| continuation | "Given the question and the documents already retrieved, retrieve the next document needed to continue answering it." |
| recovery | "The previously retrieved document is a distractor or partial observation. Given the query and this document, retrieve the document that fully satisfies the information need." |
| recovery_multihop | "The previously retrieved document is a distractor. Given the question and this incorrect document, retrieve the correct document that continues the chain." |

## Root instructions (level 1)

| benchmark | instruction |
| --- | --- |
| musique, browsecomp, fanoutqa, frames | "Retrieve the first document needed to begin answering this multi-hop question." |
| topiocqa | "Given a conversation, retrieve the next turn" |
| toolret | "Retrieve the most relevant tool. (fallback; queries carry their own instruction)" |
| bright_pro | "Instruct: Given a {task} post, retrieve relevant passages that help answer the post" |

### BRIGHT

| task | instruction |
| --- | --- |
| biology | "Given a Biology post, retrieve relevant passages that help answer the post" |
| earth_science | "Given a Earth Science post, retrieve relevant passages that help answer the post" |
| economics | "Given a Economics post, retrieve relevant passages that help answer the post" |
| psychology | "Given a Psychology post, retrieve relevant passages that help answer the post" |
| robotics | "Given a Robotics post, retrieve relevant passages that help answer the post" |
| stackoverflow | "Given a Stack Overflow post, retrieve relevant passages that help answer the post" |
| sustainable_living | "Given a Sustainable Living post, retrieve relevant passages that help answer the post" |
| pony | "Given a Pony coding problem, retrieve relevant passages that help answer the problem" |
| leetcode | "Given a coding problem, retrieve relevant examples that help answer the problem" |
| aops | "Given a Math problem, retrieve relevant examples that help answer the problem" |
| theoremqa_theorems | "Given a Math problem, retrieve relevant theorems that help answer the problem" |
| theoremqa_questions | "Given a Math problem, retrieve relevant examples that help answer the problem" |

### NanoBEIR

| task | instruction |
| --- | --- |
| NanoArguAna | "Given a claim, find documents that refute the claim" |
| NanoClimateFEVER | "Given a claim about climate change, retrieve documents that support or refute the claim" |
| NanoDBPedia | "Given a query, retrieve relevant entity descriptions from DBPedia" |
| NanoFEVER | "Given a claim, retrieve documents that support or refute the claim" |
| NanoFiQA2018 | "Given a financial question, retrieve user replies that best answer the question" |
| NanoHotpotQA | "Given a multi-hop question, retrieve documents that can help answer the question" |
| NanoMSMARCO | "Given a web search query, retrieve relevant passages that answer the query" |
| NanoNFCorpus | "Given a question, retrieve relevant documents that best answer the question" |
| NanoNQ | "Given a question, retrieve Wikipedia passages that answer the question" |
| NanoQuoraRetrieval | "Given a question, retrieve questions that are semantically equivalent to the given question" |
| NanoSCIDOCS | "Given a scientific paper title, retrieve paper abstracts that are cited by the given paper" |
| NanoSciFact | "Given a scientific claim, retrieve documents that support or refute the claim" |
| NanoTouche2020 | "Given a question, retrieve detailed and persuasive arguments that answer the question" |

### CoIR

| task | instruction |
| --- | --- |
| codetrans-dl | "Given a piece for code, retrieval semantically similar code" |
| codetrans-contest | "Given a piece for code, retrieval semantically similar code" |
| CodeSearchNet-ccr | "Given a code comment, retrieve the code snippet corresponding to that comment." |
| CodeSearchNet | "Given a code snippet, retrieve the comment corresponding to that code." |
| apps | "Given a question about code problem, retrieval code that can solve user's problem" |
| cosqa | "Given a question about coding, retrieval code or passage that can solve user's question" |
| stackoverflow-qa | "Given a question about coding, retrieval code or passage that can solve user's question" |
| codefeedback-st | "Given a question about coding, retrieval code or passage that can solve user's question" |
| codefeedback-mt | "Given a question about coding, retrieval code or passage that can solve user's question" |
| synthetic-text2sql | "Given a user's question, retrieve SQL queries that are appropriate responses to the question" |

The strings are those of the evaluation code that produced the paper's numbers, including their spelling (for example CoIR's `retrieval code`). They are shown as JSON strings so that trailing spaces are visible.

## Custom instructions

Override any role in a preset, or pass a root instruction per call (a string for all queries, or one per query). The encoder was trained with the instructions above; other wordings work but are not what the paper measured.

```python
from rdr import PromptConfig, RecursiveRetriever

prompts = PromptConfig.preset(
    "single-hop",
    instructions={"recovery": "Given the query and this near-miss document, retrieve the document that answers it."},
)
retriever = RecursiveRetriever("UKPLab/RDR-8B", prompts=prompts)
retriever.search(queries, index, instruction="Given a question, retrieve passages that answer it")
```

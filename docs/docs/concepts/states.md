# States & prompts

> A state is the text `s = [ι; q; ctx(O_s)]`: an instruction, the query and the documents observed on its path. The encoder maps it to one vector, `z_s = f_θ(s)`, which scores the fixed index, `ℓ_s(d) = cos(z_s, e_d)`. Documents are encoded once and never change during search.

Web page (interactive, with animations): https://ukplab.github.io/RecursiveDenseRetrieval/docs/concepts/states/
All docs as Markdown: https://ukplab.github.io/RecursiveDenseRetrieval/llms.txt

The root state has no observations. Every child appends one retrieved document to its parent's path, so a state at level *h* has observed *h − 1* documents. How the instruction, the query and the observations are laid out is the **prompt configuration**. The paper uses one layout for multi-hop and another for single-hop suites. Below are the exact strings the package renders:

**Preset `"multi-hop"`**: MuSiQue, BrowseComp+, FanOutQA, FRAMES: continuation replaces the root instruction.

**root (level 1)**

```text
Instruct: Retrieve the first document needed to begin answering this multi-hop question.
Query:{query}
```

**level 2**

```text
Instruct: Given the question and the documents already retrieved, retrieve the next document needed to continue answering it.
Query:{query}
Document 1: {document 1}
```

**level 3**

```text
Instruct: Given the question and the documents already retrieved, retrieve the next document needed to continue answering it.
Query:{query}
Document 1: {document 1}
Document 2: {document 2}
```

**recovery view**

```text
Instruct: The previously retrieved document is a distractor. Given the question and this incorrect document, retrieve the correct document that continues the chain.
Query:{query}
Document 1: {document 1}
Retrieved (incorrect):
{document 2}
```

**Preset `"single-hop"`**: BRIGHT, NanoBEIR, ToolRet, CoIR, TopiOCQA: the root instruction stays, recovery follows the query.

**root (level 1)**

```text
Instruct: {benchmark instruction}
Query: {query}
```

**level 2**

```text
Instruct: {benchmark instruction}
Query: {query}
The previously retrieved document is a distractor or partial observation. Given the query and this document, retrieve the document that fully satisfies the information need.
Retrieved Context:
Document 1: {document 1}
```

**level 3**

```text
Instruct: {benchmark instruction}
Query: {query}
The previously retrieved document is a distractor or partial observation. Given the query and this document, retrieve the document that fully satisfies the information need.
Incorrect document 1: {document 1}
Incorrect document 2: {document 2}
```

**Preset `"single-hop-continuation"`**: Single-hop trees driven by continuation (Tables 14, 25, 31).

**root (level 1)**

```text
Instruct: {benchmark instruction}
Query: {query}
```

**level 2**

```text
Instruct: {benchmark instruction}
Query: {query}
Given the question and the documents already retrieved, retrieve the next document needed to continue answering it.
Retrieved Context:
Document 1: {document 1}
```

**level 3**

```text
Instruct: {benchmark instruction}
Query: {query}
Given the question and the documents already retrieved, retrieve the next document needed to continue answering it.
Incorrect document 1: {document 1}
Incorrect document 2: {document 2}
```

**Preset `"bright-pro"`**: BRIGHT-Pro: continuation at every context level.

**root (level 1)**

```text
Instruct: {benchmark instruction}
Query: {query}
```

**level 2**

```text
Instruct: {benchmark instruction}
Query: {query}
Given the question and the documents already retrieved, retrieve the next document needed to continue answering it.
Retrieved Context:
Document 1: {document 1}
```

**level 3**

```text
Instruct: {benchmark instruction}
Query: {query}
Given the question and the documents already retrieved, retrieve the next document needed to continue answering it.
Incorrect document 1: {document 1}
Incorrect document 2: {document 2}
```

## Presets

- `"multi-hop"` (default): the root uses the shared multi-hop root instruction. Deeper states replace it with *continuation*. Observations are `Document i:` lines, each capped at 512 tokens.
- `"single-hop"`: the root uses the benchmark's instruction, passed per call or per query. Deeper states keep it and add the *recovery* instruction after the query. One observation appears as `Retrieved Context:` / `Document 1:`; several appear as `Incorrect document i:`.
- `"single-hop-continuation"` and `"bright-pro"`: the single-hop layout with continuation as the update.
- The **recovery view** of a multi-hop tree re-renders a proposal's path. It marks the last document as `Retrieved (incorrect):` and uses the chain-recovery instruction ([recovery fusion](https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout/recovery-fusion.md)).

```python
from rdr import PromptConfig, RecursiveRetriever

retriever = RecursiveRetriever("UKPLab/RDR-8B", prompts="single-hop")        # a preset by name
prompts = PromptConfig.preset("multi-hop", observation_max_tokens=1024)     # a preset with overrides
retriever = RecursiveRetriever("UKPLab/RDR-8B", prompts=prompts)
```

## Roles

Every state has a role that selects its instruction: `root`, the primary roles `continuation` and `recovery`, `recovery_view` (the auxiliary view), `feedback` (joint pseudo-relevance feedback) and `assembly` (set-conditioned selection). Search strategies set the primary role from the prompt configuration.

```python
from rdr import PromptConfig, StateRenderer

renderer = StateRenderer(PromptConfig.preset("multi-hop"))
print(renderer.render("Which river flows through …?", ["Book X — written by author Y"], "continuation"))
# Instruct: Given the question and the documents already retrieved, retrieve the next document needed to continue answering it.
# Query:Which river flows through …?
# Document 1: Book X — written by author Y
```

## A custom configuration

```python
from rdr import ContextLayout, PromptConfig

prompts = PromptConfig(
    root="Given a question, retrieve passages that answer it",
    instructions={"continuation": "Given the question and the passages so far, retrieve the next one."},
    primary_role="continuation",
    wrap="keep",                                          # keep the root instruction, add the update line
    head="Instruct: {instruction}\nQuery: {query}",
    layouts={1: ContextLayout(header="Retrieved Context:")},   # one observed document
    default_layout=ContextLayout(item="Document {i}: {text}"),  # two or more
    observation_max_tokens=512,
)
```

The presets are the formats of the paper's evaluation runs. Other layouts and wordings run, but they are not what the paper measured. All fields are listed in the [PromptConfig reference](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/prompts.md#api-promptconfig).

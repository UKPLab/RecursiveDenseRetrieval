# Prompts & instructions

> How states are rendered to text: instructions per role, the observation layout and the paper's presets.

Web page (interactive, with animations): https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/prompts/
All docs as Markdown: https://ukplab.github.io/RecursiveDenseRetrieval/llms.txt

[PromptConfig](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/prompts/#api-promptconfig)[ContextLayout](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/prompts/#api-contextlayout)[StateRenderer](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/prompts/#api-staterenderer)[get](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/prompts/#api-get)[root_for](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/prompts/#api-root_for)

### [rdr.PromptConfig](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/prompts/#api-promptconfig)

`"custom"` · [guide](https://ukplab.github.io/RecursiveDenseRetrieval/docs/concepts/states.md) · [[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/prompts.py)

`class rdr.PromptConfig(root='Retrieve the first document needed to begin answering this multi-hop question.', instructions=<factory>, primary_role='continuation', wrap='replace', wrap_by_role=<factory>, head='Instruct: {instruction}\nQuery:{query}', layouts=<factory>, default_layout=<factory>, feedback_layout=None, incorrect='Retrieved (incorrect):\n{text}', strip=False, observation_max_tokens=512, name='custom')`

Instructions and text layout of all states.

**Parameters**

- `root` (`str | None`, default `'Retrieve the first document needed to begin answering this multi-hop question.'`): Default root instruction; a per-query instruction passed to `search(..., instruction=...)` overrides it (benchmark instructions differ per task).
- `instructions` (`dict[str, str]`, default `<factory>`): Role -> update instruction. Roles: `continuation`, `recovery` (primary roles), `recovery_view` (the recovery re-encoding of a continuation tree), `feedback` (joint pseudo-relevance feedback), `assembly` (set-conditioned selection).
- `primary_role` (`str`, default `'continuation'`): Role of the context-bearing states that drive the search.
- `wrap` (`str`, default `'replace'`): `"replace"`: the update instruction replaces the root instruction in the head (multi-hop); `"keep"`: the head keeps the root instruction and the update follows the query (single-hop).

**Advanced parameters (9)**

- `wrap_by_role` (`dict[str, str]`, default `<factory>`): Per-role override of `wrap`.
- `head` (`str`, default `'Instruct: {instruction}\nQuery:{query}'`): Instruction/query line, `{instruction}` and `{query}`.
- `layouts` (`dict[int, ContextLayout]`, default `<factory>`): Observation layout per number of observed documents (`1`, `2` …).
- `default_layout` (`ContextLayout`, default `<factory>`): Layout for every other number of observed documents.
- `feedback_layout` (`ContextLayout | None`, default `None`): Layout of the joint-feedback state.
- `incorrect` (`str`, default `'Retrieved (incorrect):\n{text}'`): Rendering of the last observation in the multi-hop recovery view (`{text}`).
- `strip` (`bool`, default `False`): Strip whitespace from instruction, query and documents (single-hop protocol).
- `observation_max_tokens` (`int | None`, default `512`): Token cap per injected document (multi-hop: 512); `None` disables it.
- `name` (`str`, default `'custom'`): Name of the configuration (presets set it).

`PromptConfig.preset(name)`

→ PromptConfig

Named configurations (see `PRESETS`): `"multi-hop"`, `"single-hop"`, `"single-hop-continuation"`, `"bright-pro"`.

**Parameters**

- `name` (`str`, required): Preset name.

### [rdr.ContextLayout](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/prompts/#api-contextlayout)

[[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/prompts.py)

`class rdr.ContextLayout(header='', item='Document {i}: {text}')`

How the observed documents of a state are written.

**Parameters**

- `header` (`str`, default `''`): Optional line before the documents (e.g. `"Retrieved Context:"`).
- `item` (`str`, default `'Document {i}: {text}'`): One document, `{i}` is 1-based, `{text}` the document.

`ContextLayout.render(docs)`

→ str

Render observed documents (`{i}` counts from 1).

**Parameters**

- `docs` (`Sequence[str]`, required): Document texts in path order.

### [rdr.StateRenderer](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/prompts/#api-staterenderer)

[[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/prompts.py)

`class rdr.StateRenderer(config, truncate=None)`

Renders states to text with a [PromptConfig](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/prompts.md#api-promptconfig) and an optional token-level truncation.

**Parameters**

- `config` (`PromptConfig`, required): The prompt configuration.

**Advanced parameters (1)**

- `truncate` (`Callable[[str, int | None], str] | None`, default `None`): `truncate(text, max_tokens)` used for `observation_max_tokens` (the retriever passes the encoder tokenizer's encode/decode truncation).

`StateRenderer.render(query, observations, role, instruction=None, level=None)`

→ str

Render one state.

**Parameters**

- `query` (`str`, required): The query (conversations: the serialized dialogue).
- `observations` (`Sequence[str]`, required): Observed document texts in path order (empty for the root).
- `role` (`str`, required): `root` or an update role (`continuation`, `recovery`, `recovery_view`, `feedback`, `assembly` …).
- `instruction` (`str | None`, default `None`): This query's root instruction (overrides `config.root`).
- `level` (`int | None`, default `None`): Informational (1 = root).

### [rdr.instructions.get](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/prompts/#api-get)

[[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/instructions.py)

`rdr.instructions.get(key)`

Instruction by key (`recovery`, `continuation`, `recovery_multihop`, `multihop` …).

**Parameters**

- `key` (`str`, required): One of `INSTRUCTIONS`.

### [rdr.instructions.root_for](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api/prompts/#api-root_for)

[[source]](https://github.com/UKPLab/RecursiveDenseRetrieval/blob/main/src/rdr/instructions.py)

`rdr.instructions.root_for(benchmark, task=None)`

The root instruction for a benchmark/task, e.g. `root_for("bright", "biology")`.

**Parameters**

- `benchmark` (`str`, required): `musique`, `browsecomp`, `fanoutqa`, `frames`, `bright`, `nanobeir`, `coir`, `topiocqa`, `toolret` or `bright_pro`.
- `task` (`str | None`, default `None`): Task within the benchmark (BRIGHT domain, NanoBEIR dataset, CoIR task, BRIGHT-Pro task).

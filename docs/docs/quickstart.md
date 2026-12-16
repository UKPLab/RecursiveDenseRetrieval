# Quickstart

> Load the model, encode a corpus once, and search. The defaults are the paper's multi-hop configuration: the tree RDR(4, 3) read out by the global readout.

Web page (interactive, with animations): https://ukplab.github.io/RecursiveDenseRetrieval/docs/quickstart/
All docs as Markdown: https://ukplab.github.io/RecursiveDenseRetrieval/llms.txt

```python
from rdr import RecursiveRetriever, DenseIndex

retriever = RecursiveRetriever("UKPLab/RDR-8B")      # TreeSearch(4, 3) + GlobalReadout()

corpus = {
    "d1": "The novel Harbor Lights was written by Mara Voss.",
    "d2": "Mara Voss was born in Linz, Austria, in 1961.",
    "d3": "Linz lies on the Danube, the second-longest river in Europe.",
    "d4": "Harbor Lights was adapted for the stage in 2004.",
    "d5": "Graz is the second-largest city in Austria.",
}
index = retriever.build_index(corpus)                # every document is encoded once
index.save("rdr_index")                              # vectors, ids and texts
index = DenseIndex.load("rdr_index", device=retriever.index_device)  # later: no encoding

query = "Which river flows through the birthplace of the author of Harbor Lights?"
hits = retriever.search(query, index, top_k=3)       # ranked hits for this query
for hit in hits:
    print(hit["corpus_id"], round(hit["score"], 4), index.text(hit["index"]))
```

`search` returns the hits ranked by score, in the format of sentence-transformers' `semantic_search`. Each hit is a dictionary such as `{"corpus_id": "d3", "score": …, "index": 2}`: the document's id from your corpus, its readout score, and its row in the index, whose text `index.text(hit["index"])` returns. A list of queries returns one such list per query. The root state encodes the question with the multi-hop root instruction. Each child appends one retrieved document as text, so the encoder sees the author's name before it looks for the birthplace. The global readout then ranks every candidate that any state scored, not only the documents on the selected paths.

`index.save` writes the document vectors, ids and texts to a directory, and `DenseIndex.load` reads them back, so a corpus is encoded once. `build_index(corpus, cache_dir="rdr_index")` does both in one call: it encodes and saves the first time and loads on every later run.

## Change the search, keep the readout

A search strategy decides which states form; the readout decides how their scores become one ranking. The readout stays the global readout unless you ask for another one. Realized outputs, such as the chains a beam retriever returns, are requested explicitly.

```python
from rdr import ChainSearch, BeamSearch, BreadthSearch, ProbabilityChain

retriever.search(query, index, search=ChainSearch(depth=4))     # 4 states, global readout
retriever.search(query, index, search=BreadthSearch(width=8))   # RDR(2, 8)
retriever.search(query, index, search=BeamSearch(width=5))      # beam, global readout
retriever.search(query, index, search=BeamSearch(width=5),
                 readout=ProbabilityChain())                    # BeamDR's own output
```

## Single-hop retrieval

For single-hop suites the tree carries the **recovery** instruction: each child treats the observed document as a distractor or partial match and looks again. The root uses the benchmark's own instruction, per query if needed. This is a script of its own: the prompts belong to the retriever, so it is created with the single-hop prompts and the paper's single-hop tree, `TreeSearch(4, 3, dedup="none")`.

```python
from rdr import RecursiveRetriever, TreeSearch, instructions

retriever = RecursiveRetriever(
    "UKPLab/RDR-8B",
    prompts="single-hop",                     # recovery instruction at every context level
    search=TreeSearch(4, 3, dedup="none"),    # the paper's single-hop tree
)
corpus = {
    "c1": "Vitamin C is required to synthesize collagen.",
    "c2": "Scurvy is caused by a lack of vitamin C in the diet.",
    "c3": "Collagen gives skin and connective tissue their strength.",
    "c4": "Oranges contain about 53 mg of vitamin C per 100 g.",
}
index = retriever.build_index(corpus)

query = "A lack of vitamin C weakens connective tissue."
hits = retriever.search(
    query, index, top_k=3,
    instruction=instructions.root_for("nanobeir", "NanoSciFact"),  # benchmark root instruction
)
for hit in hits:
    print(hit["corpus_id"], round(hit["score"], 4), index.text(hit["index"]))
```

## Search once, read out many times

```python
from rdr import GlobalReadout, PathProduct, RRF

traversals = retriever.traverse([query], index)              # search once: all states
for readout in [GlobalReadout(), PathProduct(), RRF()]:
    ranking = retriever.read(traversals, index, readout)[0]  # no further encoding
    print(type(readout).__name__, [index.ids[i] for i in ranking.top(3).ids])
```

## Two GPUs

```python
retriever = RecursiveRetriever(
    "UKPLab/RDR-8B",
    encode_device="cuda:0",   # the encoder
    index_device="cuda:1",    # the fp16 index and the exact search
)
```

While one query batch is encoded on the first GPU, another is searched on the second (`inflight=2`, the default). See [Devices & batching](https://ukplab.github.io/RecursiveDenseRetrieval/docs/execution.md).

## Next

- [States & prompts](https://ukplab.github.io/RecursiveDenseRetrieval/docs/concepts/states.md): what the encoder sees at every level.
- [Search × readout](https://ukplab.github.io/RecursiveDenseRetrieval/docs/concepts/search-and-readout.md): how dense, feedback, chain, beam and tree retrieval are instances of one operator.
- [Configurator](https://ukplab.github.io/RecursiveDenseRetrieval/docs/combinations.md): every combination with the paper's numbers.

The snippets run as shown; the corpus above is for illustration.

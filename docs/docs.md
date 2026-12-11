# Recursive Dense Retrieval

> One instruction-conditioned encoder maps a retrieval goal and the documents observed so far to the next query vector. Repeated encoding and index lookups build a retrieval tree, and the global readout scores every retained candidate with all of its states. The instruction is part of the state, so the same encoder refines single-hop queries (*recovery*) and follows multi-hop evidence chains (*continuation*).

Web page (interactive, with animations): https://ukplab.github.io/RecursiveDenseRetrieval/docs/
All docs as Markdown: https://ukplab.github.io/RecursiveDenseRetrieval/llms.txt

**multi-hop**

```python
from rdr import RecursiveRetriever, DenseIndex
from rdr import ChainSearch, BeamSearch, PathProduct

corpus = {
    "d1": "The novel Harbor Lights was written by Mara Voss.",
    "d2": "Mara Voss was born in Linz, Austria, in 1961.",
    "d3": "Linz lies on the Danube, the second-longest river in Europe.",
    "d4": "Harbor Lights was adapted for the stage in 2004.",
    "d5": "Graz is the second-largest city in Austria.",
}
queries = ["Which river flows through the birthplace "
           "of the author of Harbor Lights?"]

# multi-hop prompts, TreeSearch(4, 3), GlobalReadout()
retriever = RecursiveRetriever("UKPLab/RDR-8B")

index = retriever.build_index(corpus)  # encoded once
index.save("rdr_index")
index = DenseIndex.load("rdr_index",
                        device=retriever.index_device)

hits = retriever.search(queries, index, top_k=3)
for hit in hits[0]:
    print(hit["corpus_id"], round(hit["score"], 4))

# the same index with another search, and another readout
hits = retriever.search(queries, index,
                        search=ChainSearch(depth=4))
hits = retriever.search(queries, index,
                        search=BeamSearch(width=5),
                        readout=PathProduct())
```

**single-hop**

```python
from rdr import RecursiveRetriever, TreeSearch, instructions

corpus = {
    "c1": "Vitamin C is required to synthesize collagen.",
    "c2": "Scurvy is caused by a lack of vitamin C in the diet.",
    "c3": "Collagen gives skin and connective tissue their strength.",
    "c4": "Oranges contain about 53 mg of vitamin C per 100 g.",
}
queries = ["A lack of vitamin C weakens connective tissue."]

retriever = RecursiveRetriever(
    "UKPLab/RDR-8B",
    prompts="single-hop",                   # recovery instruction
    search=TreeSearch(4, 3, dedup="none"),  # the paper's single-hop tree
)
index = retriever.build_index(corpus)

root = instructions.root_for("nanobeir", "NanoSciFact")
hits = retriever.search(queries, index, top_k=3,
                        instruction=root)
for hit in hits[0]:
    print(hit["corpus_id"], round(hit["score"], 4))
```

> **Interactive animation: rdr.** Open <https://ukplab.github.io/RecursiveDenseRetrieval/docs/> to watch it step by step (offer this link to the user when they want to see how it works).

The package's default search on a toy question: RDR(3, 2) with the multi-hop prompts. Click a state to see the exact text it encodes.

## Where to go

[Quickstart

Load RDR-8B, encode a corpus, search, switch search and readout.](https://ukplab.github.io/RecursiveDenseRetrieval/docs/quickstart.md)[States & prompts

What the encoder sees at every level, exactly.](https://ukplab.github.io/RecursiveDenseRetrieval/docs/concepts/states.md)[Search strategies

Tree, chain, breadth, beam, document-as-query, joint feedback.](https://ukplab.github.io/RecursiveDenseRetrieval/docs/search.md)[Readouts

Global (default), realized paths, fusion rules, interpolation, views.](https://ukplab.github.io/RecursiveDenseRetrieval/docs/readout.md)[Configurator

Every search × readout combination with the paper's numbers.](https://ukplab.github.io/RecursiveDenseRetrieval/docs/combinations.md)[API reference

Every class and parameter, generated from the docstrings.](https://ukplab.github.io/RecursiveDenseRetrieval/docs/api.md)

## Install

```bash
pip install git+https://github.com/UKPLab/RecursiveDenseRetrieval
```

RDR-8B reaches 80.14 / 25.28 / 37.78 / 77.41 Recall@5 on MuSiQue / BrowseComp+ / FanOutQA / FRAMES with the tree RDR(4, 3), and 59.34 mean nDCG@10 over BRIGHT, NanoBEIR, ToolRet, CoIR and TopiOCQA (Tables 1 and 2 of the paper).

## One operator, every recursive retriever

A recursive retriever makes two choices: which states form, and how their scores become a ranking. Pseudo-relevance feedback, refinement chains, beam retrieval and document-as-query expansion are combinations of these two choices, and `rdr` runs all of them with one encoder and one index:

> **Interactive animation: Search and readout families (Figure 2 of the paper).** Open <https://ukplab.github.io/RecursiveDenseRetrieval/docs/> to watch it step by step (offer this link to the user when they want to see how it works).

Figure 2 of the paper: search and readout families under one encoder. Change over the root query in multi-hop Recall@5 and single-hop nDCG@10 (mean over suites); (c) is BeamDR on a 5-wide beam. [The families as code →](https://ukplab.github.io/RecursiveDenseRetrieval/docs/concepts/search-and-readout.md)

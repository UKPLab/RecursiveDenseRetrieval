#!/bin/bash
# BM25 index (Lucene via Pyserini 1.2.0) of the BrowseComp-Plus corpus for the keyword_search tool.
#   bash bm25_index.sh corpus.jsonl bm25/          (needs Java 21: JAVA_HOME; and pip install pyserini==1.2.0)
# Fields: contents (the full text) and title (from the document's front matter "---\ntitle: ..."). Positions, document
# vectors and raw text stored (phrase and proximity queries). Analyzer: Pyserini's default (Lucene English: Porter
# stemming, stopwords). About 4 minutes with 16 threads; 3.6 GB.
set -eu
CORPUS=$1; OUT=$2
PY=${PYTHON:-python}
mkdir -p "$OUT/collection"
$PY - "$CORPUS" "$OUT/collection/docs.jsonl" <<'P'
import json, re, sys
n = 0
with open(sys.argv[2], "w") as f:
    for line in open(sys.argv[1]):
        d = json.loads(line)
        m = re.match(r"---\s*\ntitle:\s*(.*?)\n", d["text"])
        title = m.group(1).strip() if m else (d.get("title") or "")     # other collections: their title field
        f.write(json.dumps({"id": str(d.get("docid", d.get("id"))), "contents": d["text"], "title": title}) + "\n")
        n += 1
print("collection", n, "docs")
P
rm -rf "$OUT/index"
$PY -m pyserini.index.lucene --collection JsonCollection --input "$OUT/collection" --index "$OUT/index" \
  --generator DefaultLuceneDocumentGenerator --threads 16 --storePositions --storeDocvectors --storeRaw --fields title
du -sh "$OUT/index"

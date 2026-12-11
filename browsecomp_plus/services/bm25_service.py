"""BM25 keyword search for the keyword_search tool: Lucene (Pyserini 1.2.0) over the BrowseComp-Plus corpus, with
Lucene's classic query syntax.

    JAVA_HOME=<jdk21> python bm25_service.py --index bm25/index --corpus corpus.jsonl [--port 8320]

Index: bm25_index.sh. Ranking: BM25 with Pyserini's defaults k1 = 0.9, b = 0.4.
Query: org.apache.lucene.queryparser.classic.QueryParser on the field "contents" with the index's analyzer, default
operator OR. So: words (any, ranked by BM25), "phrases", "a b"~5, AND / OR / NOT, +must -mustnot, ( ), wild* te?t,
fuzzy~, title:word. A query that does not parse -> HTTP 400 {"error": "query syntax error: ..."} (the agent sees it).

POST /search {query, top_k}  -> [{doc_id, chunk_id, title, modality, text, score}], one entry per document, best first;
                                text = the title line and the 2,400-character window of the document with the most
                                query-word matches (the start of the document if nothing matches literally)
POST /doc    {doc_id}         -> {doc_id, modality, text}
GET  /health                  -> {"ok": true, "docs": N, ...}
Single-threaded on purpose: every Lucene call stays on the main thread (pyjnius); a search takes milliseconds.
"""
import argparse
import bisect
import json
import re
from http.server import BaseHTTPRequestHandler, HTTPServer

ap = argparse.ArgumentParser()
ap.add_argument("--index", required=True)
ap.add_argument("--corpus", required=True)
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--port", type=int, default=8320)
ap.add_argument("--k1", type=float, default=0.9)
ap.add_argument("--b", type=float, default=0.4)
a = ap.parse_args()

from pyserini.analysis import get_lucene_analyzer  # noqa: E402
from pyserini.pyclass import autoclass  # noqa: E402
from pyserini.search.lucene import LuceneSearcher  # noqa: E402

QueryParser = autoclass("org.apache.lucene.queryparser.classic.QueryParser")
searcher = LuceneSearcher(a.index)
searcher.set_bm25(a.k1, a.b)
ANALYZER = get_lucene_analyzer()          # Pyserini's default = the analyzer the index was built with
CLIP, STEP = 2400, 300
DOCS, TITLE = {}, {}
for line in open(a.corpus):
    d = json.loads(line)
    did = str(d.get("docid", d.get("id")))           # BrowseComp-Plus: docid; other collections: id
    DOCS[did] = d["text"]
    m = re.match(r"---\s*\ntitle:\s*(.*?)\n", d["text"])
    TITLE[did] = m.group(1).strip() if m else (d.get("title") or "")
OPS = {"and", "or", "not", "to"}


def query_words(q):
    """Literal words and phrases of a query, for picking the snippet window (not for ranking)."""
    phrases = [p.lower() for p in re.findall(r'"([^"]+)"', q)]
    rest = re.sub(r'"[^"]*"', " ", q)
    rest = re.sub(r"\b\w+:", " ", rest)                      # field prefixes (title:)
    words = [w.lower().rstrip("*?") for w in re.findall(r"[\w*?'-]+", rest)]
    words = [w for w in words if len(w) > 1 and w not in OPS and not w.startswith("-")]
    return phrases, words


def best_window(text, phrases, words):
    """The CLIP-character window with the most query matches: 3 per phrase occurrence, 2 per distinct word present,
    0.1 per word occurrence. Candidate windows start shortly before a match (documents reach 10 M characters)."""
    if len(text) <= CLIP:
        return text
    low = text.lower()
    terms = [(p, 3.0, True) for p in dict.fromkeys(phrases)] + [(w, 0.1, False) for w in dict.fromkeys(words)]
    pos = {}
    for t, _, _ in terms:
        pos[t] = [m.start() for _, m in zip(range(2000), re.finditer(re.escape(t), low))]
    cands = sorted({max(0, p - STEP) for ps in pos.values() for p in ps[:500]})
    best, best_s = 0, 0.0
    for s in cands[:3000]:
        e = s + CLIP
        sc = 0.0
        for t, wgt, is_phrase in terms:
            n = bisect.bisect_left(pos[t], e) - bisect.bisect_left(pos[t], s)
            if n:
                sc += 3.0 * n if is_phrase else 2.0 + wgt * n
        if sc > best_s:
            best, best_s = s, sc
    if best == 0:
        return text[:CLIP]
    start = text.rfind("\n", 0, best)
    start = best if start < best - 200 or start < 0 else start + 1
    return "… " + text[start:start + CLIP]


def search(q, k):
    q = str(q or "").strip()
    if not q:
        raise ValueError("query is empty")
    try:
        jq = QueryParser("contents", ANALYZER).parse(q)
    except Exception as e:  # noqa: BLE001   ParseException, TokenMgrError
        msg = str(e).split("\n")[0].replace("org.apache.lucene.queryparser.classic.ParseException: ", "")
        msg = re.sub(r"\s*org\.apache\.lucene\.\S+", "", msg.replace("JVM exception occurred: ", "")).strip().rstrip(".")
        raise ValueError(f"query syntax error: {msg[:300]}. Check quotes, brackets and operators (AND, OR, NOT in capitals)") from None
    try:
        hits = searcher.search(jq, k)
    except Exception as e:  # noqa: BLE001   e.g. too many wildcard expansions
        raise ValueError(f"query could not be run: {str(e).splitlines()[0][:300]}. Make wildcards more specific") from None
    phrases, words = query_words(q)
    out = []
    for h in hits:
        did = str(h.docid)
        text = DOCS.get(did, "")
        snip = best_window(text, phrases, words)
        title = TITLE.get(did, "")
        if title and not snip.lstrip("… ").startswith("---") and title not in snip[:300]:
            snip = f"title: {title}\n{snip}"
        out.append({"doc_id": did, "chunk_id": did, "title": did, "modality": "web", "text": snip, "score": round(float(h.score), 4)})
    return out


class H(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path.startswith("/health"):
            return self._send(200, {"ok": True, "docs": len(DOCS), "k1": a.k1, "b": a.b})
        self._send(404, {"error": "unknown path"})

    def do_POST(self):
        try:
            r = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            if self.path == "/search":
                k = max(1, min(60, int(r.get("top_k") or 5)))
                return self._send(200, search(r.get("query"), k))
            if self.path == "/doc":
                d = str(r.get("doc_id"))
                return self._send(200, {"doc_id": d, "modality": "web", "text": DOCS.get(d, "")})
            self._send(404, {"error": "unknown path"})
        except ValueError as e:
            self._send(400, {"error": str(e)})
        except Exception as e:  # noqa: BLE001
            self._send(500, {"error": f"{type(e).__name__}: {e}"})

    def log_message(self, *args):
        pass


print(f"bm25 service: {len(DOCS)} docs, k1 {a.k1} b {a.b}, port {a.port}", flush=True)
HTTPServer((a.host, a.port), H).serve_forever()

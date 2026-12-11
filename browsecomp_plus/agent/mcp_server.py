"""The MCP server of one agent job (stdio, one JSON-RPC message per line). OpenCode starts it from its config; the pi
driver (pi_agent.mjs) starts it as an MCP client. Standard library only.

    python mcp_server.py --setup rdr_rseed --question-file q.txt [--trace calls.jsonl]

The question is loaded at start: recursive_retrieve always searches for it. Service URLs come from the environment
(RDR_URL, QWEN_URL, BM25_URL, DOC_URL; see tools.py). Methods: initialize, tools/list, tools/call; notifications are
ignored. A failed tool call returns isError with the text "error: <message>", which the agent sees.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tools import SETUPS, InputError, Tools, Tracer, format_hits, tool_list  # noqa: E402


def call(T, name, args):
    """Run one tool call and return the text the model sees."""
    if name == "get_document":
        did = args.get("doc_id", args.get("document_id", args.get("id")))      # tolerated spellings
        if did is None:
            raise KeyError("doc_id")
        d = T.get_document(did)
        return f"doc_id: {d['doc_id']} | {d['modality']}\n{d['text']}"
    if name == "keyword_search":
        if args.get("query") is None:
            raise KeyError("query")
        return format_hits(T.keyword_search(args["query"], args.get("top_k", 5)))
    if name == "retrieve":
        if args.get("query") is None:
            raise KeyError("query")
        return format_hits(T.retrieve(args["query"], args.get("top_k", 5)))
    # recursive_retrieve: any argument other than hypothesis_doc_id and top_k is refused (the question is fixed)
    extra = {k: v for k, v in args.items() if k not in ("hypothesis_doc_id", "top_k") and v not in (None, "", [], {})}
    return format_hits(T.recursive_retrieve(args.get("hypothesis_doc_id"), args.get("top_k", 5), extra))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setup", required=True, choices=sorted(SETUPS))
    ap.add_argument("--question-file", required=True)
    ap.add_argument("--trace", help="append one JSON line per tool call here")
    a = ap.parse_args()
    tools = tool_list(a.setup)
    names = SETUPS[a.setup]["tools"]
    tr = Tracer(a.trace)
    with open(a.question_file) as f:
        T = Tools(a.setup, f.read(), tr)
    traced_inside = {"recursive_retrieve", "retrieve", "keyword_search"}       # these trace their own errors
    for line in sys.stdin:
        if not line.strip():
            continue
        req = json.loads(line)
        rid, method, params = req.get("id"), req.get("method"), req.get("params") or {}
        if method == "initialize":
            res = {"protocolVersion": params.get("protocolVersion", "2024-11-05"), "capabilities": {"tools": {}},
                   "serverInfo": {"name": "bcp-retrieval", "version": "1"}}
        elif method == "tools/list":
            res = {"tools": tools}
        elif method == "tools/call":
            name, args = params.get("name"), params.get("arguments") or {}
            try:
                if name not in names:
                    raise ValueError(f"unknown tool {name}")
                res = {"content": [{"type": "text", "text": call(T, name, args)}], "isError": False}
            except KeyError as e:
                res = {"content": [{"type": "text", "text": f"error: missing required argument {e} for {name}"}],
                       "isError": True}
                tr.write(str(name), args, [], error=f"missing required argument {e}", error_kind="input")
            except InputError as e:
                res = {"content": [{"type": "text", "text": f"error: {e}"}], "isError": True}
                if name not in traced_inside:
                    tr.write(str(name), args, [], error=str(e)[:500], error_kind="input")
            except Exception as e:  # noqa: BLE001
                res = {"content": [{"type": "text", "text": f"error: {e}"}], "isError": True}
                if name not in traced_inside or name not in names:
                    kind = "input" if str(e).startswith("unknown tool") else "service"
                    tr.write(str(name), args, [], error=f"{type(e).__name__}: {e}"[:500], error_kind=kind)
        elif rid is None:
            continue                                                          # a notification
        else:
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": rid,
                                         "error": {"code": -32601, "message": f"unknown method {method}"}}) + "\n")
            sys.stdout.flush()
            continue
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": rid, "result": res}) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()

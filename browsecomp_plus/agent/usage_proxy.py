"""OpenAI-compatible pass-through between the agents and the hosted model: holds the API key, logs the token usage of
every request, prices it, and enforces the per-question token cap. Standard library only.

    UPSTREAM_BASE_URL=https://<provider>/v1 LLM_API_KEY=... python usage_proxy.py --dir usage/ [--port 8600]
        [--job-tokens 3000000] [--total-usd 100] [--prices prices.json]

The agents use the base URL  http://127.0.0.1:8600/j/<run>/<job>/v1  (run.py fills in run and job), so every request
is counted for its question. The key stays in this process; agents send a dummy key.

  POST /j/<run>/<job>/v1/chat/completions   forwarded upstream, streaming or not; a streaming request gets
                                            stream_options.include_usage = true so the usage arrives
  GET  /health                              200 while under the total cap

A request is refused with HTTP 402 when its job has used --job-tokens tokens (input + output, summed over the job's
requests; the runs used 3,000,000) or when --total-usd is spent. A refused agent ends its run: the question then
counts as incomplete.

Log: <dir>/api/<run>/<job>.jsonl, one line per request: params (without messages and tools), status, latency, the
raw usage object, tokens {in, cached, out, reasoning} and usd. $ = list price per million tokens (PRICES, or
--prices {"model": {"in": .., "cached": .., "out": ..}}); "in" is the price of uncached input, output includes
reasoning.
"""
import argparse
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PRICES = {   # USD per million tokens, the list prices used for the reported $: uncached input, cached input, output
    "deepseek-v4-1-flash-1017": {"in": 0.14, "cached": 0.0028, "out": 0.28},
    "glm-5-3-flash": {"in": 0.15, "cached": 0.03, "out": 0.50},
}


def log(msg):
    print(f"{time.strftime('%F %T')} {msg}", flush=True)


def tokens(usage):
    """Token counts from an OpenAI-style usage object (DeepSeek's prompt_cache_hit_tokens accepted too)."""
    u = usage or {}
    pin = int(u.get("prompt_tokens") or 0)
    cached = int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or u.get("prompt_cache_hit_tokens") or 0)
    out = int(u.get("completion_tokens") or 0)
    reas = int((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or u.get("reasoning_tokens") or 0)
    if reas > out:                 # completion_tokens without the reasoning (not OpenAI's convention): count both
        out += reas
    return {"in": pin, "cached": min(cached, pin), "out": out, "reasoning": reas}


class Proxy:
    def __init__(self, a):
        self.upstream = os.environ["UPSTREAM_BASE_URL"].rstrip("/")
        self.key = os.environ.get("LLM_API_KEY", "")
        self.dir = Path(a.dir)
        (self.dir / "api").mkdir(parents=True, exist_ok=True)
        self.prices = {**PRICES, **(json.load(open(a.prices)) if a.prices else {})}
        self.job_tokens, self.total_usd = a.job_tokens, a.total_usd
        self.lock = threading.Lock()
        self.total, self.job_tok = 0.0, {}
        for f in (self.dir / "api").glob("*/*.jsonl"):           # a restart keeps the counts
            for line in f.read_text().splitlines():
                r = json.loads(line)
                self.total += r["usd"]
                k = (f.parent.name, f.stem)
                self.job_tok[k] = self.job_tok.get(k, 0) + r["tokens"]["in"] + r["tokens"]["out"]

    def usd(self, model, t):
        p = self.prices.get(model) or max(self.prices.values(), key=lambda x: x["out"])     # unknown: dearest
        return ((t["in"] - t["cached"]) * p["in"] + t["cached"] * p["cached"] + t["out"] * p["out"]) / 1e6

    def over(self, run=None, job=None):
        if self.total_usd is not None and self.total >= self.total_usd:
            return f"total cap ${self.total_usd:.2f} reached"
        if job is not None and self.job_tok.get((run, job), 0) >= self.job_tokens:
            return f"job cap of {self.job_tokens:,} tokens reached for {job}"
        return None

    def record(self, run, job, body, t0, status, usage=None, chars=0, error=None):
        t = tokens(usage)
        extra = {}
        if usage is None and status == 200:          # stream broke before the usage chunk: estimate, so caps still count
            t = {"in": chars // 3, "cached": 0, "out": 0, "reasoning": 0}
            extra["usage_estimated"] = True
        cost = self.usd(body.get("model"), t)
        rec = {"t": round(t0, 3), "run": run, "job": job, "model": body.get("model"),
               "params": {k: v for k, v in body.items() if k not in ("messages", "tools")}, "status": status,
               "lat": round(time.time() - t0, 2), "usage": usage, "tokens": t, "usd": round(cost, 6), **extra,
               **({"error": error} if error else {})}
        with self.lock:
            self.total += cost
            self.job_tok[(run, job)] = self.job_tok.get((run, job), 0) + t["in"] + t["out"]
            path = self.dir / "api" / run / f"{job}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")


P = None


def split(path):
    """/j/<run>/<job>/v1/<rest> -> (run, job, rest)."""
    p = path.split("?")[0].strip("/").split("/")
    if len(p) >= 4 and p[0] == "j" and p[3] == "v1":
        return p[1], p[2], "/".join(p[4:])
    return None, None, "/".join(p)


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        if self.path.strip("/").startswith("health"):
            why = P.over()
            return self._json(503 if why else 200, {"ok": not why, "reason": why, "total_usd": round(P.total, 4)})
        self._json(404, {"error": {"message": f"usage proxy: no GET {self.path}"}})

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        run, job, rest = split(self.path)
        if rest != "chat/completions" or run is None:
            return self._json(404, {"error": {"message": "usage proxy: only /j/<run>/<job>/v1/chat/completions"}})
        try:
            body = json.loads(raw)
        except json.JSONDecodeError:
            return self._json(400, {"error": {"message": "usage proxy: body is not JSON"}})
        why = P.over(run, job)
        if why:
            log(f"REFUSED {run}/{job}: {why}")
            return self._json(402, {"error": {"message": f"usage proxy: {why}", "type": "budget_exceeded"}})
        stream = bool(body.get("stream"))
        if stream:
            body["stream_options"] = {**(body.get("stream_options") or {}), "include_usage": True}
        t0, chars = time.time(), len(raw)
        req = urllib.request.Request(P.upstream + "/chat/completions", data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json", "Authorization": "Bearer " + P.key,
                                              "Accept": "text/event-stream" if stream else "application/json"})
        try:
            resp = urllib.request.urlopen(req, timeout=900)
        except urllib.error.HTTPError as e:
            err = e.read()
            self.send_response(e.code)
            self.send_header("Content-Type", e.headers.get("Content-Type", "application/json"))
            self.send_header("Content-Length", str(len(err)))
            self.end_headers()
            try:
                self.wfile.write(err)
            except (BrokenPipeError, ConnectionResetError):
                pass
            return P.record(run, job, body, t0, e.code, error=err.decode("utf-8", "replace")[:2000])
        except Exception as e:  # noqa: BLE001
            self._json(502, {"error": {"message": f"usage proxy: upstream unreachable: {type(e).__name__}"}})
            return P.record(run, job, body, t0, 502, error=f"{type(e).__name__}: {e}"[:2000])
        with resp:
            if not stream:
                data = resp.read()
                self.send_response(resp.status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                try:
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError):
                    pass
                try:
                    usage = json.loads(data).get("usage")
                except json.JSONDecodeError:
                    usage = None
                return P.record(run, job, body, t0, resp.status, usage=usage, chars=chars)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            usage, client, error = None, True, None
            while True:
                try:
                    line = resp.readline()
                except Exception as e:  # noqa: BLE001
                    error = f"upstream stream broke: {type(e).__name__}: {e}"
                    break
                if not line:
                    break
                s = line.decode("utf-8", "replace").strip()
                if s.startswith("data:") and s[5:].strip() != "[DONE]":
                    try:
                        usage = json.loads(s[5:]).get("usage") or usage
                    except json.JSONDecodeError:
                        pass
                if client:
                    try:
                        self.wfile.write(b"%x\r\n%s\r\n" % (len(line), line))
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        client = False                       # keep reading: the usage chunk comes last
            if client:
                try:
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass
            P.record(run, job, body, t0, 200, usage=usage, chars=chars, error=error)

    def log_message(self, *a):
        pass


def main():
    global P
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--port", type=int, default=8600)
    ap.add_argument("--job-tokens", type=int, default=3_000_000)
    ap.add_argument("--total-usd", type=float)
    ap.add_argument("--prices", help="JSON file {model: {in, cached, out}} (USD per million tokens)")
    a = ap.parse_args()
    if not os.environ.get("UPSTREAM_BASE_URL"):
        sys.exit("set UPSTREAM_BASE_URL (and LLM_API_KEY)")
    P = Proxy(a)
    log(f"usage proxy on 127.0.0.1:{a.port}; logged so far ${P.total:.4f}; job cap {a.job_tokens:,} tokens")
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), H)
    srv.daemon_threads = True
    srv.serve_forever()


if __name__ == "__main__":
    main()

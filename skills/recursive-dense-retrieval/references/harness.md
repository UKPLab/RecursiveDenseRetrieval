# Connecting RDR to a harness

All examples serve an index built with `python scripts/rdr_tools.py index corpus.jsonl /abs/path/rdr_index`.
Use absolute paths. Loading RDR-8B takes about a minute before the server answers its first request, so raise the
client's MCP startup timeout where it has one. Option names change between client versions: check your client's
MCP documentation if one is rejected.

## Over MCP, local process (stdio)

**Claude Code**

```bash
claude mcp add rdr -- python /abs/path/scripts/rdr_tools.py serve /abs/path/rdr_index
MCP_TIMEOUT=180000 claude        # startup timeout in ms
```

**Codex** (`~/.codex/config.toml`)

```toml
[mcp_servers.rdr]
command = "python"
args = ["/abs/path/scripts/rdr_tools.py", "serve", "/abs/path/rdr_index"]
startup_timeout_sec = 180
```

**OpenCode** (`opencode.json`)

```json
{
  "$schema": "https://opencode.ai/config.json",
  "mcp": {
    "rdr": {
      "type": "local",
      "enabled": true,
      "command": ["python", "/abs/path/scripts/rdr_tools.py", "serve", "/abs/path/rdr_index"]
    }
  }
}
```

**Cursor** (`.cursor/mcp.json`)

```json
{ "mcpServers": { "rdr": { "command": "python",
  "args": ["/abs/path/scripts/rdr_tools.py", "serve", "/abs/path/rdr_index"] } } }
```

## Over MCP, one shared GPU server (streamable HTTP)

Start the server once on the GPU machine. Bind to `0.0.0.0` only on a trusted network; the server has no
authentication.

```bash
python scripts/rdr_tools.py serve /abs/path/rdr_index --http 8765 --host 0.0.0.0
```

Then point the clients at `http://gpu-host:8765/mcp`:

- Claude Code: `claude mcp add --transport http rdr http://gpu-host:8765/mcp`
- Codex: `[mcp_servers.rdr]` with `url = "http://gpu-host:8765/mcp"`
- OpenCode: `"rdr": {"type": "remote", "url": "http://gpu-host:8765/mcp", "enabled": true}`
- Cursor: `"rdr": {"url": "http://gpu-host:8765/mcp"}`

## As function tools (no MCP)

```python
import sys; sys.path.insert(0, "/abs/path/scripts")
from rdr_tools import RDRTools, TOOLS

rdr = RDRTools("/abs/path/rdr_index", device="cuda:0")
rdr.recursive_search("the complete question", top_k=20)   # list of {"doc_id", "title", "score", "text"}
rdr.search("short query")
rdr.get_document("doc-42")                                # {"id", "title", "text"}
```

- **Pydantic AI**: `Agent(model, tools=[rdr.recursive_search, rdr.search, rdr.get_document])`. The docstrings
  are the tool descriptions.
- **Your own tool loop** (OpenAI- or Anthropic-style tool calling): `TOOLS` holds the three tools as
  `{"name", "description", "parameters"}` with JSON-schema parameters. Rename `parameters` to `input_schema`
  for the Anthropic API. Then dispatch each tool call to the method of the same name.

## System-prompt line

Agents follow a system-prompt rule more reliably than a tool description:

> For questions about the document collection, first call `recursive_search` once with the user's complete
> question, verbatim, top_k=20. Read promising hits with `get_document`. Ask a new complete question only if a
> link is still missing.

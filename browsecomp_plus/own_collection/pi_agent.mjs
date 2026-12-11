// One BrowseComp-Plus job with the pi coding agent (@earendil-works/pi-coding-agent 1.4.0) as the agent.
//   node pi_agent.mjs <spec.json>          (spec written by run.py)
//
// pi has no MCP client, so this file is one: it starts mcp_server.py (spec.mcp_command), takes the tool names,
// descriptions and input schemas from its tools/list, and runs every tool call through its tools/call. The model gets
// the same tools, tool texts and errors as in the OpenCode runs. Only these tools are active (no read/grep/find/ls/bash).
// Model: an OpenAI-compatible endpoint (spec.base_url); max_tokens spec.max_tokens; no sampling parameters and no
// thinking parameter, so the endpoint's defaults apply (for DeepSeek V4.1 Flash: reasoning on).
// API key: the environment variable LLM_API_KEY (default "none", e.g. behind usage_proxy.py, which holds the real key).
// pi reads it from the job's models.json, so with a real key that file holds it: run behind the proxy to avoid that.
// Limits: after spec.wall_s seconds session.abort(); run.py kills the process 3 min later at the latest.
// Writes spec.out: answer, tool counts, turns, stop reason, the first request's parameters, all messages.
import { spawn } from "node:child_process";
import { mkdirSync, readFileSync, realpathSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { createInterface } from "node:readline";
import { Type } from "typebox";
import { createAgentSession, DefaultResourceLoader, ModelRuntime, SessionManager, SettingsManager } from "@earendil-works/pi-coding-agent";

const S = JSON.parse(readFileSync(process.argv[2], "utf8"));
const CWD = realpathSync(S.cwd);
const T0 = Date.now();

// ---- MCP client: one JSON-RPC message per line over the server's stdin/stdout
const mcp = spawn(S.mcp_command[0], S.mcp_command.slice(1), { stdio: ["pipe", "pipe", "inherit"] });
const waiting = new Map();
let nextId = 1;
createInterface({ input: mcp.stdout }).on("line", (line) => {
  if (!line.trim()) return;
  const msg = JSON.parse(line);
  const w = waiting.get(msg.id);
  if (!w) return;
  waiting.delete(msg.id);
  if (msg.error) w.reject(new Error(msg.error.message)); else w.resolve(msg.result);
});
mcp.on("exit", (code) => { for (const w of waiting.values()) w.reject(new Error(`MCP server exited (${code})`)); waiting.clear(); });
const rpc = (method, params) => new Promise((resolve, reject) => {
  const id = nextId++;
  waiting.set(id, { resolve, reject });
  mcp.stdin.write(JSON.stringify({ jsonrpc: "2.0", id, method, params }) + "\n");
});
await rpc("initialize", { protocolVersion: "2024-11-05", capabilities: {}, clientInfo: { name: "bcp-pi", version: "1" } });
mcp.stdin.write(JSON.stringify({ jsonrpc: "2.0", method: "notifications/initialized" }) + "\n");
const { tools: mcpTools } = await rpc("tools/list", {});

// JSON schema of a tool (flat: string / integer / number properties) -> TypeBox, which pi requires
const toTypebox = (schema) => {
  const props = {};
  const required = new Set(schema.required || []);
  for (const [name, p] of Object.entries(schema.properties || {})) {
    const opts = {};
    if (p.description !== undefined) opts.description = p.description;
    if (p.default !== undefined) opts.default = p.default;
    const t = p.type === "integer" ? Type.Integer(opts) : p.type === "number" ? Type.Number(opts) : Type.String(opts);
    props[name] = required.has(name) ? t : Type.Optional(t);
  }
  return Type.Object(props);
};
const customTools = mcpTools.map((t) => ({
  name: t.name, label: t.name, description: t.description, parameters: toTypebox(t.inputSchema),
  execute: async (_id, args) => {
    const res = await rpc("tools/call", { name: t.name, arguments: args ?? {} });
    const text = (res.content || []).filter((c) => c.type === "text").map((c) => c.text).join("\n");
    if (res.isError) throw new Error(text);           // pi shows it to the model as a failed tool call
    return { content: [{ type: "text", text }], details: {} };
  },
}));

// ---- the first request as sent (parameters and tools, without messages), for checking
const rec = { first_request: null };
const capture = (pi) => { pi.on("before_provider_request", (e) => { if (!rec.first_request) rec.first_request = e.payload; }); };

// ---- model, session
mkdirSync(S.agent_dir, { recursive: true });
writeFileSync(join(S.agent_dir, "models.json"), JSON.stringify({
  providers: { endpoint: {
    baseUrl: S.base_url, api: "openai-completions", apiKey: process.env.LLM_API_KEY || "none",
    compat: { supportsDeveloperRole: false, supportsStore: false, supportsReasoningEffort: false, supportsStrictMode: false,
              maxTokensField: "max_tokens" },
    models: [{ id: S.model, name: S.model, reasoning: false, input: ["text"], contextWindow: S.window, maxTokens: S.max_tokens }],
  } },
}, null, 1));
const modelRuntime = await ModelRuntime.create({ modelsPath: join(S.agent_dir, "models.json"), authPath: join(S.agent_dir, "auth.json") });
const model = modelRuntime.getModel("endpoint", S.model);
if (!model) throw new Error("model not found in models.json");
const resourceLoader = new DefaultResourceLoader({ cwd: CWD, agentDir: S.agent_dir, extensionFactories: [capture],
  noExtensions: true, noSkills: true, noPromptTemplates: true, noThemes: true, noContextFiles: true });
await resourceLoader.reload();
const { session } = await createAgentSession({
  cwd: CWD, agentDir: S.agent_dir, model, thinkingLevel: "off", modelRuntime, resourceLoader, customTools,
  tools: customTools.map((t) => t.name),
  sessionManager: SessionManager.inMemory(CWD),
  settingsManager: SettingsManager.inMemory({ compaction: { enabled: true, reserveTokens: S.compaction_reserve },
                                              retry: { enabled: true, maxRetries: 2 } }),
});

let turns = 0, toolCalls = 0, toolErrors = 0, stop = null;
const byTool = {};
const events = [];
session.subscribe((ev) => {
  if (ev.type === "turn_end") turns++;
  if (ev.type === "tool_execution_end") {
    toolCalls++;
    byTool[ev.toolName] = (byTool[ev.toolName] || 0) + 1;
    if (ev.isError) toolErrors++;
  }
  if (["turn_end", "tool_execution_end", "compaction_end", "auto_retry_end", "agent_end"].includes(ev.type))
    events.push({ t: Date.now(), type: ev.type, tool: ev.toolName, isError: ev.isError });
});
const timer = setTimeout(() => { if (!stop) { stop = "wall"; session.abort(); } }, S.wall_s * 1000);
let error = null;
try { await session.prompt(S.prompt); }
catch (err) { error = String(err?.stack || err).slice(0, 2000); }
clearTimeout(timer);
mcp.stdin.end();
mcp.kill();

let maxIn = 0;
const msgs = session.messages;
for (const m of msgs) {
  const u = m?.usage;
  if (u && typeof u.input === "number") maxIn = Math.max(maxIn, u.input + (u.cacheRead || 0));
}
const last = [...msgs].reverse().find((m) => m.role === "assistant");
writeFileSync(S.out, JSON.stringify({
  harness: "pi", version: "1.4.0", setup: S.setup, job_id: S.job_id, model: `${model.provider}/${model.id}`,
  stop: stop || (error ? "error" : "done"), error, turns, tool_calls: toolCalls, tool_errors: toolErrors, by_tool: byTool,
  max_input_tokens: maxIn, last_stop_reason: last?.stopReason, last_error: last?.errorMessage,
  elapsed_s: (Date.now() - T0) / 1000, answer: session.getLastAssistantText() || "", system_prompt: session.systemPrompt,
  active_tools: session.getActiveToolNames(), mcp_tools: mcpTools,
  first_request: rec.first_request ? { ...rec.first_request, messages: undefined } : null, events, messages: msgs,
}));
session.dispose();
process.exit(0);

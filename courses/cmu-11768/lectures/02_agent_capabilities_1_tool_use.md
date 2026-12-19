---
course_id: "cmu-11768"
item_id: "L02"
title: "Agent Capabilities 1: Tool Use"
date: "Thu, Aug 27"
video_url: "https://www.youtube.com/watch?v=jXChFB4JSyw&list=PLSN0qpDfUvTM&index=2"
slides_url: "https://www.cmu-agents.com/slides/lecture-02-tool-use.pdf"
tags: [tool-use, constrained-decoding, codeact, mcp, parallel-tool-calling, agent-evaluation]
---

# L02: Agent Capabilities 1: Tool Use

## Executive Summary
Language models are fundamentally next-token predictors with frozen parameters, which prevents them from accessing live information, private user state, or deterministic execution environments on their own. Tool use solves this by exposing external computer programs through typed schemas and execution harnesses, turning token predictions into real-world actions and turning static chat models into agents. Building reliable tool-using systems requires coordinating the full stack: model-specific serialization formats, grammar-constrained decoding (such as pushdown automata in XGrammar) to guarantee syntactic validity, secure credential brokering (such as MCP vs. direct REST), parallel execution orchestration, and multi-dimensional evaluation of both accuracy and provider-level operational failure rates.

## Core Concepts, Diagrams & Architecture

### 1. Definition & Taxonomy of Tool Use
A **tool** is an interface through which a language model invokes an external computer program—the model proposes a call, and external software decides whether and how to execute it [00:27](https://youtu.be/jXChFB4JSyw?t=27). Tools provide two primary benefits [01:09](https://youtu.be/jXChFB4JSyw?t=69):
* **Extend:** Grant access to information or actions outside the model's frozen parameters (e.g., `get_time()`, web search for current information, account APIs for private state, or browsers/APIs to mutate external environments) [01:27](https://youtu.be/jXChFB4JSyw?t=87), [02:54](https://youtu.be/jXChFB4JSyw?t=174).
* **Facilitate:** Offload operations the model *could* theoretically perform via reasoning, but which external software executes faster and more reliably (e.g., multiplying seven-digit numbers with a calculator or running Python) [01:47](https://youtu.be/jXChFB4JSyw?t=107), [02:26](https://youtu.be/jXChFB4JSyw?t=146).

Typical tool categories include:
1. **Textual Responses (`finish(text)`):** Implemented either as an explicit harness control action (`finish(...)`) or by ending the loop when the model emits no tool call [06:19](https://youtu.be/jXChFB4JSyw?t=379), [06:46](https://youtu.be/jXChFB4JSyw?t=406).
2. **Web Search (`search_web(query)`):** Retrieval-augmented generation (RAG) integrated as a standard agentic tool to pull fresh evidence [07:23](https://youtu.be/jXChFB4JSyw?t=443), [07:56](https://youtu.be/jXChFB4JSyw?t=476).
3. **Code Execution (`execute_code(code)`):** Running programs in an isolated environment for exact computation [08:29](https://youtu.be/jXChFB4JSyw?t=509).
4. **Image Generation (`generate_image(query)`):** Interfacing with generative media models, where the LLM often expands the user's prompt into a detailed query [08:45](https://youtu.be/jXChFB4JSyw?t=525), [09:25](https://youtu.be/jXChFB4JSyw?t=565).
5. **Custom Functions (`create_grocery_cart(items)`):** Exposing application-specific capabilities via typed calls [09:53](https://youtu.be/jXChFB4JSyw?t=593).

### 2. Programmatic Tool Calling (Code as a Meta-Tool)
Instead of invoking one typed JSON/text API per turn, **programmatic tool calling** treats executable code as a high-power meta-tool [10:55](https://youtu.be/jXChFB4JSyw?t=655):
* **Expressiveness:** Code represents a tree of function calls with loops, variables, built-in operations, external libraries (e.g., `pandas`), and custom utility functions in a single action [11:35](https://youtu.be/jXChFB4JSyw?t=695), [11:56](https://youtu.be/jXChFB4JSyw?t=716).
* **Empirical Gains (CodeAct):** Compared to JSON or text actions, using Code as Action achieves the highest success rate (best on 8/8 displayed models; 12/17 across all evaluated models) and requires the fewest interaction turns (fewest on 7/8 displayed; 12/17 overall) [13:51](https://youtu.be/jXChFB4JSyw?t=831).
* **Trade-offs:** Code's broad action space makes it harder to constrain and validate than narrow typed functions, and introduces higher operational risk—infinite loops, compromised third-party libraries (supply-chain attacks), and unbounded file/network/CPU/memory impact—requiring strict sandboxing, resource limits, permissions, and audit logs [14:20](https://youtu.be/jXChFB4JSyw?t=860), [14:49](https://youtu.be/jXChFB4JSyw?t=889), [15:09](https://youtu.be/jXChFB4JSyw?t=909), [15:48](https://youtu.be/jXChFB4JSyw?t=948).

### 3. Mechanics: Schemas, Serialization & Harness Dispatch
Tool calls are emitted as tokens alongside optional user-facing text and internal thinking tokens [16:28](https://youtu.be/jXChFB4JSyw?t=988), [17:45](https://youtu.be/jXChFB4JSyw?t=1065). Special tool-calling tokens are typically introduced during **mid-training** (and refined via RL) rather than initial internet pre-training [18:36](https://youtu.be/jXChFB4JSyw?t=1116).

* **Model-Specific Protocols:** Although the harness passes a standardized JSON Schema (`name`, `parameters`, `required`) via `tools=[...]` [20:11](https://youtu.be/jXChFB4JSyw?t=1211), each model family serializes and emits calls differently (e.g., Qwen `<tool_call><function=...>`, Mistral `[TOOL_CALLS] [...]`, DeepSeek `<｜DSML｜function_calls>`) [21:13](https://youtu.be/jXChFB4JSyw?t=1273). Fine-tuning or parsing must match the model's exact chat template (`apply_chat_template`) [22:41](https://youtu.be/jXChFB4JSyw?t=1361).
* **Harness Lifecycle:**

```
(1) Register at initialization:
    Tool spec (e.g., BashTool) ──▶ resolve_tool(spec, state) ──▶ tools_map[name] (schema, Action, executor)

(2) Dispatch each model call:
    Parse {name, args} ──▶ Lookup tools_map[name] ──▶ Validate action_from_arguments(args)
                                                               │
    Return ObservationEvent(call_id) ◀── Execute executor(action)
```

* **Call ID Matching:** Every tool call is assigned a unique `call_id` so the harness can match `ObservationEvent` results back to the corresponding call (critical for parallel execution) [25:29](https://youtu.be/jXChFB4JSyw?t=1529). Providers such as Anthropic will reject the conversation history as invalid if an assistant tool call lacks a matching tool-result message (e.g., after a crash mid-execution) [26:04](https://youtu.be/jXChFB4JSyw?t=1564).

### 4. Constrained Decoding & XGrammar
Unconstrained LLMs frequently emit malformed tool calls (e.g., a missing closing `}`) [27:21](https://youtu.be/jXChFB4JSyw?t=1641). JSON Schema enforces four structural layers—**Syntax** (valid JSON), **Shape** (required fields), **Types** (e.g., `string`), and **Values** (e.g., `enum: ["C", "F"]`) [27:56](https://youtu.be/jXChFB4JSyw?t=1676)—though it cannot guarantee semantic truth, permissions, or task success [56:13](https://youtu.be/jXChFB4JSyw?t=3373).

* **From Regex/FSA to CFG/PDA:** Regular expressions correspond to regular grammars and are parsed by Finite State Automata (FSA) [29:44](https://youtu.be/jXChFB4JSyw?t=1784). JSON Schema allows arbitrary nesting and therefore requires a **Context-Free Grammar (CFG)** parsed by a **Pushdown Automaton (PDA)**, which pairs finite control state with stack memory to track nested `{` / `[` rules [30:47](https://youtu.be/jXChFB4JSyw?t=1847), [31:56](https://youtu.be/jXChFB4JSyw?t=1916).
* **Byte-Level Checking:** Because a single LLM token (e.g., `"F"}` $\rightarrow$ `22 46 22 7D`) can span multiple grammar terminals or end partway through one, grammar validation operates at the **byte level** [33:36](https://youtu.be/jXChFB4JSyw?t=2016).
* **Logit Masking:** At each decoding step, invalid next tokens are masked to $-\infty$ before softmax renormalization [32:52](https://youtu.be/jXChFB4JSyw?t=1972):
  $$\tilde{z}_v = \begin{cases} z_v & \text{if } v \text{ is valid under current PDA stacks} \\ -\infty & \text{otherwise} \end{cases}, \quad p(v) = \text{softmax}(\tilde{z})_v$$
* **XGrammar Optimization:** Checking the entire vocabulary at runtime is slow; XGrammar precomputes an **Adaptive Token Mask Cache** per PDA node separating context-independent tokens (known accepted/rejected, majority of vocabulary) from context-dependent tokens (checked at runtime against persistent execution stacks), overlapping CPU mask generation with GPU inference [32:38](https://youtu.be/jXChFB4JSyw?t=1958), [33:36](https://youtu.be/jXChFB4JSyw?t=2016).
* **Edge Case:** Even with constrained decoding, hitting the `max_tokens` limit mid-generation truncates the output before the PDA reaches an accepting state, producing incomplete JSON [34:27](https://youtu.be/jXChFB4JSyw?t=2067), [35:02](https://youtu.be/jXChFB4JSyw?t=2102).

### 5. Interfaces: Direct REST APIs vs. MCP
In-process Python functions share memory with the caller but are not remotely callable [36:03](https://youtu.be/jXChFB4JSyw?t=2163). Wrapping them with FastAPI exposes HTTP endpoints and automatically generates OpenAPI + JSON Schema specs [36:52](https://youtu.be/jXChFB4JSyw?t=2212), [37:51](https://youtu.be/jXChFB4JSyw?t=2271), which coding agents can invoke directly via `curl` [38:26](https://youtu.be/jXChFB4JSyw?t=2306).

**Model Context Protocol (MCP)** provides an alternative standardized host–client–server interface (via local `stdio` or remote `HTTP`, easily wrapped from OpenAPI using `FastMCP`) [39:11](https://youtu.be/jXChFB4JSyw?t=2351), [40:53](https://youtu.be/jXChFB4JSyw?t=2453), [43:26](https://youtu.be/jXChFB4JSyw?t=2606):

| Dimension | OpenAPI / HTTP API | MCP |
| :--- | :--- | :--- |
| **Shared** | Names, descriptions, and JSON Schema for inputs [42:58](https://youtu.be/jXChFB4JSyw?t=2578) | Names, descriptions, and JSON Schema for inputs [42:58](https://youtu.be/jXChFB4JSyw?t=2578) |
| **Discovery** | Fetch an OpenAPI document [43:11](https://youtu.be/jXChFB4JSyw?t=2591) | Call `tools/list` at runtime [43:16](https://youtu.be/jXChFB4JSyw?t=2596) |
| **Invocation** | HTTP verb + path + parameters [43:26](https://youtu.be/jXChFB4JSyw?t=2606) | `tools/call` over an MCP transport [43:27](https://youtu.be/jXChFB4JSyw?t=2607) |
| **Authentication** | Client authenticates directly to the API [38:26](https://youtu.be/jXChFB4JSyw?t=2306) | Client authenticates to MCP (`MCP_API_KEY`); upstream auth (`UPSTREAM_API_KEY`) is brokered separately [41:25](https://youtu.be/jXChFB4JSyw?t=2485), [41:43](https://youtu.be/jXChFB4JSyw?t=2503) |
| **Scope** | Describes HTTP operations | Also supports resources, prompts, and extensions [43:46](https://youtu.be/jXChFB4JSyw?t=2626) |

* **Credential Brokering:** With direct `curl` calls, the agent's shell has access to `$WEATHER_API_KEY` or GitHub tokens and could accidentally leak them [38:26](https://youtu.be/jXChFB4JSyw?t=2306), [42:14](https://youtu.be/jXChFB4JSyw?t=2534). MCP isolates the upstream secret inside the MCP server so the agent only holds a scoped MCP credential [41:43](https://youtu.be/jXChFB4JSyw?t=2503).

### 6. Parallel Tool Calling & Latency Economics
Executing independent calls serially incurs repeated LLM generation rounds plus sequential tool latency (e.g., $4 \times 0.8\text{s} + 1.2\text{s} + 0.9\text{s} + 1.1\text{s} \approx 6.4\text{s}$) [45:20](https://youtu.be/jXChFB4JSyw?t=2720). When calls have no data dependencies (e.g., checking weather, calendar, and flight status), the model can emit multiple tool-call blocks in one turn and the harness executes them concurrently (e.g., via `asyncio.gather(..., return_exceptions=True)`), reducing latency to two generation phases plus the slowest tool ($2 \times 0.8\text{s} + \max(1.2, 0.9, 1.1)\text{s} \approx 2.8\text{s}$) [45:47](https://youtu.be/jXChFB4JSyw?t=2747), [46:42](https://youtu.be/jXChFB4JSyw?t=2802).
* **The Cost Paradox:** More expensive models trained with RL brevity penalties often execute more parallel tool calls and solve tasks in fewer turns, making them *cheaper per task* than weaker models [47:15](https://youtu.be/jXChFB4JSyw?t=2835), [48:27](https://youtu.be/jXChFB4JSyw?t=2907).

### 7. Evaluating Tool Use & Operational Failures
Tool-use evaluation (e.g., **Berkeley Function Calling Leaderboard (BFCL)** across single-turn, multi-turn, agentic, hallucination, and format sensitivity) spans four stack levels [49:24](https://youtu.be/jXChFB4JSyw?t=2964), [50:09](https://youtu.be/jXChFB4JSyw?t=3009):
1. **Selection:** Right tool? (Precision/recall)
2. **Arguments:** Right values? (AST/schema match)
3. **Trajectory:** Right order? (Sequence success)
4. **Task:** Goal achieved? (End-to-end execution success)

Production evaluation must also measure **Efficiency** (latency, calls, tokens, cost), **Reliability** (timeouts, retries, partial failure), and **Safety** (policy, permissions, side effects) [50:52](https://youtu.be/jXChFB4JSyw?t=3052). Even for the *exact same model weights*, OpenRouter analytics show tool-call error rates varying from **0.01% to 15.1%** across inference providers due to aggressive quantization (e.g., FP4 vs. FP8), lossy speculative decoding, missing grammar-constrained decoding (vLLM/SGLang vs. custom engines), and provider downtime [51:37](https://youtu.be/jXChFB4JSyw?t=3097), [52:56](https://youtu.be/jXChFB4JSyw?t=3176), [53:40](https://youtu.be/jXChFB4JSyw?t=3220), [54:50](https://youtu.be/jXChFB4JSyw?t=3290), [55:33](https://youtu.be/jXChFB4JSyw?t=3333).

## Data Science & Engineering Takeaways
* **When to use programmatic tool calling (CodeAct) vs. typed JSON schemas:** Use code actions for multi-step data manipulation, loops, or library composition (e.g., `pandas`) where sequential JSON calls would burn turns [11:56](https://youtu.be/jXChFB4JSyw?t=716), [13:51](https://youtu.be/jXChFB4JSyw?t=831). Use narrow typed JSON schemas with constrained decoding when actions must be strictly validated and constrained [15:27](https://youtu.be/jXChFB4JSyw?t=927), [34:09](https://youtu.be/jXChFB4JSyw?t=2049).
* **When to use MCP vs. direct REST/`curl`:** Use MCP when an agent needs credential brokering (isolating upstream secrets like GitHub tokens from the agent's shell) or standardized `tools/list` runtime discovery across multiple hosts [41:25](https://youtu.be/jXChFB4JSyw?t=2485), [43:11](https://youtu.be/jXChFB4JSyw?t=2591). Direct REST/`curl` is simpler when the agent already has a safe, appropriately scoped credential [38:26](https://youtu.be/jXChFB4JSyw?t=2306).
* **When NOT to parallelize tool calls:** Never parallelize dependent steps (e.g., `find_customer_id` $\rightarrow$ `fetch_orders` $\rightarrow$ `refund_order`); only parallelize independent, safely concurrent calls and always preserve `call_id` mappings [46:07](https://youtu.be/jXChFB4JSyw?t=2767), [46:42](https://youtu.be/jXChFB4JSyw?t=2802).
* **Critical Failure Modes & Gotchas:**
  * *Orphaned `call_id`s:* Crashing between emitting a tool call and writing the tool result corrupts history for strict APIs like Anthropic [26:04](https://youtu.be/jXChFB4JSyw?t=1564).
  * *Template mismatch:* Parsing or fine-tuning with the wrong model-specific tool tags breaks call extraction [21:54](https://youtu.be/jXChFB4JSyw?t=1314), [22:41](https://youtu.be/jXChFB4JSyw?t=1361).
  * *Token-limit truncation:* Constrained decoding cannot prevent malformed JSON if generation hits `max_tokens` before reaching an accepting PDA state [35:02](https://youtu.be/jXChFB4JSyw?t=2102).
  * *Provider-induced regressions:* FP4 quantization or unimplemented grammar masking at an inference provider can spike tool-call error rates above 15% [52:24](https://youtu.be/jXChFB4JSyw?t=3144), [53:09](https://youtu.be/jXChFB4JSyw?t=3189).
* **Evaluation Criteria:** Evaluate across all four stack levels (selection, arguments, trajectory, end-to-end task success) alongside per-task token/latency cost, retry behavior under timeouts, and provider-specific error rates [50:09](https://youtu.be/jXChFB4JSyw?t=3009), [50:52](https://youtu.be/jXChFB4JSyw?t=3052), [51:37](https://youtu.be/jXChFB4JSyw?t=3097).

## Key Readings & References
* [What Are Tools Anyway?](https://arxiv.org/abs/2403.15452) — Survey framing how tools both *extend* LLM capabilities beyond frozen parameters and *facilitate* reliable/fast execution [01:09](https://youtu.be/jXChFB4JSyw?t=69).
* [CodeAct](https://arxiv.org/abs/2402.01030) — Shows that using executable Python code as the action medium outperforms JSON/text actions in success rate and interaction turns [13:51](https://youtu.be/jXChFB4JSyw?t=831).
* [Toolformer](https://arxiv.org/abs/2302.04761) — *(Not directly discussed in the lecture.)*
* [XGrammar](https://arxiv.org/abs/2411.15100) — Introduces byte-level pushdown automata with adaptive token mask caching and persistent stacks for fast grammar-constrained decoding [32:38](https://youtu.be/jXChFB4JSyw?t=1958), [33:36](https://youtu.be/jXChFB4JSyw?t=2016).

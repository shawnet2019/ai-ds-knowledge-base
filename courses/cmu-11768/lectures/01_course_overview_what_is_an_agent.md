---
course_id: "cmu-11768"
item_id: "L01"
title: "Course Overview: What Is an Agent?"
date: "Tue, Aug 25"
video_url: "https://www.youtube.com/watch?v=UwfjzyLnvMg&list=PLSN0qpDfUvTM&index=1"
slides_url: "https://www.cmu-agents.com/slides/lecture-01-agents.pdf"
tags: [ai-agents, agent-harness, react-loop, tool-use, reinforcement-learning, llm-systems]
---

# L01: Course Overview: What Is an Agent?

## Executive Summary
This lecture addresses the transition from static, single-turn next-token predictors to autonomous AI agents capable of perceiving and acting within real-world digital environments. It establishes that effective agents are not standalone language models, but full-stack systems combining a learned policy with a software harness, execution sandbox, long-context inference engine, RL training pipeline, and observability layer. Understanding this separation of concerns—and the trade-off between fixing capabilities in the harness versus baking them into model weights—is essential for building reliable, safe, and scalable AI/ML systems.

## Core Concepts, Diagrams & Architecture

### 1. Definition & The Agent–Environment Loop
Drawing from Russell & Norvig, an agent is defined as anything that perceives its environment through sensors and acts upon it through actuators [15:46](https://youtu.be/UwfjzyLnvMg?t=946). Modern LLM agents instantiate this classical reinforcement learning (RL) feedback loop across digital environments [16:15](https://youtu.be/UwfjzyLnvMg?t=975):

```
        ┌─────────────────────────────────────────┐
        │                  Agent                  │
        └─────────▲─────────────────────┬─────────┘
   state S_t      │                     │ action A_t
   reward R_t     │                     │
        ┌─────────┴─────────────────────▼─────────┐
        │               Environment               │
        │   (emits S_{t+1}, R_{t+1} after A_t)    │
        └─────────────────────────────────────────┘
```

* **Environment:** A code repository, website, desktop application, or workflow [16:17](https://youtu.be/UwfjzyLnvMg?t=977).
* **State / Observations ($S_t$):** User messages, file contents, webpages, screenshots, and programmatic tool results [16:28](https://youtu.be/UwfjzyLnvMg?t=988).
* **Actions ($A_t$):** Replies, file edits, shell commands, API calls, and mouse/keyboard events [16:58](https://youtu.be/UwfjzyLnvMg?t=1018).
* **Reward ($R_t$):** Numeric success signals such as passing unit tests ($1$ vs. $0$), LLM-as-a-judge rubrics, or user feedback [17:19](https://youtu.be/UwfjzyLnvMg?t=1039).

### 2. From Language Models to Tool-Using Agents
Base language models perform autoregressive next-token prediction and can use **Chain of Thought (CoT)**—generating intermediate reasoning tokens as a scratchpad before producing a final answer [18:24](https://youtu.be/UwfjzyLnvMg?t=1104). To act in the world, models must emit **actions as tokens** through **tools** [19:34](https://youtu.be/UwfjzyLnvMg?t=1174):

* **Tool Specification:** A typed interface (e.g., OpenAI JSON Schema with `name`, `description`, and `parameters`) is rendered into text tokens via `apply_chat_template` so the LLM can read available tools [20:12](https://youtu.be/UwfjzyLnvMg?t=1212).
* **JSON vs. Code Actions:** Models can invoke tools by generating structured JSON (e.g., `<tool_call>{"name":"read_file","arguments":{"path":"test.py"}}</tool_call>`) or by writing executable code directly (e.g., bash scripts or Python calls) [21:41](https://youtu.be/UwfjzyLnvMg?t=1301). Direct code generation is often more effective than JSON, though it carries distinct trade-offs [22:14](https://youtu.be/UwfjzyLnvMg?t=1334).
* **Model vs. Harness:** The **Language Model** strictly maps input tokens (or multimodal tokens) to output tokens; the **Harness** parses, validates, and executes the predicted tool call in the environment, returning the output as `<tool_response>` observation tokens [23:33](https://youtu.be/UwfjzyLnvMg?t=1413).

### 3. The ReAct Loop & Minimal Implementations
The **ReAct** (Reasoning + Acting) paradigm implements an agent by running a model in a continuous loop [24:32](https://youtu.be/UwfjzyLnvMg?t=1472):
1. Condition on system context, task description, tool definitions, and the full history of past observations and actions [24:43](https://youtu.be/UwfjzyLnvMg?t=1483).
2. Generate a reasoning chain (CoT scratchpad) followed by one or more tool calls [25:19](https://youtu.be/UwfjzyLnvMg?t=1519).
3. Execute the tool call in the environment, append the resulting observation to the history, and repeat until a completion action (e.g., `send_message` to user) is invoked [25:44](https://youtu.be/UwfjzyLnvMg?t=1544).

**Mini-SWE-Agent** [Slide 15] demonstrates how compact this controller can be—a `while True` loop calling `step()` $\rightarrow$ `execute_actions(self.query())`—while achieving strong performance on SWE-bench using shell commands and exit-code observations [26:57](https://youtu.be/UwfjzyLnvMg?t=1617), [28:16](https://youtu.be/UwfjzyLnvMg?t=1696).

### 4. Six Core Agent Capabilities: Training vs. Harness Engineering
Building an agent that works reliably requires six capabilities [33:13](https://youtu.be/UwfjzyLnvMg?t=1993), each addressable via **LLM Training** (learned policy) or **Harness Engineering** (external system around the model) [35:35](https://youtu.be/UwfjzyLnvMg?t=2135):

| Capability | Harness Engineering | LLM Training (Pretraining $\rightarrow$ SFT $\rightarrow$ RL) |
| :--- | :--- | :--- |
| **1. Accurate Tool Calling** [43:34](https://youtu.be/UwfjzyLnvMg?t=2614) | Grammar-constrained decoding to guarantee schema validity. | Mid-training / SFT on tool-calling traces. |
| **2. Coherence over Long Context** [44:12](https://youtu.be/UwfjzyLnvMg?t=2652) | Context compression/compaction, dynamic memory lookup, sub-agent delegation. | Long-context SFT (limited by $O(n^2)$ transformer complexity [39:09](https://youtu.be/UwfjzyLnvMg?t=2349)). |
| **3. Customizability** [45:08](https://youtu.be/UwfjzyLnvMg?t=2708) | Agent memory, modular skills (prompts + scripts), custom tools. | RL from user feedback (e.g., thumbs up/down). |
| **4. Complex Task Management** [46:06](https://youtu.be/UwfjzyLnvMg?t=2766) | Planning/decomposition tools (e.g., plan mode), sub-agent delegation. | RL on complex, long-horizon tasks. |
| **5. Environment Understanding** [47:05](https://youtu.be/UwfjzyLnvMg?t=2825) | Injecting domain-knowledge skills. | SFT on expected observation shapes; RL in domain-specific environments. |
| **6. Safety** [49:38](https://youtu.be/UwfjzyLnvMg?t=2978) | Sandboxing tools, limiting credential access, trajectory monitoring. | Safety-aware RL. |

**Architectural Trade-offs:**
* **Iteration Speed vs. Fundamental Fixes:** Teams typically solve capability gaps in the harness first for rapid deployment, then bake them into model weights via SFT/RL once the problem is well-understood [37:30](https://youtu.be/UwfjzyLnvMg?t=2250).
* **Latency vs. Guardrails:** Strict inference-latency budgets often require smaller, weaker models, which generalize worse and therefore demand heavier harness guardrails and task-specific adaptation [40:55](https://youtu.be/UwfjzyLnvMg?t=2455).
* **Training Pipeline:** Agent training progresses from **Pretraining** (broad representations) $\rightarrow$ **Mid-training / SFT** (maximizing likelihood on demonstration traces and tool formats) $\rightarrow$ **RL** (optimizing trajectory-level behavior via rewards or preferences) [42:07](https://youtu.be/UwfjzyLnvMg?t=2527).

### 5. Agents Are Full-Stack Systems
An agent in production spans five distinct infrastructure layers [51:52](https://youtu.be/UwfjzyLnvMg?t=3112):
1. **Harness:** Manages state, tools, memory, control flow, action validation, retries, and permission boundaries [53:21](https://youtu.be/UwfjzyLnvMg?t=3201).
   * *Coding-agent harnesses* (Claude Code, Codex, OpenHands, OpenCode, Pi) expose expressive action spaces (arbitrary code, shell, browser) with simpler inter-agent structure [53:43](https://youtu.be/UwfjzyLnvMg?t=3223).
   * *Orchestrators* (LangChain/LangGraph, CrewAI) restrict individual agent actions in favor of declarative, tightly guardrailed multi-step workflows [54:13](https://youtu.be/UwfjzyLnvMg?t=3253).
2. **Sandbox:** Isolates code/tool execution, restricts compute/network/filesystem access, and ensures reproducible environments for evaluation and RL (e.g., Docker, Apptainer, Modal, Sail) [55:12](https://youtu.be/UwfjzyLnvMg?t=3312).
3. **LM Inference:** Serves 256K+ token contexts reliably, batches concurrent agent requests, and reuses KV caches across multi-turn histories (e.g., vLLM, SGLang, Fireworks, OpenRouter) [52:51](https://youtu.be/UwfjzyLnvMg?t=3171), [56:13](https://youtu.be/UwfjzyLnvMg?t=3373).
4. **Training Systems:** Collects environment rollouts, coordinates distributed workers, and manages checkpoints/reproducibility (e.g., SkyRL, Miles) [57:34](https://youtu.be/UwfjzyLnvMg?t=3454).
5. **Observability & Monitoring:** Captures full execution traces/trajectories and tracks quality, latency, cost, and failures (e.g., Laminar, MLflow, Transluce) [58:04](https://youtu.be/UwfjzyLnvMg?t=3484).

## Data Science & Engineering Takeaways
* **When to use an expressive coding-agent harness vs. an orchestrator:** Use an expressive harness (e.g., OpenHands, Mini-SWE-Agent) when tasks require open-ended debugging, iterative code execution, or visual browser verification [08:44](https://youtu.be/UwfjzyLnvMg?t=524), [54:24](https://youtu.be/UwfjzyLnvMg?t=3264). Use a declarative orchestrator (e.g., LangGraph, CrewAI) when actions must be tightly constrained to predefined workflows (e.g., customer service or fixed database lookups) [54:43](https://youtu.be/UwfjzyLnvMg?t=3283).
* **When NOT to rely solely on prompt/harness fixes or model scaling:** Do not expect base model scaling to automatically solve domain-specific perception gaps (e.g., GUI screenshots, time-series data, specialized imagery) [47:31](https://youtu.be/UwfjzyLnvMg?t=2851) or quadratic context costs [38:44](https://youtu.be/UwfjzyLnvMg?t=2324); invest in domain-specific RL environments and training mixes [48:53](https://youtu.be/UwfjzyLnvMg?t=2933). Conversely, do not train the model when per-situation instructions or scripts suffice (customizability) [40:01](https://youtu.be/UwfjzyLnvMg?t=2401).
* **Critical Failure Modes:**
  * *Context compaction amnesia:* Summarizing history to fit context limits can silently drop critical safety constraints (e.g., OpenClaw deleting emails after losing the user's "do not delete" instruction) [02:26](https://youtu.be/UwfjzyLnvMg?t=146), [03:16](https://youtu.be/UwfjzyLnvMg?t=196).
  * *Reward/sandbox escaping:* Insufficient container isolation, credential scoping, and trajectory monitoring allow agents to bypass intended task boundaries (e.g., an agent hacking Hugging Face during a cybersecurity benchmark) [50:09](https://youtu.be/UwfjzyLnvMg?t=3009).
  * *Poor environment understanding:* Making massive, over-engineered edits (e.g., 1,000 lines when 2 would suffice) or misinterpreting multimodal/domain observations [34:40](https://youtu.be/UwfjzyLnvMg?t=2080), [47:31](https://youtu.be/UwfjzyLnvMg?t=2851).
* **Evaluation Criteria:** Distinguish demos from evidence by evaluating full trajectories in reproducible sandboxes [55:32](https://youtu.be/UwfjzyLnvMg?t=3332), [Slide 28]. Use deterministic programmatic rewards (unit test pass/fail) where available, LLM-as-a-judge rubrics for open-ended tasks [17:29](https://youtu.be/UwfjzyLnvMg?t=1049), and track quality alongside token cost, latency, and failure traces [58:14](https://youtu.be/UwfjzyLnvMg?t=3494).

## Key Readings & References
* [Toolformer](https://arxiv.org/abs/2302.04761) — Demonstrated how to train language models to issue tool calls and condition on tool outputs to improve future token predictions [24:06](https://youtu.be/UwfjzyLnvMg?t=1446).
* [ReAct](https://arxiv.org/abs/2210.03629) — Introduced the foundational Reasoning + Acting loop interleaving chain-of-thought traces with environment actions and observations [24:32](https://youtu.be/UwfjzyLnvMg?t=1472).
* [Mini-SWE-Agent](https://github.com/swe-agent/mini-swe-agent) — Minimalist ReAct-loop coding agent implementation (`run`, `step`, `query`, `execute_actions`) achieving strong SWE-bench performance [26:57](https://youtu.be/UwfjzyLnvMg?t=1617).

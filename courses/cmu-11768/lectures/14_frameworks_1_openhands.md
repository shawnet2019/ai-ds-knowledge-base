---
course_id: "cmu-11768"
item_id: "L14"
title: "Frameworks 1: OpenHands"
date: "Thu, Oct 8"
video_url: "https://www.youtube.com/watch?v=VAzZkT68h2Q&list=PLSN0qpDfUvTM&index=14"
slides_url: "https://www.cmu-agents.com/slides/lecture-14-openhands.pdf"
tags: [openhands, agent-frameworks, software-agent-sdk, coding-agents, agent-automations, skill-refinement]
---

# L14: Frameworks 1: OpenHands

## Executive Summary
Building production coding agents requires moving beyond one-off benchmark scripts into a flexible, model-agnostic framework that balances strong out-of-the-box defaults with clean extensibility across tools, context condensation, sandboxing, and approval policies. Drawing from the evolution of **OpenHands** (formerly OpenDevin), this lecture shows why a single generalist agent equipped with a compact core toolset, on-demand **Skills**, and **MCP** integrations consistently outperforms rigid role-split multi-agent pipelines for open-ended engineering, while reserving multi-agent delegation for parallel work, independent review, and targeted context/cost isolation. Finally, it examines the practical deployment frontier—local vs. cloud execution, interaction interfaces, human oversight bottlenecks, and event-driven **software factories** whose accumulated interaction traces enable continuous offline instruction optimization via **SkillRefiner**.

## Core Concepts, Diagrams & Architecture

### 1. Evolution of Agentic Software Engineering (2023–2026)
Agentic software development shifted rapidly from single-function autocompletion to long-running, deployed automation systems across four phases [05:46](https://youtu.be/VAzZkT68h2Q?t=346) [Slides 5–11]:

| Era | Milestone & Paradigm | Key Characteristics & Bottlenecks |
| :--- | :--- | :--- |
| **Through 2023** | **Code Completion** *(GitHub Copilot, early Cursor, HumanEval)* | Single-function generation from docstrings/specs verified by unit tests; human-led editing, execution, and checking [05:59](https://youtu.be/VAzZkT68h2Q?t=359), [06:35](https://youtu.be/VAzZkT68h2Q?t=395) [Slide 5] |
| **Oct 2023** | **Repository-Level Evaluation** *(SWE-bench)* | Real GitHub issue + repository snapshot $\rightarrow$ generated PR patch verified against pre-PR failing and post-PR passing repository unit tests; early non-agentic results sat near ~5% [06:42](https://youtu.be/VAzZkT68h2Q?t=402), [07:00](https://youtu.be/VAzZkT68h2Q?t=420) [Slide 6] |
| **Mar–May 2024** | **First Coding Agents & ACIs** *(Devin, OpenDevin, SWE-agent, CodeAct 1.0)* | Mar 12 Devin launch demo catalyzed open-source efforts (Junyang Lin & Binyuan Hui's OpenDevin callout rapidly reached 10k stars; Mar 26 OpenDevin frontend + agent + Docker sandbox); Apr 2 **SWE-agent** and May 7 **OpenDevin CodeAct 1.0** established agent–computer interfaces as a research topic, though models remained unreliable until ~Nov 2024 [07:13](https://youtu.be/VAzZkT68h2Q?t=433), [08:30](https://youtu.be/VAzZkT68h2Q?t=510), [10:02](https://youtu.be/VAzZkT68h2Q?t=602), [11:24](https://youtu.be/VAzZkT68h2Q?t=684) [Slides 7–9] |
| **Late 2024–2025** | **Benchmark Breakthroughs** *(Claude 3.5/3.7 Sonnet & multi-lab models)* | First reliable agentic models emerged around Nov 2024, followed by strong coding models across multiple labs by end of 2025; benchmark gains reflected **better models** (reasoning, editing, tool use) combined with **better agent systems** (tools, test environments, context, recovery) [11:42](https://youtu.be/VAzZkT68h2Q?t=702), [12:02](https://youtu.be/VAzZkT68h2Q?t=722) [Slide 10] |
| **2026** | **Deployment & Interfaces** | Focus shifts to longer runs, interruptions, parallel tasks, progress visibility, result inspection, repeatable workflows, scoped access, and verification [12:34](https://youtu.be/VAzZkT68h2Q?t=754) [Slide 11] |

* **Product Positioning & Model Agnosticism:** Unlike vendor-coupled coding agents (e.g., Claude Code or Codex), OpenHands is explicitly model-agnostic—allowing users to switch models even mid-conversation (e.g., DeepSeek, GPT, GLM)—and serves two primary workflows: **human-in-the-loop chat** and **recurring automations** [00:56](https://youtu.be/VAzZkT68h2Q?t=56), [02:23](https://youtu.be/VAzZkT68h2Q?t=143), [04:42](https://youtu.be/VAzZkT68h2Q?t=282) [Slide 3]. Its main commercial adoption is among larger enterprises that require self-hosted cloud execution, strict data security, model choice, and deep customizability [25:30](https://youtu.be/VAzZkT68h2Q?t=1530).

### 2. The OpenHands Software Agent SDK (v2 Architecture)
Because the v1 OpenHands harness proved difficult to maintain and extend, the team rewrote it into the **Software Agent SDK** around a *"batteries included, but flexible"* philosophy: ship strong, ready-to-use defaults (`models`, `tools`, `state`, `workspaces`) that work out of the box while allowing every component (`model choice`, `new tools`, `instructions`, `deployment`) to be swapped out [13:44](https://youtu.be/VAzZkT68h2Q?t=824), [14:16](https://youtu.be/VAzZkT68h2Q?t=856) [Slide 13]. This contrasts with **Pi**, which provides a bare-bones core meant to be extended from scratch [05:18](https://youtu.be/VAzZkT68h2Q?t=318), [14:23](https://youtu.be/VAzZkT68h2Q?t=863). The single SDK serves as the shared foundation behind the OpenHands GUI (Agent Canvas), CLI, and external integrations [15:06](https://youtu.be/VAzZkT68h2Q?t=906) [Slide 13].

#### Core SDK Primitives & Execution Flow
```
[LLM] + [Tools (Built-in / Custom / MCP)] + [AgentContext (Skills)] + [Condenser]
                                  │
                                  ▼
                               [Agent]
                                  │
                                  ▼
 [Conversation] ◀──▶ [Workspace: Local cwd OR DockerWorkspace (Agent Server)]
   ├── persistence_dir + conversation_id  (event log & conversation state)
   └── ConfirmationPolicy / SecurityAnalyzer (pre-action pause & approval)
```

* **Model, Tools & Reusable Agent Config:** Configuring a SWE-bench-capable agent takes ~10 lines of Python by instantiating `LLM(model=..., api_key=...)` and `Agent(llm=llm, tools=[Tool(name=TerminalTool.name), Tool(name=FileEditorTool.name), Tool(name=TaskTrackerTool.name)])` [15:15](https://youtu.be/VAzZkT68h2Q?t=915) [Slide 14].
* **Conversation & Workspace Separation:** `Conversation(agent=agent, workspace=cwd)` separates the **workspace** (files and execution environment) from the **conversation** (task, actions, and observations), executing the agent's action–observation loop via `conversation.send_message(...)` and `conversation.run()` [15:58](https://youtu.be/VAzZkT68h2Q?t=958) [Slide 15].
* **Typed Custom Tools:** Extending capabilities follows a strict three-part interface: a Pydantic `Action` subclass defining typed inputs (e.g., `GrepAction(Action)` with `pattern` and `path`), an `Executor` implementing the operation, and an `Observation` subclass returning model-readable output (e.g., `GrepObservation(Observation)` with `matches: list[str]`) [18:43](https://youtu.be/VAzZkT68h2Q?t=1123) [Slide 16].
* **Conversation Persistence:** Supplying `persistence_dir="./.conversations"` and `conversation_id=...` persists saved events and conversation state for restoration under the same ID; notably, **workspace persistence is treated as a separate concern** [19:22](https://youtu.be/VAzZkT68h2Q?t=1162) [Slide 17].
* **Context Condensation ("Compaction"):** `LLMSummarizingCondenser(llm=..., max_size=10, keep_first=2)` condenses older events into a summary while retaining the original instructions (`keep_first`) and recent trajectory turns [19:47](https://youtu.be/VAzZkT68h2Q?t=1187) [Slide 18].
  * *Triggering Policy:* Triggered either every $n$ turns or when token count hits a fraction of the model's context window (e.g., $\approx \frac{3}{4}$ of the max context window exposed by providers like OpenRouter) [27:40](https://youtu.be/VAzZkT68h2Q?t=1660).
  * *Empirical Choice:* Summarizing older events outperformed OpenHands's earlier experiments with masking individual actions, though condensation risks detail loss—mitigated by relying on workspace files and tests as durable evidence [20:40](https://youtu.be/VAzZkT68h2Q?t=1240) [Slide 18].
* **Remote Sandboxed Execution:** Wrapping execution in `with DockerWorkspace(server_image=..., platform=detect_platform()) as workspace:` launches an **Agent Server** inside Docker while exposing the exact same `Conversation` API (`get_default_agent`, `send_message`, `run`) [20:58](https://youtu.be/VAzZkT68h2Q?t=1258) [Slide 19]. Alternatively, teams can run the agent harness directly inside a pre-built sandbox container; both approaches are viable depending on existing infrastructure [21:20](https://youtu.be/VAzZkT68h2Q?t=1280).
* **Action Confirmation & Security Analysis:** `conversation.set_confirmation_policy(AlwaysConfirm())` pauses before action execution so a human approves or rejects pending actions (rejection triggers a revised plan), and can be paired with a step-level `SecurityAnalyzer` that scores whether each action is safe for autonomous execution [22:10](https://youtu.be/VAzZkT68h2Q?t=1330) [Slide 20]. Additional built-in SDK capabilities include secrets handling, LLM metrics for experiments, LLM routing, a planning agent, and observability [23:16](https://youtu.be/VAzZkT68h2Q?t=1396).

#### Ecosystem & Language Design Trade-offs
| Harness / Ecosystem | Language & Primary API | Design Trade-off |
| :--- | :--- | :--- |
| **OpenHands SDK** | Python; programmatic SDK-first | Full-featured (condensation, remote workspaces, secrets, metrics, observability); easiest to modify internal modules directly in Python [16:54](https://youtu.be/VAzZkT68h2Q?t=1014), [18:13](https://youtu.be/VAzZkT68h2Q?t=1093), [24:09](https://youtu.be/VAzZkT68h2Q?t=1449) |
| **mini-SWE-agent** | Python; minimal codebase | Bash-only and intentionally concise—faster to hack on for quick research prototypes lacking long-rollout or observability needs [24:12](https://youtu.be/VAzZkT68h2Q?t=1452) |
| **OpenCode / Pi** | TypeScript; often invoked via CLI | Convenient if developing in TypeScript or driving black-box CLI benchmarks, but CLI flags/config files limit deep module customization from Python [16:54](https://youtu.be/VAzZkT68h2Q?t=1014), [17:43](https://youtu.be/VAzZkT68h2Q?t=1063) |

* **Why Python & Harness Portability:** OpenHands uses Python because ML researchers know it best and can audit agent-written Python faster; Python's weaker type safety is mitigated by comprehensive CI type checking on every commit, and Python runtime speed is rarely a bottleneck because wall-clock time is dominated by LLM latency and executed subprocesses [26:14](https://youtu.be/VAzZkT68h2Q?t=1574). Regarding model–harness overfitting, OpenHands intentionally mirrored Claude Code's toolset early on so Claude models performed well, OpenAI models worked broadly across harnesses, and Gemini improved substantially once multi-harness training matured—making modern frontier models generally portable out of the box [28:32](https://youtu.be/VAzZkT68h2Q?t=1712).

### 3. Single-Agent vs. Multi-Agent Design & Generalist Toolsets
Early coding frameworks such as **CodeR** (§2) and **MetaGPT** decomposed software engineering into rigid multi-agent pipelines with specialized roles: `Manager (issue plan) -> Reproducer (bug reproduction) -> Fault localizer (bug location) -> Editor (code changes) -> Verifier (fix verification)` [30:10](https://youtu.be/VAzZkT68h2Q?t=1810) [Slide 22].

* **The Case for a Single-Agent Baseline (*Don't Sleep on Single-agent Systems*, Neubig 2024):** One agent executing reproduce, locate, edit, and test maintains a **shared context** across activities and avoids handoff loss and role-maintenance complexity [31:05](https://youtu.be/VAzZkT68h2Q?t=1865) [Slide 23]. As models improve at instruction following, a well-prompted single agent follows multi-step guidance flexibly without brittle pipeline plumbing—whereas rigid multi-agent workflows remain justified mainly in tightly constrained compliance domains (e.g., customer service with legal liability) [31:23](https://youtu.be/VAzZkT68h2Q?t=1883), [32:11](https://youtu.be/VAzZkT68h2Q?t=1931).
* **Compact General-Purpose Tools + Just-in-Time Specialization:** Rather than proliferating custom tools or role-specific agents, OpenHands combines three general primitives with dynamic context/tool injection [32:44](https://youtu.be/VAzZkT68h2Q?t=1964) [Slides 24–26]:
  1. **General-purpose core tools:** *Edit files* (source, configuration, documentation), *Run commands* (search, dependencies, tests), and *Browse* (documentation and visual inspection) [Slide 24].
  2. **Skills** (`AgentContext(skills=[Skill(name="repo.md", content=..., trigger=None)])`): Originally named *microagents* in OpenHands, skills pull project conventions and recurring procedures into context on demand instead of bloating one monolithic system prompt (using explicit keyword triggers in OpenHands or model-selected file reads in Anthropic's formulation) [33:21](https://youtu.be/VAzZkT68h2Q?t=2001), [34:15](https://youtu.be/VAzZkT68h2Q?t=2055) [Slide 25].
  3. **MCP tools** (`mcp_config={"repomix": MCPServer(command="npx", args=[...])}`): Attach external server-provided tools alongside built-in tools dynamically, subject to server access and trust controls [35:02](https://youtu.be/VAzZkT68h2Q?t=2102) [Slide 26].
  * Conceptually, **Skills + MCP act as a dynamic single-agent alternative to role-based multi-agent systems**, pulling specialized instructions and tools in just in time when needed [35:08](https://youtu.be/VAzZkT68h2Q?t=2108).

* **Empirical Proof Point — OpenHands-Versa:** Equipping a single generalist coding agent with multimodal web browsing outperforms both base OpenHands and domain-specialized published SOTA agents across three distinct benchmarks [35:52](https://youtu.be/VAzZkT68h2Q?t=2152) [Slide 27]:

| Benchmark | OpenHands-Versa | OpenHands (Base) | Published SOTA (Specialized) |
| :--- | :---: | :---: | :---: |
| **GAIA** | **51.16%** | 37.21% | 49.83% |
| **The Agent Company** | **33.14%** | 26.29% | 24.00% |
| **SWE-Bench Multimodal** | **34.43%** | 31.72% | 25.34% |

* **When Multi-Agent Division of Labor *Is* Worthwhile:** Add extra agents only for a clear structural purpose [36:46](https://youtu.be/VAzZkT68h2Q?t=2206) [Slide 28]:
  1. **Parallel work (time/efficiency):** Solving independent issues, PRs, or repositories concurrently, or fanning out deep research over independent document sources [37:16](https://youtu.be/VAzZkT68h2Q?t=2236), [40:36](https://youtu.be/VAzZkT68h2Q?t=2436).
  2. **Independent review (context isolation):** An agent reviewing its own work sees all prior justifications and is overly lenient; dispatching a separate agent without author context—and with separate permissions—produces harsher, more reliable patch verification [37:54](https://youtu.be/VAzZkT68h2Q?t=2274).
  3. **Cost control (context & model routing):** Subagents discard noisy intermediate trajectories when returning concise summaries, and a stronger orchestrator can route bounded subtasks to cheaper models [38:38](https://youtu.be/VAzZkT68h2Q?t=2318).
* **Multi-Agent Coordination Hazards:** On long-horizon coupled engineering benchmarks (e.g., **PaperBench**, **Commit0**), manager–worker architectures struggled with returning the exact right amount of context, duplicate implementations across workers, repository merge/integration overhead, and trace-observability blindness (often requiring a human to query the manager to inspect worker traces) [39:07](https://youtu.be/VAzZkT68h2Q?t=2347), [41:20](https://youtu.be/VAzZkT68h2Q?t=2480). Moreover, multi-agent systems **do not guarantee lower token cost**: in the asynchronous SWE study, multi-agent runs cost *more* tokens overall even though they achieved higher completion rates by avoiding premature stops (unlike deep-research fan-out where isolated document reading can save context cost) [65:59](https://youtu.be/VAzZkT68h2Q?t=3959). Emerging benchmarks for studying multi-agent and long-lived software evolution include **SWE-Milestone** and **ProgramBench** [43:00](https://youtu.be/VAzZkT68h2Q?t=2580).

### 4. Agent Hosting, Interaction Interfaces & Human Oversight
Practical adoption depends heavily on **where** the agent executes and **how** humans interact with it [43:40](https://youtu.be/VAzZkT68h2Q?t=2620) [Slides 30–36]:

* **Local Computer vs. Cloud Workspace:**
  * *Local computer:* Immediate access to existing local files, services, and user context, but requires the machine to stay awake and carries prompt-injection/credential-exfiltration risk; despite safety concerns, developers strongly prefer local execution for interactive bug fixes and feature implementation [44:37](https://youtu.be/VAzZkT68h2Q?t=2677), [45:04](https://youtu.be/VAzZkT68h2Q?t=2704) [Slide 30].
  * *Cloud workspace:* Continues working with the laptop closed inside ephemeral isolated sandboxes with remote repositories, dependencies, and scoped credentials; dominant for background automations (e.g., code review) and non-coding tasks [45:25](https://youtu.be/VAzZkT68h2Q?t=2725) [Slide 30].
  * *Cross-machine context & cluster execution:* Rather than manually teleporting local state to the cloud, OpenHands's recommended pattern is storing durable artifacts in GitHub/cloud storage, pulling fresh into ephemeral sandboxes, and accessing services via MCP [61:14](https://youtu.be/VAzZkT68h2Q?t=3674), [62:10](https://youtu.be/VAzZkT68h2Q?t=3730). On shared compute clusters, avoid a central agent running per-command SSH across machines (which expands compromise blast radius and can DDoS login nodes via rapid connect/disconnect churn); instead run an OpenHands **Agent Server** directly on the target machine over an SSH tunnel [64:03](https://youtu.be/VAzZkT68h2Q?t=3843).

* **Interaction Interface Matrix (`Execution location × Interaction interface`):** [45:52](https://youtu.be/VAzZkT68h2Q?t=2752) [Slides 31–36]

| Interface | Local Execution | Cloud Execution | Strengths & Trade-offs |
| :--- | :--- | :--- | :--- |
| **IDE** *(VS Code + Copilot, Cursor)* | Editor workspace | Remote workspace | Familiar files, diffs, tests, debuggers, review; increasingly feels like a legacy interface when users stop manually reading/editing code [47:40](https://youtu.be/VAzZkT68h2Q?t=2860) [Slide 32] |
| **Custom GUI** *(OpenHands Agent Canvas, Claude Cowork, ChatGPT app)* | Desktop application | Browser application | Purpose-built for agent tasks, parallel runs, previews, diffs, approvals, and workspace setup; primary entry point for non-programmers [46:26](https://youtu.be/VAzZkT68h2Q?t=2786), [48:09](https://youtu.be/VAzZkT68h2Q?t=2889) [Slide 33] |
| **CLI** *(Claude Code, Codex CLI, Pi CLI)* | Local terminal | Remote session | Most popular among developers (~60% in class poll); runs consistently across laptops and remote servers with shell scripts, though visual previews remain separate [47:01](https://youtu.be/VAzZkT68h2Q?t=2821), [50:05](https://youtu.be/VAzZkT68h2Q?t=3005) [Slide 35] |
| **Integration** *(GitHub PR review, Slack, Issues)* | Local service | Hosted worker | Agents live directly inside existing work channels (issues for task context, PRs for diffs/tests/review, chat for requests) with zero context switching—expected to grow fastest [47:13](https://youtu.be/VAzZkT68h2Q?t=2833), [50:28](https://youtu.be/VAzZkT68h2Q?t=3028) [Slide 36] |

* **Human Effort & Oversight Study (*Code with Me or for Me?*, Chen et al., Figure 4):** Across 20 regular GitHub Copilot users solving Python tasks with Copilot vs. the OpenHands Agent [48:26](https://youtu.be/VAzZkT68h2Q?t=2906) [Slide 34]:
  * **Task Correctness Rate:** rose from **~25%** (Copilot) to **~60%** (OpenHands Agent).
  * **User Effort Spent:** dropped in half from **~25 minutes** (Copilot) to **~12.5 minutes** (OpenHands Agent).
  * **Two UX Failure Modes:** Users reported (1) **boredom** sitting idle while watching the agent work (motivating multitasking-friendly parallel interfaces) and (2) **verification difficulty** determining whether the agent's output was genuinely correct [49:22](https://youtu.be/VAzZkT68h2Q?t=2962).

### 5. Software Automations, Software Factory & Offline Skill Refinement (SkillRefiner)
Moving from interactive chats to repeatable background workflows turns software maintenance into an event-driven pipeline: `Event -> bounded task -> inspectable result` [50:49](https://youtu.be/VAzZkT68h2Q?t=3049), [51:30](https://youtu.be/VAzZkT68h2Q?t=3090) [Slide 39]:

```
┌────────────┐    ┌─────────────────────┐    ┌──────────────────┐    ┌───────────────────┐    ┌──────────────────┐
│  Trigger   │───▶│       Context       │───▶│       Run        │───▶│     Artifact      │───▶│      Check       │
│ Issue, PR, │    │ Repo, instructions, │    │ Isolated sandbox │    │ Patch, report, or │    │ Person or policy │
│ or schedule│    │ scoped permissions  │    │    workspace     │    │      comment      │    │   verification   │
└────────────┘    └─────────────────────┘    └──────────────────┘    └───────────────────┘    └──────────────────┘
```

* **OpenHands OSS Software Factory:** Running 19 active automations on the OpenHands repositories (e.g., GitHub PR Reviewer with 1,231–1,299 runs, Issue Triage with 1,515 runs, Dependabot Failing Version Bump fixer, Stale CI cleanup, Slack Channel Monitor), OpenHands structures recurring development into four explicit handoffs [03:35](https://youtu.be/VAzZkT68h2Q?t=215), [51:02](https://youtu.be/VAzZkT68h2Q?t=3062) [Slides 38, 41]:
  1. **Issue triage:** Clarifies ambiguous requests or emits explicit acceptance criteria before implementation begins.
  2. **Implementation:** Produces patch, tests, and pull request (often contributed externally in OSS).
  3. **Code review:** Performs independent verification against codified repo scope and quality checklists.
  4. **Merge check:** Verifies passing CI checks and approval on the current commit.
  * *Why Triage + Review Dominate OSS Automation:* Popular open-source repos receive floods of external "vibe-coded" PRs that fail mostly because issue specifications are underspecified rather than because base models are weak; automated issue triage tightens requirements upfront while automated review filters out-of-scope or defective PRs [52:48](https://youtu.be/VAzZkT68h2Q?t=3168), [54:39](https://youtu.be/VAzZkT68h2Q?t=3279) [Slide 40].

* **Offline Skill Refinement from Production Feedback (SkillRefiner; Khatry et al.):** Because automations execute the same bounded workflow repeatedly, they naturally accumulate a labeled training set with **delayed real-world feedback** (e.g., the review bot posts `LGTM`, but a human maintainer later flags critical flaws and rejects the PR) [56:00](https://youtu.be/VAzZkT68h2Q?t=3360), [57:16](https://youtu.be/VAzZkT68h2Q?t=3436). **SkillRefiner** converts these accumulated traces into verified edits to the skill instructions across five stages [56:55](https://youtu.be/VAzZkT68h2Q?t=3415) [Slide 42]:

```
Initial Skill (S_0) + Rollout Traces (D)
  │
  ▼
1. Feedback-Augmented Trajectory Representation
   ├── Successful traces ──────────▶ Summarize (s_i)
   └── Failure traces + Evidence ──▶ Summarize (s_i)
  │
  ▼
2. Embedding & Outcome-Partitioned Clustering
   ├── Success Clusters
   └── Failure Clusters
  │
  ▼
3. Edit Proposal Generation (conditioned on S_0)
   ├── Positive Proposals (P^+)
   └── Negative Proposals (P^-)
  │
  ▼
4. Evidence Gating
   └── Verify P^- against supporting evidence ──▶ Supported Proposals (P^-)
  │
  ▼
5. Skill Merging
   └── Merge(S_0, P^+, Supported P^-) ──▶ Revised Skill (S_1)
```

* **SkillRefiner Held-Out Benchmark Results (Table 1):** Evaluated across SpreadsheetBench (Accuracy %), DAPO-Math (Accuracy %), and PR Review (F1), SkillRefiner consistently outperforms the initial skill, **GEPA**, and **Trace-to-Skill (T2S)** at lower cost [58:24](https://youtu.be/VAzZkT68h2Q?t=3504) [Slide 43]:

| Benchmark & Setup | Model | Initial | GEPA | T2S | SkillRefiner |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **SpreadsheetBench** *(LLM init, Acc %)* | GPT-5.4-mini | 77.5 | 78.5 | 79.0 | **84.0** |
| **SpreadsheetBench** *(LLM init, Acc %)* | MiniMax-M2.7 | 68.0 | 75.0 | 69.5 | **76.0** |
| **SpreadsheetBench** *(Human init, Acc %)* | GPT-5.4-mini | 86.0 | 86.0 | **86.5** | **86.5** |
| **SpreadsheetBench** *(Human init, Acc %)* | MiniMax-M2.7 | 79.0 | 73.0 | 81.5 | **84.5** |
| **DAPO-Math** *(LLM init, Acc %)* | GPT-5.4-mini | 90.0 | 90.0 | **91.0** | **91.0** |
| **DAPO-Math** *(LLM init, Acc %)* | MiniMax-M2.7 | 53.5 | 53.5 | 61.0 | **64.0** |
| **PR Review** *(Human init, F1)* | GPT-5.4-mini | 0.16 | — | 0.13 | **0.18** |
| **PR Review** *(Human init, F1)* | MiniMax-M2.7 | 0.11 | — | 0.13 | **0.15** |

* **Future Research Loop:** Beyond refining manually authored automations, large user interaction logs can be clustered to *mine* recurring workflows into new automations automatically, and the same trace-plus-feedback loop can optimize either prompts/skills or model weights—though designing rigorous evaluation metrics for **underspecified tasks** (like issue triage and code review) remains an open research bottleneck [59:01](https://youtu.be/VAzZkT68h2Q?t=3541), [59:56](https://youtu.be/VAzZkT68h2Q?t=3596).

## Data Science & Engineering Takeaways
* **When to use OpenHands SDK vs. alternatives:**
  * Use **OpenHands Software Agent SDK** when building in Python and needing production-grade capabilities out of the box—model agnosticism, context condensation, `DockerWorkspace` remote sandboxing, confirmation policies/security analyzers, persistence, metrics, routing, and observability—while retaining programmatic control to swap internal modules [14:33](https://youtu.be/VAzZkT68h2Q?t=873), [18:27](https://youtu.be/VAzZkT68h2Q?t=1107), [23:16](https://youtu.be/VAzZkT68h2Q?t=1396).
  * Use **mini-SWE-agent** for rapid, hackable Python research prototypes where only a bash loop is needed [24:12](https://youtu.be/VAzZkT68h2Q?t=1452), or **Pi / OpenCode** when developing in TypeScript or driving black-box CLI evaluations [16:54](https://youtu.be/VAzZkT68h2Q?t=1014), [24:39](https://youtu.be/VAzZkT68h2Q?t=1479).
* **When to use Single-Agent + Skills/MCP vs. Multi-Agent:**
  * Default to a **single generalist agent** with a compact core toolset (file edit, terminal, multimodal browser) augmented dynamically by **Skills** and **MCP** for open-ended coding and general tasks [31:58](https://youtu.be/VAzZkT68h2Q?t=1918), [35:08](https://youtu.be/VAzZkT68h2Q?t=2108) [Slides 23–27].
  * Introduce **multi-agent delegation** only for (1) embarrassingly parallel independent tasks/repos/documents, (2) **independent context-free review** with separate permissions to avoid self-review bias, or (3) isolating heavy search context / routing bounded subtasks to cheaper models [36:46](https://youtu.be/VAzZkT68h2Q?t=2206), [37:54](https://youtu.be/VAzZkT68h2Q?t=2274) [Slide 28].
* **When to use Local vs. Cloud Execution & Automations:**
  * Use **local execution** (CLI or IDE) for high-iteration human-in-the-loop coding where local files/services matter; use **cloud ephemeral sandboxes** + channel integrations (GitHub/Slack) for recurring background workflows (issue triage, PR review, dependency fixes) and enterprise security isolation [25:34](https://youtu.be/VAzZkT68h2Q?t=1534), [45:12](https://youtu.be/VAzZkT68h2Q?t=2712), [51:30](https://youtu.be/VAzZkT68h2Q?t=3090).
  * Apply **offline evidence-gated skill refinement** (SkillRefiner) once an automation accumulates production traces and delayed human feedback (e.g., maintainer overrides) [56:04](https://youtu.be/VAzZkT68h2Q?t=3364), [57:58](https://youtu.be/VAzZkT68h2Q?t=3478).
* **When NOT to use a technique (Anti-Patterns):**
  * **Do NOT default to rigid role-split multi-agent pipelines** (Manager/Reproducer/Localizer/Editor/Verifier) for coding—they add handoff loss and maintenance overhead unless strict compliance guardrails (e.g., customer service) require locked workflows [31:50](https://youtu.be/VAzZkT68h2Q?t=1910), [32:11](https://youtu.be/VAzZkT68h2Q?t=1931).
  * **Do NOT assume multi-agent delegation reduces token cost**—on coupled engineering tasks, coordination and retries can increase total spend even when completion rises [66:19](https://youtu.be/VAzZkT68h2Q?t=3979).
  * **Do NOT have a single remote agent SSH into shared cluster machines per command**—it enlarges compromise blast radius across all hosts and can DDoS cluster login nodes; deploy an Agent Server on the target machine behind an SSH tunnel instead [64:18](https://youtu.be/VAzZkT68h2Q?t=3858).
  * **Do NOT expect conversation persistence to snapshot workspace files**—persist or reconstruct workspace state separately [19:22](https://youtu.be/VAzZkT68h2Q?t=1162) [Slide 17].
  * **Do NOT stuff every repository convention into one giant static prompt**—load conventions on demand as Skills [33:33](https://youtu.be/VAzZkT68h2Q?t=2013).
* **Critical Failure Modes & Gotchas:**
  * *Condensation detail loss:* Summarizing older trajectory turns can drop critical specifics; treat workspace files and executable tests as ground-truth state [20:23](https://youtu.be/VAzZkT68h2Q?t=1223) [Slide 18].
  * *Multi-agent context & integration failure:* Workers returning too little/too much context, duplicating work, or producing conflicting patches that overload the manager [39:59](https://youtu.be/VAzZkT68h2Q?t=2399); multi-agent trace debugging also becomes opaque [41:30](https://youtu.be/VAzZkT68h2Q?t=2490).
  * *Self-review leniency:* Asking the same agent to review its own patch suffers from confirmation bias from its in-context justifications [38:08](https://youtu.be/VAzZkT68h2Q?t=2288).
  * *Underspecified issue specs:* Even frontier coding models produce low-quality PRs when issue requirements and acceptance criteria are vague [53:38](https://youtu.be/VAzZkT68h2Q?t=3218).
  * *Python type-safety bugs:* Agents can introduce subtle typing errors in Python harnesses; enforce strict static type checkers in CI on every commit [26:55](https://youtu.be/VAzZkT68h2Q?t=1615).
  * *Human oversight gap:* Agents cut active human time in half, but users struggle to verify correctness and get bored watching serial runs—design interfaces for parallel multitasking and clear diff/test verification [49:22](https://youtu.be/VAzZkT68h2Q?t=2962).
* **Evaluation Criteria:**
  * Measure **both model and agent-system contributions** jointly across generalist and repo-level suites (SWE-bench, GAIA, The Agent Company, SWE-Bench Multimodal) plus software-evolution and multi-agent suites (**SWE-Milestone**, **ProgramBench**) [10:02](https://youtu.be/VAzZkT68h2Q?t=602), [36:26](https://youtu.be/VAzZkT68h2Q?t=2186), [43:00](https://youtu.be/VAzZkT68h2Q?t=2580) [Slides 10, 27].
  * For human-in-the-loop tools, track **task correctness rate**, **active user effort (minutes)**, and **human verification confidence** [49:00](https://youtu.be/VAzZkT68h2Q?t=2940) [Slide 34].
  * For recurring automations and offline skill refinement, evaluate on **held-out accuracy / F1** (e.g., PR review F1 against maintainer ground truth), **token/compute cost**, and **evidence-gated regression checks** before merging skill edits [58:01](https://youtu.be/VAzZkT68h2Q?t=3481), [59:56](https://youtu.be/VAzZkT68h2Q?t=3596) [Slides 42–43].

## Key Readings & References
* [OpenHands Software Agent SDK Report](https://arxiv.org/abs/2511.03690v1) — Technical paper detailing OpenHands's v2 modular Python SDK architecture, context condensation, remote workspaces, and benchmark performance analysis (§5) [13:44](https://youtu.be/VAzZkT68h2Q?t=824) [Slides 10, 13].
* [OpenHands SDK Source & Examples](https://github.com/OpenHands/software-agent-sdk/tree/69e26889401fe69157fff536e6a69049e6644cb3) — Reference implementations for `Agent`, `Conversation`, custom `Action`/`Observation` tools, persistence, `LLMSummarizingCondenser`, `DockerWorkspace`, `AlwaysConfirm`, Skills, MCP, and delegation [15:15](https://youtu.be/VAzZkT68h2Q?t=915), [23:04](https://youtu.be/VAzZkT68h2Q?t=1384) [Slides 14–20, 25–26, 28, 30].
* [OpenHands Repository](https://github.com/OpenHands/OpenHands) — Open-source software development agent platform hosting the Agent Canvas GUI, CLI, and automation workflows [00:47](https://youtu.be/VAzZkT68h2Q?t=47) [Slides 3, 33].
* [HumanEval](https://arxiv.org/abs/2107.03374) & [SWE-bench](https://arxiv.org/abs/2310.06770v1) — Benchmarks marking the transition from pre-2024 single-function code completion to repository-level issue resolution verified by test suites [06:06](https://youtu.be/VAzZkT68h2Q?t=366), [06:42](https://youtu.be/VAzZkT68h2Q?t=402) [Slides 5–6].
* [SWE-agent](https://arxiv.org/abs/2405.15793) & [OpenDevin CodeAct 1.0](https://xwang.dev/blog/2024/opendevin-codeact-1.0-swebench/) — Early open-source coding agents (April–May 2024) establishing agent–computer interfaces and code-execution feedback loops [10:28](https://youtu.be/VAzZkT68h2Q?t=628), [10:33](https://youtu.be/VAzZkT68h2Q?t=633) [Slide 9].
* [Don't Sleep on Single-agent Systems](https://hub.openhands.dev/blog/dont-sleep-on-single-agent-systems) — Neubig's 2024 argument favoring a single shared-context agent with flexible instructions over rigid multi-agent role pipelines such as [CodeR](https://arxiv.org/abs/2406.01304) and [MetaGPT](https://arxiv.org/abs/2308.00352) [30:27](https://youtu.be/VAzZkT68h2Q?t=1827), [31:05](https://youtu.be/VAzZkT68h2Q?t=1865) [Slides 22–23].
* [OpenHands-Versa](https://arxiv.org/abs/2506.03011v1) — Demonstrates that a single generalist coding agent with multimodal web browsing surpasses specialized SOTA agents across GAIA (51.16%), The Agent Company (33.14%), and SWE-Bench Multimodal (34.43%) [35:52](https://youtu.be/VAzZkT68h2Q?t=2152) [Slide 27].
* [Code with Me or for Me?](https://arxiv.org/abs/2507.08149v1) — User study of 20 regular Copilot developers showing OpenHands doubled task correctness (~60% vs. ~25%) while halving active effort (~12.5 vs. ~25 min), while revealing idle boredom and verification challenges [48:26](https://youtu.be/VAzZkT68h2Q?t=2906) [Slide 34].
* [OpenHands Software-Factory Example](https://github.com/OpenHands/docs/pull/797) — Reference architecture for recurring issue triage, implementation, independent code review, and merge-check automations [03:35](https://youtu.be/VAzZkT68h2Q?t=215), [51:02](https://youtu.be/VAzZkT68h2Q?t=3062) [Slides 38–41].
* [SkillRefiner: Offline Skill Refinement](https://www.alphaxiv.org/abs/2610.skillrefiner-offline-skill-refinement) — Five-stage offline feedback-clustering and evidence-gated skill revision framework outperforming GEPA and T2S on SpreadsheetBench, DAPO-Math, and PR Review F1 [56:33](https://youtu.be/VAzZkT68h2Q?t=3393) [Slides 42–43].
* *Historical & Interface References:* [Devin launch demo](https://www.youtube.com/watch?v=fjHtjT7GO1c), [OpenDevin original callout](https://x.com/JustinLin610/status/1767769034186211557), [OpenDevin early frontend demo](https://x.com/gneubig/status/1772735837479792761), [VS Code with Copilot agent quickstart](https://code.visualstudio.com/docs/agents/quickstart), [Claude Code terminal demo](https://github.com/anthropics/claude-code/blob/71cdddec623889d38af14b7a489670a03186f659/demo.gif), and [GitHub Copilot coding agent](https://github.blog/news-insights/product-news/github-copilot-meet-the-new-coding-agent/) [Slides 7–8, 32, 35–36].

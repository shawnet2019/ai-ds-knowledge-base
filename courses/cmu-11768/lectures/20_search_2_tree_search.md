---
course_id: "cmu-11768"
item_id: "L20"
title: "Search 2: Tree Search"
date: "Tue, Nov 17"
slides_url: "https://www.cmu-agents.com/slides/2026-11-17-jy-koh.pdf"
tags: [tree-search, mcts, world-models, test-time-compute, task-decomposition, multi-agent-planning]
---

# L20: Search 2: Tree Search

> **Source Note:** Synthesized strictly from `slides.pdf` (100 PDF pages; JY Koh, CMU 11-768: AI Agents, Fall 2026; deck titled *"Search and Planning"*, mapped to schedule slot `L20`) and item metadata. No lecture video or transcript was available at synthesis time; all `[Slide N]` citations reference PDF page numbers `1–100` (printed footer numbers have minor gaps/offsets in the deck) and can be refreshed with video timestamps once a recording is ingested.

## Executive Summary
While repeated sampling and reranking operate over complete independent trajectories, **structured search** maintains an explicit frontier of partial solutions and decides which branches to expand, backtrack from, or combine [Slide 2]. This lecture traces how classical search and self-play algorithms (DFS, BFS, MCTS/PUCT, Expert Iteration, AlphaZero) adapt to language models across four escalating regimes: **search over language** (Tree of Thoughts, Graph of Thoughts, Stream of Search), **environment-grounded search** (Lean proof states and live web browsers with reset/replay and side-effect hazards), **world-model lookahead** (RAP, WebDreamer, CWM, executable transition programs), and **task decomposition with dependency graphs** (RLM, RAO, LLMCompiler, MACU, CAID) [Slides 2–3, 76–80]. Across every regime, test-time planning only pays off when its improved decisions justify branch exploration, state recovery, model-error accumulation, and critical-path coordination overhead [Slides 74, 77–80].

## Core Concepts, Diagrams & Architecture

### 1. Search and Learning: Classical Search, MCTS & Self-Play

#### From Full Attempts to Structured Frontiers
Building on sampling and reranking over full attempts, structured search operates over **partial solutions**, maintains a **frontier** of candidate nodes waiting to be visited, and actively chooses which branch to expand [Slides 2, 6–7]. Historically, AI search progressed from heuristic lookahead in the 1950s–60s (Shannon, Dijkstra, A*), to game-tree pruning in the 1970s–90s (Alpha–beta, Deep Blue beating Kasparov in 1997), to neural-guided search in the 2010s (UCT, AlphaGo, AlphaZero), and finally to language-and-action search in the 2020s (Tree of Thoughts, WebDreamer) [Slide 5].

| Strategy | Frontier Structure | Traversal Order | Behavior |
| :--- | :--- | :--- | :--- |
| **Depth-First Search (DFS)** | Stack (LIFO) | Push children on top; pop from top | Follow a single branch as deep as possible, then backtrack [Slide 6]. |
| **Breadth-First Search (BFS)** | Queue (FIFO) | Enqueue at back; dequeue from front | Visit an entire depth level before advancing to the next level [Slide 7]. |
| **Monte Carlo Tree Search (MCTS)** | Search tree (nodes = states, edges = actions) | Priority via PUCT (value + visit-weighted prior) | Iteratively select, expand, evaluate, and back up statistics over repeated passes from the root [Slides 8–12, 98]. |

#### MCTS Mechanics & PUCT Selection
Each MCTS simulation runs four phases—**Selection**, **Expansion**, **Evaluation**, and **Backup**—returning to the root for the next pass to either deepen a promising branch or try an alternative [Slides 8–12, 98]:
1. **Selection:** Traverse from the root by picking the action maximizing the **PUCT** score, balancing empirical value $Q(s, a)$ against prior policy probability $P(s, a)$ and inverse visit count $N(s, a)$ [Slides 9, 98]:

$$
\text{PUCT}(s, a) = Q(s, a) + c \, P(s, a) \frac{\sqrt{N(s)}}{1 + N(s, a)}
$$

   *Worked synthetic example ($c = 1$, root visits $N(s) = 9$ before simulation)* [Slide 98]:
   * **Branch A:** $P = 0.60, N = 4, Q = 0.60 \implies 0.60 + 1 \cdot 0.60 \cdot \frac{\sqrt{9}}{1 + 4} = \mathbf{0.96}$ *(selected)*
   * **Branch B:** $P = 0.25, N = 3, Q = 0.40 \implies 0.40 + 1 \cdot 0.25 \cdot \frac{\sqrt{9}}{1 + 3} \approx 0.59$
   * **Branch C:** $P = 0.15, N = 2, Q = 0.55 \implies 0.55 + 1 \cdot 0.15 \cdot \frac{\sqrt{9}}{1 + 2} = 0.70$
2. **Expansion:** Expand the selected leaf node (e.g., `A` $\to$ `A1, ...`) [Slide 10].
3. **Evaluation:** Estimate the outcome value at the expanded node using a value network (replacing or augmenting rollouts) [Slide 11].
4. **Backup:** Propagate the estimated value back along the visited path so future passes update $Q(s, a)$ and $N(s, a)$ [Slides 12, 98].

#### Expert Iteration, AlphaZero & ReST-MCTS*
A stronger test-time planner generates supervision for training a stronger neural policy [Slides 3, 13, 76]:

```
Expert Iteration / AlphaZero Self-Play Loop [Slides 13-14, 76, 97, 99]
┌────────────────────┐    Guide MCTS     ┌─────────────────────────┐
│ Neural Policy p_θ  │ ────────────────▶ │ Tree Search (MCTS/PUCT) │
│ & Value Head v_θ   │                   │ at each state s         │
└─────────▲──────────┘                   └────────────┬────────────┘
          │                                           │ Collect root visit
          │ Train on (s, π_search, z)                 │ distribution π_search
          │                                           ▼ & final outcome z
          └────────────────────────────── [ Improved Decisions / Dataset ]
```

* **Expert Iteration (Anthony et al., NeurIPS 2017):** Uses the neural policy to guide tree search, collects improved search decisions, and trains the policy to imitate those decisions [Slide 13].
* **AlphaGo Zero / AlphaZero (Silver et al., Nature 2017; Science 2018):** Runs MCTS at every move during self-play, records root visit distributions $\pi_{\text{search}}(a \mid s)$ and final game outcomes $z$, and jointly trains value prediction $v_\theta(s)$ and policy probabilities $p_\theta(a \mid s)$ (regularization omitted) [Slides 14, 97, 99]:

$$
\mathcal{L}(\theta) = \bigl(z - v_\theta(s)\bigr)^2 - \sum_{a} \pi_{\text{search}}(a \mid s) \log p_\theta(a \mid s)
$$

* **ReST-MCTS* (Zhang et al., NeurIPS 2024):** Extends search-to-training to LLM reasoning by alternating MCTS* trace collection (supervised by known training answers to derive step-level progress values) with self-training updates to both the **policy model** and a **process reward model (PRM)** [Slide 96].

#### Why AlphaZero Does Not Transfer Cleanly to Language Models
Four structural asymmetries separate board games from LLM agents [Slide 15]:

| Component | Board Games (Go / Chess) | Challenge for Language Models |
| :--- | :--- | :--- |
| **State** | Compact board configuration | Long history and hidden information [Slide 15] |
| **Transitions** | Exact, cheap simulator | Tools, side effects, or approximate prediction [Slide 15] |
| **Actions** | Legal moves are finite and enumerable | Open-ended generated text and tool arguments [Slide 15] |
| **Outcome** | Unambiguous game win/loss | Ambiguous or hard-to-verify task success [Slide 15] |

Two additional language-specific obstacles (citing Eric Jang on the Dwarkesh Podcast) explain why MCTS struggles in open-ended text [Slide 77]:
1. **Unstable action identity:** Legal Go moves keep the same identity across visits so statistics accumulate cleanly; in language, regenerating a thought produces a brand-new continuation/branch rather than revisiting the same move [Slide 77].
2. **Plausible $\neq$ useful:** Locally fluent or plausible thoughts may fail to advance the final solution [Slide 77].

---

### 2. Search over Language: Trees, Graphs & Serialized Exploration

#### Tree of Thoughts (ToT)
**Tree of Thoughts (Yao et al., NeurIPS 2023)** decouples **thought generation**, **state evaluation**, and **tree traversal** over partial solutions using three components: a **Frontier** storing partial solutions, an LLM **Controller** selecting the next branch, and an LLM **Heuristic** rating partial progress [Slides 17–21].
* **Worked Game of 24 flow (`1, 3, 4, 6` $\to$ `24`):** Expands intermediate arithmetic steps, prunes dead-end remaining number sets, backtracks to surviving candidates, and returns a valid expression using each number exactly once [Slides 17–20].
* **Discrete heuristic evaluator & aggregation (official ToT code):** Rather than calibrated probabilities, the value prompt asks whether remaining numbers can reach 24 and parses the last line via a hand-chosen weight table (`impossible: 0.001`, `likely: 1`, `sure: 20`) [Slide 83]. Three independent evaluations are summed per candidate state (e.g., `sure (20) + likely (1) + sure (20) = 41`), and the top $b = 5$ highest-scoring candidate states are retained [Slide 84].
* **Game of 24 results (GPT-4, 100 hard problems, Table 2 §4.1; differing inference budgets):**

| Method | Success Rate (%) |
| :--- | :---: |
| **IO** | 7.3% [Slide 22] |
| **CoT** | 4.0% [Slide 22] |
| **CoT-SC (100 samples)** | 9.0% [Slide 22] |
| **ToT (breadth 1)** | 45.0% [Slide 22] |
| **ToT (breadth 5)** | **74.0%** [Slide 22] |

#### Graph of Thoughts (GoT)
**Graph of Thoughts (Besta et al., AAAI 2024)** generalizes trees to arbitrary directed graphs by adding **aggregation** (merging content across distinct reasoning branches) and **refinement**, allowing information to flow between dependent subproblems [Slides 23–25, 87].
* **Illustrative sorting workflow:** Split an input list, sort sublists independently, then prompt an LLM to **merge** two sorted sublists into a new candidate (the official 32-number graph samples 10 merges) [Slides 23–25, 85]. Crucially, aggregation combines thought *content* rather than adding parent scores—each merged output $y$ is scored afresh against input $x$ by code using digit-count mismatches plus adjacent descents (lower is better) [Slides 85–86]:

$$
E(y; x) = \sum_{d=0}^{9} \bigl|c_y(d) - c_x(d)\bigr| + \sum_{j=1}^{|y|-1} \mathbf{1}[y_j \gt y_{j+1}]
$$

  After selecting the lowest-error merge (e.g., Candidate A with 1 descent $\implies E = 1$; Candidate B with extra `6` and missing `7` $\implies E = 2$; Candidate C with 0 errors $\implies E = 0$, kept), GoT samples repair steps and rescores [Slide 86].
* **Empirical gains (ChatGPT-3.5, 100 inputs per configuration, Figures 5–6 §7.2):**
  * *128-number sorting:* GoT achieves **$\approx 62\%$ lower median error** (index $\approx 38$ vs. ToT $= 100$) and **$\gt 31\%$ lower cost** than ToT [Slides 26, 100].
  * *32-element set intersection (exact success rate):* `IO: 7%`, `CoT: 6%`, `ToT2 (deeper, narrower): 29%`, `ToT: 31%`, **`GoT: 43%`** [Slide 100].

#### Stream of Search (SoS) & Learned Search Dynamics
Instead of orchestrating an external tree controller at inference time, **Stream of Search (Gandhi et al., COLM 2024)** and **Searchformer (Lehnert et al., COLM 2024)** serialize the entire search process—including dead ends and backtracking moves—into a single token stream so a causal LM internalizes search dynamics [Slides 27–31, 88].
* **Serialized trace mechanics (Countdown `24:[4, 6, 7, 8]`):** The trace explicitly emits `Current State`, `Exploring Operation`, `Generated Node #0,0`, `Moving to Node ...`, `No Solution`, and return moves (e.g., returning from `#0,0,0` to `#0,0` after `24+15=39` and `24-15=9` fail, then finding `8-7=1` and `24*1=24 -> Goal Reached`) [Slides 27–29]. Backtracking appends tokens; earlier failed attempts remain visible in context [Slide 28].
* **Full-trace causal LM training:** Train a 250M GPT-Neo from scratch (4,096-token context) on 500,000 synthetic traces from 12 heuristic DFS/BFS strategies (~57% solve rate), keeping **every token**—including failed explorations and recovery moves after `No Solution`—in the cross-entropy loss [Slide 30]:

$$
\mathcal{L}_{\text{SoS}}(\theta) = -\mathbb{E}_{z \sim \mathcal{D}_{\text{SoS}}} \left[ \sum_{t=1}^{|z|} \log p_\theta(z_t \mid z_{\lt t}) \right]
$$

* **Policy improvement after trace pretraining:** Improve the pretrained SoS policy via (1) **STaR / Expert Iteration** (sample traces, filter to verified solutions, refit the same next-token loss) or (2) **APA / Reward Optimization** (reward valid solutions while penalizing extra search expansions for efficiency) [Slide 31].
* **Game of 24 results (seen targets, new inputs, 10,000 test problems; 250M model, 500k examples, same gradient steps for OP vs. SoS; Table 1 Appendix D):**

| Training Regime | Accuracy (%) | Notes |
| :--- | :---: | :--- |
| **Optimal-Path training (OP)** | 25.73% | Trained only on final solution paths [Slide 32] |
| **Stream of Search (SoS)** | 51.27% | **+25.54 pp** over OP from training on full search traces [Slide 32] |
| **SoS + STaR** | 55.59% | Additional self-training on verified model traces [Slides 31–32] |
| **SoS + APA** | **56.52%** | Reward optimization for correct, efficient search [Slides 31–32] |

---

### 3. Environment-Grounded Search: Real Actions, Resets & Side Effects

When an agent searches inside an executable environment rather than pure text, each branch expansion executes real actions and conditions on genuine environment feedback [Slides 3, 34–37, 78]:
* **Formal proof search (`DeepSeek-Prover-V1.5`, Xin et al., ICLR 2025, Figure 2):** Generates proof continuations against the Lean prover, retains steps Lean verifies, and uses **truncate-and-resume** when Lean reports an error—restarting search from the last checked proof state [Slide 34].
* **Interactive reasoning & acting (`LATS`, Zhou et al., ICML 2024):** Unifies reasoning, acting, and tree planning so every tree expansion acquires and conditions on live environment observations [Slide 35].
* **Web agent tree search (`Koh et al., 2024 / TMLR 2025`):** Runs best-first search over real website states (e.g., opening Hotel A to discover a non-refundable rate, then returning to try Hotel B with free cancellation) [Slides 36–38].
  * *5-step agent benchmark gains (Table 2, §4.2):* Search improves **VisualWebArena (GPT-4o + SoM)** from **18.9% $\to$ 26.4%** and **WebArena (GPT-4o)** from **15.0% $\to$ 19.2%** [Slide 40].

#### The Three Costs of Acting During Search
Unlike a pure in-memory game simulator, branching in real environments introduces severe operational hazards [Slides 39–42, 78]:
1. **Expensive backtracking (`reset and replay`):** Exploring a second branch requires an explicit environment operation—resetting to the initial state and replaying the entire action prefix [Slide 39].
2. **Latency amplification:** Every expanded branch adds tool calls, page/environment waits, and extra LLM calls [Slides 40–41, 78].
3. **Irreversible side effects & hidden server state:** Visual state can hide mutated backend state. For example, navigating `Checkout form (Server: no order)` $\xrightarrow{\text{Submit order}}$ `Order confirmed (Server: order exists)` $\xrightarrow{\text{Browser Back}}$ `Checkout form (Server: order exists)` leaves the UI looking identical while the world state has permanently changed [Slides 41–42, 78].

---

### 4. World Models: Predicting Consequences Before Acting

To avoid paying the latency and side-effect cost of executing every candidate branch in the real environment, **world models** simulate action outcomes before committing to an action [Slides 3, 42, 44–45, 79].

#### Verifier vs. World Model
* **Verifier:** Takes an *observed execution* and predicts *correctness / success* [Slide 44].
* **World Model:** Takes the *current state + proposed action* and predicts the *next state (and/or reward)*—analogous to Ha & Schmidhuber (NeurIPS 2018) training a controller inside a learned VizDoom simulator ("dream") before deploying in the real game, and MuZero planning with a learned dynamics model [Slides 44–45].

#### Four World-Model Paradigms for Agents
1. **Natural-language state prediction (`RAP`, Hao et al., EMNLP 2023):** Separates using the LLM to propose an action from prompting it as a world model to predict the resulting state change [Slide 46].
2. **Simulated web lookahead (`WebDreamer`, Gu et al., 2024/2025):** Follows a three-step **Propose $\to$ Simulate $\to$ Execute** cycle [Slides 47–49, 89]:
   * Propose candidate browser actions (e.g., `Click Office Products`, `Click Electronics`, `Type "Disk"`).
   * Imagine predicted page changes and score each trajectory (`0.4`, `0.8`, `0.1`).
   * Execute only the top-scoring real action (`Click Electronics`), observe the true browser page, and **replan** from the grounded observation [Slides 47–49, 89].
   * *Horizon degradation (`WebDreamer` Fig. 5, GPT-4o on Online-Mind2Web):* Compounding simulation errors cause longer imagined horizons to underperform one-step lookahead (and an imagined next click may not exist on the real page): **Reactive Agent = 26%**, **Planning Horizon 1 = 37%**, **Horizon 2 = 32%**, **Horizon 3 = 32%** [Slides 50, 79].
3. **Learned execution dynamics (`Code World Model / CWM`, Meta FAIR CodeGen Team, 2025):** A 32B open-weights LLM trained to predict how Python statements modify local variables (e.g., `n = 0` $\to$ `{"n": "0"}` using structured `<|line_sep|>`, `<|action_sep|>`, `<|frame_sep|>` execution traces) and how Docker commands/edits change environment output [Slides 51–52].
   * *Training pipeline (Fig. 1):* General Pre-training (8T tokens, 8k context) $\to$ Code World Modeling Mid-training (5T tokens, 131k context) $\to$ SFT Instruction & Reasoning (100B tokens, 32k context) $\to$ Joint Agentic & Reasoning RL (172B tokens, 131k context) [Slide 51].
4. **Executable transition programs (`WorldCoder`, Tang et al., NeurIPS 2024; `GIF-MCTS`, Dainese et al., NeurIPS 2024):** The LLM writes and iteratively revises an executable Python simulator `transition(state, action) -> (next_state, reward)` that a planner executes cheaply at high speed; correctness must generalize beyond observed examples [Slide 53].

| Representation | Representative Systems | Primary Risk |
| :--- | :--- | :--- |
| **Natural-language consequences** | RAP, WebDreamer | Plausible-sounding but factually incorrect futures [Slide 54] |
| **Learned execution dynamics** | CWM | Prediction errors and distribution shift [Slide 54] |
| **Executable transition program** | WorldCoder, GIF-MCTS | A wrong synthesized rule becomes a fast, confident wrong simulator [Slide 54] |

---

### 5. Task Decomposition, Recursive Execution & Dependency Graphs

Whereas repeated sampling runs parallel candidate attempts on the *same* complete task and selects/synthesizes a winner, **task decomposition** splits work into **complementary subtasks** with explicit dependencies whose outputs must be combined [Slide 56].

#### Recursive Decomposition: RLM & RAO
* **Recursive Language Models (`RLM`, Zhang, Kraska & Khattab, 2025/2026):** Treats an ultra-long prompt as external data (`prompt = long_document`) inside a **persistent Python REPL** [Slides 57–58, 90]. The root model writes code to inspect, filter, split, and compute over the corpus, spawning recursive `LM(snippet)` subcalls on selected slices (sequential in the evaluated implementation) and programmatically combining structured results [Slides 57–58, 60, 90].
  * *Benchmarks (Table 1; GPT-5 root, GPT-5-mini subcalls):*
    * **BrowseComp-Plus (6–11M tokens, Accuracy %; Direct GPT-5 exceeded context window):** Compaction `70.5%`, REPL only `88.0%`, RLM depth 1 `91.3%`, OpenCode + offload `94.0%` [Slide 59].
    * **OOLONG-Pairs (32K tokens, Answer-set F1 %):** Direct GPT-5 `0.1%`, REPL only `43.9%`, RLM depth 1 `58.0%`, **RLM depth 3 `76.0%`** [Slide 59].
  * *Depth caveat:* Deeper recursion is not universally better—on **CodeQA**, `Qwen3-Coder` scored **66%** with the REPL alone versus **44%** at recursion depth 3 [Slide 60].
* **Recursive Agent Optimization (`RAO`, Gandhi et al., 2026):** Trains copies of a **shared agent policy** to learn *when* to delegate, *what* subtask/context/output format to pass, and how to aggregate returned results using asynchronous subcalls (`await asyncio.gather(launch_subagent(...))`) [Slides 61–62].
  * *Benchmarks (same backbone per benchmark, 256K eval context; Tables 1–3):*
    * **TextCraft-Synth (Success %):** Trained single agent `73%` $\to$ RAO **`96%`**; wall-clock time on jointly solved hard tasks dropped from **`180.0 s` $\to$ `73.3 s`** because independent crafting branches ran in parallel [Slides 63–64].
    * **Oolong-Real (Avg. reward):** Single agent `0.203` $\to$ RAO **`0.320`** (learned to spawn one layer of workers over separate transcript chunks) [Slides 63–64].
    * **DeepDive (Multi-hop web research, Success %):** Single agent `24%` $\to$ RAO **`40%`**, *but* wall-clock time on jointly solved tasks **increased from `13.3 s` $\to$ `233.0 s`** because later searches depended sequentially on earlier findings [Slides 63–64].

#### Planner & Dependency Graphs: LLMCompiler, MACU & CAID
Explicit dependency graphs (DAGs) expose which subtasks have satisfied inputs and can execute concurrently [Slides 65–68]:
* **LLMCompiler (Kim et al., ICML 2024; related: HuggingGPT, Shen et al., NeurIPS 2023):** A Function Calling Planner emits a task DAG with symbolic variable dependencies (e.g., `$1 = search(Microsoft Market Cap)`, `$2 = search(Apple Market Cap)`, `$3 = math($1 / $2)`, `$4 = llm($3)`); a **Task Fetching Unit** dynamically dispatches each task to parallel executors as soon as its required inputs resolve [Slide 65].
* **MACU — Multi-Agent Computer Use (Koh, Salakhutdinov & Fried, 2026):** A Manager initializes and continuously **replans a mutable task DAG** inside a Scheduler Loop, dispatching ready subtasks to parallel Computer-Use Agent (`CUA 1..N`) subagents running on an isolated **Virtual Machines Pool (`VM 1..N`)**, inspecting finished workers in a Follow-Up Loop (`"continue"` with updated instructions or `"done"`), and synthesizing final deliverables [Slides 66–69].
  * *Four-benchmark evaluation (`Qwen3.6-27B` workers, Appendix Slide 94 & Slide 70):*

| Benchmark | Single Agent (Succ. / Med. Time) | MACU + Qwen Manager | MACU + Opus 4.6 Manager |
| :--- | :---: | :---: | :---: |
| **OSWorld** | 43.8% / 26.6 min | 44.9% / 14.2 min | **48.5%** / 21.4 min [Slide 94] |
| **Online-Mind2Web** | 52.2% / 18.5 min | 52.4% / 23.6 min | **55.6%** / 33.6 min [Slide 94] |
| **WebTailBench-v2** | 20.8% / 39.0 min | 23.8% / 61.0 min | **29.5%** / 55.2 min [Slide 94] |
| **Odysseys** | 8.5% / 162.4 min | 32.0% / 116.3 min | **34.0%** / **110.3 min** [Slides 70, 94] |

* **CAID — Asynchronous Software Engineering Agents (Geng & Neubig, 2026):** A central Manager performs dependency-aware task delegation across asynchronous Engineer subagents, each isolated in its own **`git worktree`** where it performs implementation, executable self-verification, and `git commit`; the Manager runs `git merge` and final integration/test review [Slides 71–72, 80]. Adding more parallel engineers raises dollar cost and requires effective task assignment and clean integration (shown for $N \in \{2, 4, 8\}$ engineers on Commit0-Lite and PaperBench) [Slide 95].

| System Dimension | MACU (Computer Use) | CAID (Software Engineering) |
| :--- | :--- | :--- |
| **Worker state** | Partially observed computer (VM) | Repository in an isolated `git worktree` [Slide 73] |
| **Dependencies** | Mutable task DAG | Dependency-aware assignments [Slide 73] |
| **Handoff** | Findings, files, retained observations | Commits, `git merge`, executable tests [Slide 73] |
| **Primary failure mode** | Missing context or incompatible state | Merge conflicts and broken integration [Slide 73] |

#### Critical-Path Bottleneck (Amdahl's Law)
Parallel delegation cannot reduce wall-clock runtime below the **critical path** (longest dependent task chain plus coordination and integration overhead) [Slides 74, 80]. For synthetic tasks A (4 min), B (3 min), and C (2 min), serial execution takes `9 min`, whereas parallel execution takes `4 min + coordination` [Slide 74].

## Data Science & Engineering Takeaways
* **When to use these techniques:**
  * Use **explicit tree/graph search (ToT, GoT)** when intermediate states are compact, verifiable or easily scored, and subproblems decompose into mergeable artifacts (e.g., algorithmic puzzles, sorting/set aggregation where GoT cuts error by $\approx 62\%$ and cost by $\gt 31\%$ over ToT) [Slides 21–26, 85–86, 100].
  * Use **full-trace search training (`SoS` + `STaR`/`APA`)** when you can generate synthetic search traces and want the model to internalize backtracking without an external inference-time tree controller (`+25.54 pp` over optimal-path training on Game of 24) [Slides 30–32].
  * Use **environment-grounded search with checkpointing (`truncate-and-resume`)** in deterministic, cheaply resettable or verifiable sandboxes like proof assistants (`DeepSeek-Prover-V1.5` in Lean) or read-only/sandboxed web environments [Slides 34, 40].
  * Use **one-step world-model lookahead (`WebDreamer`)** when real environment actions are slow or risky, grounding every step by executing one real action and replanning from the observed state [Slides 47–50, 79].
  * Use **REPL-backed recursive decomposition (`RLM`)** or **DAG multi-agent scheduling (`LLMCompiler`, `MACU`, `CAID`)** when inputs exceed context windows (e.g., 6–11M tokens) or when independent work branches exist and state can be cleanly isolated (VMs, `git worktree`s) and merged [Slides 57–59, 65–73, 80].
* **When NOT to use these techniques (Anti-Patterns):**
  * Do **not** run live environment tree search with reset-and-replay across actions with **irreversible side effects** (submitting orders, mutating shared server/database state, sending external API writes) where visual "Back" navigation masks changed world state [Slides 41–42, 78].
  * Do **not** unroll LLM world models for **multi-step open-loop horizons** without intermediate real observations; compounding errors cause accuracy to drop (`WebDreamer`: `37%` at Horizon 1 $\to$ `32%` at Horizons 2–3) [Slides 50, 79].
  * Do **not** assume deeper recursion or more parallel subagents always improve quality or latency: recursion depth 3 degraded `Qwen3-Coder` on CodeQA (`66%` $\to$ `44%`), sequential multi-hop research (`DeepDive`) slowed RAO from `13.3 s` $\to$ `233.0 s`, and short tasks (`Online-Mind2Web`, `WebTailBench-v2`) saw higher median latency under `MACU` [Slides 60, 64, 70, 94].
  * Do **not** port AlphaZero-style MCTS verbatim onto open-ended natural language without handling action-identity drift (regenerated thoughts create distinct nodes rather than revisiting moves) and unreliable local value estimates [Slides 15, 77].
* **Critical Failure Modes & Gotchas:**
  * *Silent state divergence on backtrack:* Resetting browser history or UI view does not roll back backend server mutations; always verify state-recovery semantics before branching [Slides 42, 78].
  * *Confident wrong world models:* Natural-language world models hallucinate plausible futures; synthesized code simulators (`WorldCoder` / `GIF-MCTS`) turn any unverified rule bug into a fast, systematically biased planner [Slide 54].
  * *Integration & handoff breakage:* Parallel workers fail at join boundaries—missing context or incompatible VM state in `MACU`, and merge conflicts or broken cross-module behavior in `CAID`—making integration itself a first-class scheduled task [Slides 72–73, 80].
  * *Uncontrolled subagent cost scaling:* Adding parallel workers (`CAID`) increases token/dollar cost rapidly if task decomposition and critical-path scheduling are poor [Slides 74, 95].
* **Evaluation Criteria:**
  * **Decision lift per unit compute:** Measure whether tree search or world-model simulation improves *final action decisions* enough to justify extra tool calls, LLM invocations, and wall-clock waits [Slides 54, 77, 79].
  * **Joint quality, latency, and cost Pareto curves:** Report success rate alongside **median wall-clock time** and **dollar/token cost** across both parallelizable workloads (e.g., `Odysseys`, `TextCraft-Synth`) and sequentially dependent workloads (e.g., `DeepDive`, `Online-Mind2Web`) [Slides 64, 70, 94–95].
  * **World-model horizon ablation:** Ablate lookahead horizon ($H = 0, 1, 2, 3$) against a reactive baseline rather than evaluating simulation fidelity in isolation [Slides 50, 54, 79].
  * **Recursion depth & integration verification:** Sweep recursion depth per task family (including `REPL-only` depth 0) and gate parallel code/workspace merges on executable integration tests [Slides 59–60, 71–73, 80].

## Key Readings & References
* [JY Koh](https://jykoh.com/) — Guest lecturer and co-author of the Web Tree Search and MACU papers presented in this lecture [Slides 1, 36, 69].
* [Expert Iteration: Thinking Fast and Slow with Deep Learning and Tree Search](https://arxiv.org/abs/1705.08439) — Anthony, Tian & Barber (NeurIPS 2017); establishes the search-guides-policy, policy-guides-search training loop [Slides 13, 91].
* [AlphaGo Zero: Mastering the Game of Go without Human Knowledge](https://www.nature.com/articles/nature24270) — Silver et al. (Nature 2017), Figure 1A; self-play MCTS recording root visit counts and outcomes for policy/value learning [Slides 14, 91, 97].
* [AlphaZero: A General Reinforcement Learning Algorithm That Masters Chess, Shogi, and Go through Self-Play](https://doi.org/10.1126/science.aar6404) — Silver et al. (Science 2018); formalizes MCTS with PUCT selection and joint policy/value losses [Slides 8–12, 15, 91, 98–99].
* [ReST-MCTS*: LLM Self-Training via Process Reward Guided Tree Search](https://arxiv.org/abs/2406.03816) — Zhang et al. (NeurIPS 2024); alternates MCTS* reasoning trace collection with policy and PRM self-training [Slides 91, 96].
* [Tree of Thoughts](https://arxiv.org/abs/2305.10601) — Yao et al. (NeurIPS 2023), Table 2 §4.1; explicit LLM frontier, controller, and heuristic evaluation achieving 74% on Game of 24 [Slides 17–22, 83–84, 91].
* [Graph of Thoughts](https://arxiv.org/abs/2308.09687) — Besta et al. (AAAI 2024), Figures 5–6 §7.2; adds cross-branch aggregation and code-scored repair, cutting 128-number sorting median error by $\approx 62\%$ over ToT [Slides 23–26, 85–87, 91, 100].
* [Stream of Search (SoS)](https://arxiv.org/abs/2404.03683) — Gandhi et al. (COLM 2024), §§4–6, Appendix D Table 1; trains a 250M LM on serialized DFS/BFS traces including failures and backtracking, plus STaR and APA improvement [Slides 27–32, 88, 91].
* [Searchformer: Beyond A*](https://arxiv.org/abs/2402.14083) — Lehnert et al. (COLM 2024); companion serialized search-dynamics training work for structured planning [Slides 88, 91].
* [DeepSeek-R1 (original report, Section 4.2: MCTS)](https://arxiv.org/html/2501.12948v1#S4.SS2) — Cited in the search-and-learning reference appendix for unsuccessful MCTS attempts in LLM reasoning (`v1, 2025`) [Slide 91].
* [DeepSeek-Prover-V1.5](https://arxiv.org/abs/2408.08152) — Xin et al. (2024 / ICLR 2025), Figure 2; environment-grounded proof search with truncate-and-resume from Lean-checked proof states [Slides 34, 92].
* [Language Agent Tree Search (LATS)](https://arxiv.org/abs/2310.04406) — Zhou et al. (ICML 2024); integrates reasoning, acting, and tree planning conditioned on environment observations [Slides 35, 92].
* [Tree Search for Language Model Agents](https://arxiv.org/abs/2407.01476) — Koh et al. (2024 / TMLR 2025), Table 2 §4.2, §5.4; best-first search over real web states on VisualWebArena and WebArena, analyzing reset/replay and side-effect limits [Slides 36–42, 92].
* [MuZero: Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model](https://www.nature.com/articles/s41586-020-03051-4) — Schrittwieser et al. (Nature 2020); foundational learned-dynamics world model for tree planning [Slides 44, 92].
* [Reasoning via Planning (RAP): Reasoning with Language Model is Planning with World Model](https://aclanthology.org/2023.emnlp-main.507/) — Hao et al. (EMNLP 2023); prompts the LLM as a world model to predict state transitions separately from action proposals [Slides 46, 54, 92].
* [WebDreamer: Model-Based Planning for Web Agents](https://arxiv.org/abs/2411.06559) — Gu et al. (2024/2025), Figs. 1c, 2, 5; proposes, simulates, and executes one web action before replanning, demonstrating one-step horizon optimality on Online-Mind2Web [Slides 41–42, 44, 47–50, 54, 89, 92].
* [CWM: An Open-Weights LLM for Research on Code Generation with World Models](https://arxiv.org/abs/2510.02387) — Meta FAIR CodeGen Team (2025), Figs. 1 & 3; 32B open-weights model trained to predict Python variable state traces and Docker execution outputs [Slides 51–52, 54, 92].
* [WorldCoder](https://arxiv.org/abs/2402.12275) — Tang, Key & Ellis (NeurIPS 2024); uses an LLM to synthesize and revise executable Python transition simulators for planning [Slides 53–54, 92].
* [Generating Code World Models with Large Language Models Guided by Monte Carlo Tree Search](https://arxiv.org/abs/2405.15383) — Dainese et al. (NeurIPS 2024; `GIF-MCTS`); synthesizes executable code world models guided by MCTS [Slides 53–54, 92].
* [Recursive Language Models](https://arxiv.org/abs/2512.24601) — Zhang, Kraska & Khattab (2025/2026), §4, Table 1; externalizes long prompts into a persistent REPL with recursive subcalls on BrowseComp-Plus, OOLONG-Pairs, and CodeQA [Slides 57–60, 90, 93].
* [Recursive Agent Optimization](https://arxiv.org/abs/2605.06639) — Gandhi et al. (2026), §§4–5, Tables 1–3; trains a shared policy to learn asynchronous recursive delegation across TextCraft-Synth, Oolong-Real, and DeepDive [Slides 61–64, 93].
* [ADaPT: As-Needed Decomposition and Planning with Language Models](https://aclanthology.org/2024.findings-naacl.264/) — Prasad et al. (Findings NAACL 2024); listed in the decomposition and coordination references [Slide 93].
* [HuggingGPT](https://proceedings.neurips.cc/paper_files/paper/2023/hash/77c33e6a367922d003ff102ffb92b658-Abstract-Conference.html) — Shen et al. (NeurIPS 2023); cited alongside LLMCompiler for task-planning over modular tools [Slides 65, 93].
* [LLMCompiler: An LLM Compiler for Parallel Function Calling](https://proceedings.mlr.press/v235/kim24y.html) — Kim et al. (ICML 2024); compiles tool-use plans into a dependency DAG dispatched dynamically by a Task Fetching Unit [Slides 65, 93].
* [Multi-Agent Computer Use (MACU)](https://arxiv.org/abs/2606.01533) — Koh, Salakhutdinov & Fried (2026); manager maintains a mutable task DAG dispatching parallel CUA subagents over a VM pool, evaluated on OSWorld, Online-Mind2Web, WebTailBench-v2, and Odysseys [Slides 66–70, 73, 93–94].
* [CAID: Effective Strategies for Asynchronous Software Engineering Agents](https://arxiv.org/abs/2603.21489) — Geng & Neubig (2026); dependency-aware manager delegating to asynchronous engineers in isolated `git worktree`s with merge and integration verification [Slides 71–73, 93, 95].
* [Discriminative World Models for Web Agents](https://arxiv.org/abs/2609.02885) — Li et al. (2026); listed as further reading in the decomposition/world-model references [Slide 93].

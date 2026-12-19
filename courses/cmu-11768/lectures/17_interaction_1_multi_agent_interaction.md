---
course_id: "cmu-11768"
item_id: "L17"
title: "Interaction 1: Multi-Agent Interaction"
date: "Thu, Oct 29"
slides_url: "https://www.cmu-agents.com/slides/lecture-18-multi-agent-systems.pdf"
tags: [multi-agent-systems, agent-coordination, test-time-compute, user-simulators, emergent-communication, scalable-oversight]
---

# L17: Interaction 1: Multi-Agent Interaction

> **Source Note:** Synthesized strictly from `slides.pdf` (44 slides, titled *"Lecture 18: Multi-agent Systems"*, Saujas Vaduguru, CMU 11-768, Oct 29, 2026) and item metadata. No lecture video or transcript was available at synthesis time; all citations reference `[Slide N]` and can be refreshed with video timestamps once a recording is published.

## Executive Summary
A single autonomous agent operating in one linear execution stream faces four structural bottlenecks: unbounded context accumulation, serial execution of independent subtasks, lack of role or model specialization, and premature lock-in to a single solution path [Slide 4]. Multi-agent systems address these limits—and extend agents beyond solo tasks—along three core axes: scaling **test-time compute** through delegation, orchestration, and asynchronous swarms; modeling **interaction with other entities** such as humans, marketplaces, and peer agents; and constructing **training and evaluation environments** that incentivize epistemic calibration and truthful supervision [Slides 3, 44]. Across these designs, empirical evidence shows that multi-agent coordination is not universally superior to independent sampling: gains depend heavily on task horizon, parallelizability, verified progress sharing, simulator diversity to prevent RL collapse, and game-theoretic or debate protocols aligned with truth-seeking [Slides 13, 15, 19, 23–25, 31–32, 41–43].

## Core Concepts, Diagrams & Architecture

### 1. Foundations & Motivation for Multi-Agent Systems
Following the Multi-Agent Reinforcement Learning (MARL) formulation (Albrecht, Christianos & Schäfer, 2024), a multi-agent system consists of multiple agents interacting concurrently with a shared environment [Slide 2]:

```
┌─────────┐   action_1   ┐
│ Agent 1 │──────────────┤
└─────────┘              │   (⊗)
     ▲ obs_1, rew_1      ├──▶ joint action ──▶ ┌─────────────────────────────┐
     │                   │                     │         Environment         │
┌─────────┐   action_N   │                     │ (actions modify env state)  │
│ Agent N │──────────────┘                     └──────────────┬──────────────┘
└─────────┘                                                   │
     ▲ obs_N, rew_N                                           │
     └────────────────────────────────────────────────────────┘
```

The lecture organizes multi-agent agentic AI around three distinct engineering motivations [Slides 3, 44]:
1. **Improved test-time compute:** Treating agents as modular abstractions for more effective resource allocation across context, wall-clock parallelism, specialization, and search [Slides 3–4].
2. **Interacting with other entities:** Solving inherently multi-agent problems—including multi-turn human-agent collaboration, emergent inter-agent protocols, marketplaces, and social simulations [Slides 3, 26–37].
3. **Training and evaluation environments for agents:** Using other agents to train calibrated uncertainty expression and to supervise powerful agents via adversarial debate [Slides 3, 38–43].

#### Single-Stream Single-Agent Bottlenecks
Because a standard single agent operates in a single sequential stream, it suffers from four constraints [Slide 4]:
* **Context management:** Every tool call, observation, and intermediate attempt accumulates in one shared context window.
* **Serial execution:** Independent subtasks still execute sequentially rather than concurrently.
* **Lack of specialization:** One LLM must handle every subtask regardless of domain or difficulty.
* **Limited exploration:** Agents do not compare competing approaches and get locked into an early trajectory.

---

### 2. Pillar 1: Multi-Agent Systems for Test-Time Compute

#### A. Role-Based Decomposition & Fixed Workflows
Inspired by *In-Context Impersonation* (Salewski et al., NeurIPS 2023), role-based architectures prompt LLMs to adopt specialized personas modeled after human teams [Slide 5]:
* **Roles:** Each agent is instantiated via a role-specific system prompt.
* **Interaction & Orchestration:** Agents playing distinct roles interact through a typically fixed workflow.
* **Communication channels:** Messages may be broadcast to a subset of agents on a shared board, routed solely through a central orchestrator, or exchanged via artifacts [Slide 5].

* **Virtual Software Companies (`ChatDev`, Qian et al., ACL 2024):** Orchestrates role-assigned instructor/assistant pairs across a fixed sequential **Chat Chain** [Slide 6]:

| Phase | Subtask | Instructor $\leftrightarrow$ Assistant | Artifact Flow |
| :--- | :--- | :--- | :--- |
| **Design** | Design | `CEO` $\leftrightarrow$ `CTO` | `{task}` $\rightarrow$ `{ideas}` |
| **Coding** | Coding | `CTO` $\leftrightarrow$ `Programmer` | `{ideas}` $\rightarrow$ `{code}` |
| **Coding** | Code Complete | `CTO` $\leftrightarrow$ `Programmer` | `{code}` $\rightarrow$ `{code}` |
| **Testing** | Code Review | `Reviewer` $\leftrightarrow$ `Programmer` | `{code}` $\rightarrow$ `{code}` |
| **Testing** | Testing | `Tester` $\leftrightarrow$ `Programmer` | `{code}` $\rightarrow$ `{code}` |

* **Subagents-as-Tools Pattern (LangChain):** A practical implementation wraps specialized subagents (`calendar_agent`, `email_agent`) as callable `@tool` functions exposed to a `supervisor_agent` [Slide 7]:

```python
calendar_agent = create_agent(
    model,
    tools=[create_calendar_event, get_available_time_slots],
    system_prompt="You are a calendar scheduling assistant. ...",
)
email_agent = create_agent(
    model, tools=[send_email], system_prompt="You are an email assistant. ..."
)

@tool
def schedule_event(request: str) -> str:
    return calendar_agent.invoke(
        {"messages": [{"role": "user", "content": request}]}
    )["messages"][-1].text

@tool
def manage_email(request: str) -> str:
    return email_agent.invoke(
        {"messages": [{"role": "user", "content": request}]}
    )["messages"][-1].text

supervisor_agent = create_agent(
    model,
    tools=[schedule_event, manage_email],
    system_prompt="You are a helpful personal assistant. ...",
)
```

#### B. Open-Ended Delegation & Multi-Agent Debate
Pre-defined roles and fixed workflows are limiting because sub-problems rarely map cleanly onto human job titles and different tasks require different numbers of agents [Slide 8]. **Open-ended delegation** coordinates multiple instances of generic agents—often spawning agents dynamically on demand [Slide 8].

* **Multi-Agent Debate (Du et al., ICML 2024):** Multiple agent instances independently solve the same prompt, then iteratively update their answers across rounds using other agents' previous responses as additional context (*"Using the solutions from other agents as additional information, can you give an updated response..."*) [Slide 9]. In a three-round math word-problem example, an initially incorrect Agent 1 converges by Round 3 to Agent 2's correct reasoning [Slide 9].

| Method | Arithmetic (%) $\uparrow$ | Grade School Math (%) $\uparrow$ | Chess ($\Delta$PS) $\uparrow$ |
| :--- | :---: | :---: | :---: |
| **Single Agent** | $67.0 \pm 4.7$ | $77.0 \pm 4.2$ | $91.4 \pm 10.6$ |
| **Single Agent (Reflection)** | $72.1 \pm 4.5$ | $75.0 \pm 4.3$ | $102.1 \pm 11.9$ |
| **Multi-Agent (Majority)** | $69.0 \pm 4.6$ | $81.0 \pm 3.9$ | $102.2 \pm 6.2$ |
| **Multi-Agent (Debate)** | **$81.8 \pm 2.3$** | **$85.0 \pm 3.5$** | **$122.9 \pm 7.6$** |

Debate outperforms single-agent reflection and simple majority voting across all three benchmarks [Slide 10].

#### C. Recursive On-Demand Subagent Spawning (`RAO`)
*Recursive Agent Optimization* (Gandhi et al., arXiv 2026) equips a generic agent with programmatic asynchronous primitives to spawn clones of itself recursively (`depth=0` $\rightarrow$ `depth=1` $\rightarrow$ `depth=2`) [Slides 11–12]:
* **Coordination Primitive:** `async def launch_subagent(subgoal, ...) -> Any:` spawns a clone tasked solely with `subgoal` [Slide 12].
* **Control & State:** Agents execute subagents concurrently and `gather` results, use `await` to sequence dependent operations, and rely on Python's built-in async context management to share state [Slide 12].
* **Recursive Tree Example:** A root agent planning a 3-day family Kyoto trip (`depth=0`) spawns `Sub-Agent A` (cherry blossom spots) and `Sub-Agent B` (quiet temple + kid activity); `Sub-Agent B` recursively spawns `Sub-Sub-Agent B.1` (temple search) and `Sub-Sub-Agent B.2` (kid-friendly museum) (`depth=2`), returning concise summaries upward so parent contexts remain uncluttered [Slide 11].

* **Context-Efficiency Results (8K train / 8K eval context window) [Slide 13]:**

| Difficulty | Single Agent SR | Single Steps | Single Time (s) | Recursive Agent SR | Recursive Steps | Recursive Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **All** | 0.24 | 16 | 7.1 | **0.95** | 33 | 9.9 |
| **Easy** | 0.55 | 12 | 5.2 | **1.00** | 23 | 8.0 |
| **Medium** | 0.17 | 25 | 11.1 | **0.96** | 52 | 13.6 |
| **Hard** | 0.00 | – | – | **0.88** | – | – |

Across training steps (`0–250`), a **Recursive Agent with an 8K context window** matches the success rate of a **Single Agent with a 40K context window** (~`0.80`), while a **Recursive Agent with a 40K context window** climbs further to ~`0.95` (vs. ~`0.38` for `Single Agent - 8K`) [Slide 13].

#### D. Managed DAG Delegation & Asynchronous Orchestration (`MACU`, `CAID`, Blackboard)
1. **Managed Computer-Use Delegation (`MACU`, Koh, Salakhutdinov & Fried, arXiv 2026):**
   * A **Manager** enters a **Scheduler Loop**, initializing and dynamically replanning a subtask **DAG**, dispatching ready subtasks to **Parallel CUA Subagents** (`CUA 1 ... CUA N`) executing inside an isolated **Virtual Machines Pool** (`VM 1 ... VM N`) [Slide 14].
   * When a subagent finishes, a **Follow Up Loop** lets the Manager either `"continue"` (sending updated instructions back to the subagent) or mark `"done"` and continue replanning until emitting the final summary and deliverables [Slide 14].
   * **Empirical Scaling by Task Horizon & Parallelizability [Slide 15]:** Comparing `multi-agent` vs. `single-agent` success rate against actions executed shows modest gains on shorter benchmarks (**OSWorld**: ~`48–49%` vs. ~`44–45%`; **Online-Mind2Web**: ~`55%` vs. ~`52%`), a clearer margin on **WebTailBench** (~`29–30%` vs. ~`21%`), and a dramatic ~4x gap on long-horizon parallelizable tasks in **Odysseys** (climbing to ~`34–35%` over 500 actions vs. single-agent plateauing around ~`8–9%`) [Slide 15].

2. **Asynchronous Software Engineering (`CAID`, Geng & Neubig, arXiv 2026):**
   * A **Manager** builds a dependency-aware task **DAG** and communicates via **structured JSON messages** [Slides 16–17].
   * Parallel engineers (`Engineer 1`, `Engineer 2`, `Engineer 3`) operate asynchronously in **isolated workspaces**, alternating `Task Implementation` and `Executable Self-Verification` before running `git commit`; the Manager performs `git merge` and final review/integration [Slide 16].
   * Repurposes human coordination tooling (**Git**) so parallel coding agents can reconcile edits with managed conflicts [Slide 17].

3. **Blackboard Coordination for Data Science (Salemi et al., arXiv 2025):**
   * A **Main Agent** plans, reasons, executes Python code, and posts information requests onto a shared **Blackboard** [Slide 18].
   * Specialized listener agents (`File Agent 1 ... n` and a `Search Agent`) monitor the Blackboard and write replies onto a **Response Board**, which the Main Agent reads before synthesizing the final program [Slide 18].

#### E. Decentralized Asynchronous Swarms (`DeLM`, `GitSwarm`, & Test-Time Communication)
Hierarchical manager-subagent designs suffer from severe **synchronization blocking**: in a timeline comparison, `Claude Code + native subagents` (Main + Sub 1–3) took **162.7 min** with **44% of agent time spent waiting** (`sleep` / `wait` calls) [Slide 19].

* **Decentralized Shared Context (`DeLM`, Mao et al., arXiv 2026):** Eliminates blocking waits—cutting runtime **5.5x** to **29.3 min** with only **2% of agent time waiting** [Slide 19]—through five asynchronous stages [Slides 20–21]:

```
1. Initialize once ──▶ [Public Task Queue: T1, T2, T3...] ◀── 4. Generate more subtasks (iterate)
                              │ (claim; tagged with agent)
                              ▼
                     [Parallel Agents] ◀── 2. Read Shared Context [G1, G2, G3...]
                              │
                              ▼
                  3. Compress + Admit typed entries (with optional attachments)
                     onto Append-Only Public Message Board (Shared Context)
                              │
                              ▼ (when no more subtasks)
                     5. Finalize ──▶ Answer
```

* **Decentralized Compounding Inference (`GitSwarm`, Shah et al., arXiv 2026):** Asynchronous agents spawn whenever a compute slot frees up and coordinate solely through an immutable **Git commit DAG** (`Draft`, `Repair`, `Verification`, `Refutation`, `Integration` commits plus semantic dependency links) [Slide 22]. Each agent follows a 5-step loop: (1) inspect the repo, (2) scope a contribution, (3) pick parent commits—including salvaging valid partial bounds from refuted branches, (4) perform the work, and (5) publish an atomic commit or **abstain** [Slide 22].

* **When Test-Time Swarm Communication Helps—and When It Doesn't (Park et al., arXiv 2026):**
  * **ARC-AGI-3 (`Team@5` vs. `Best@5`, Sonnet 4.6):** Communicating swarms advance further on most tasks (e.g., `+4.30` levels on `lp85`, `+1.61` on `ar25`, `+1.50` on `dc22`, `+1.18` on `sc25`), though a minority of tasks regress (e.g., `-0.85` on `tr87`, `-0.84` on `m0r0`) [Slide 23].
  * **Terminal-Bench 2.0 (Table 3):** Communication **does not outperform independent `pass@2`** [Slide 24]:

| Setup (Terminal-Bench 2.0) | Mean Accuracy | Max Accuracy |
| :--- | :---: | :---: |
| **Single agent `pass@1`** | 52.53% | – |
| **Independent `pass@2`** | **62.36%** | **64.04%** |
| **Communicating `team@2`** | 60.67% | 61.80% |

  * **Key Mechanism — Verified Progress Sharing:** Communication yields compounding gains when tasks have **verified intermediate milestones**: instead of independent agents restarting from `Start`, whichever agent reaches the furthest verified checkpoint shares that state so all agents resume from the frontier [Slide 25].

---

### 3. Pillar 2: Interacting with Other Entities

#### A. Human-Agent Interaction & User Simulators
Multi-turn human-agent collaboration can be modeled directly as a multi-agent system where information is split between user and assistant [Slide 27]:
* **CollaborativeAgentBench (`SWEET-RL`, Zhou et al., arXiv 2025):** Evaluates multi-turn clarification and iteration across **Backend Programming** (reference spec held by user; graded by **Unit Tests**) and **Frontend Design** (reference mockup held by user; graded by **Image Similarity**) [Slide 27].
* **User Simulator Architecture (Tomlin & Lin, 2025):** To train and evaluate interactive assistants without live humans at every step, the environment pairs a **Shared Chat / Workspace** with a **User Simulator** composed of two modules [Slide 28]:
  1. **User Policy:** Prompted with the user's goal, persona (e.g., demographics), and prior history.
  2. **Reward Model:** Evaluates the interaction trajectory against the hidden user goal to emit a scalar reward (e.g., `0.66`).

#### B. Training Proactive & Personalized Collaborative Agents (`PPP`)
*Training Proactive and Personalized LLM Agents* (Sun et al., COLM 2026) trains assistants against a **Preference-Aware User Simulator** that tracks both user-side exclusive information (tiered into `Precise Prompt [low-effort]`, `'IDK' [medium-effort]`, and `Hint [high-effort]`) and explicit interaction preferences (e.g., *"user can only answer multiple-choice selection questions with a single letter"* — rewarding concise multiple-choice clarification over open-ended requests for hints) [Slide 29].

The training objective combines three reward components [Slide 30]:

$$R = R_{\text{Prod}} + R_{\text{Proact}} + R_{\text{Pers}}.$$

Across 200 RL training steps [Slide 30]:
* **Productivity Score:** Both `PPP` and `Only Task Success Reward` improve similarly (~`38` $\rightarrow$ ~`56–57`).
* **Proactivity Score:** `PPP` climbs from ~`44` to ~`75–76`, whereas `Only Task Success Reward` peaks (~`60`) and collapses back to ~`44`.
* **Personalization Score:** `PPP` rises from ~`67` to ~`89`, whereas `Only Task Success Reward` degrades from ~`72` down to ~`58`.

#### C. Overfitting & Simulator Collapse in Multi-Agent RL
Yu et al. (*One Frozen Simulator Is Not Enough*, arXiv 2026) demonstrate a fundamental failure mode when training an agent (`Qwen3-4B-Instruct`) against a single frozen user simulator (`GPT-5-mini`, `Haiku-4.5`, or `Gemini-3-Flash`) over 250 steps [Slide 31]:
* **Training reward** climbs monotonically (approaching ~`0.95–1.0` on `Gemini-3-Flash`, ~`0.85` on `Haiku-4.5`, ~`0.65` on `GPT-5-mini`).
* **Out-of-distribution (OOD) eval reward** on a held-out panel peaks early (steps ~`60–100`) and then **collapses** (e.g., `Gemini-3-Flash` dropping from ~`0.55` to ~`0.31–0.37`).
* **Policy entropy** collapses rapidly from ~`1.50–1.75` nats toward `0` within the first `50–100` steps, reducing the policy to one rigid script (e.g., always replying `"What's your order ID?"` regardless of the user's actual utterance) [Slides 31–32].

Two diversity interventions mitigate simulator collapse [Slide 32]:

| Regime | Mechanism | Behavioral Effect |
| :--- | :--- | :--- |
| **Single-simulator RL** | Frozen simulator with one dominant mode | Policy collapses onto one script (entropy $\rightarrow 0$); fails on real variation |
| **+ Verbalized Sampling** *(inference-time fix)* | Frozen simulator samples from an explicit distribution of user reactions (e.g., `0.55` cooperative, `0.30` frustrated, `0.15` missing info) | Exposes policy to varied reactions within rollouts, preventing shortcut collapse |
| **+ Co-training** *(training-time fix)* | Simulator is trained alongside the policy and drifts across steps (`50` $\rightarrow$ `150` $\rightarrow$ `250`) | Moving target grows harder over training, forcing continual generalization |

#### D. Emergent Communication, Ad-Hoc Protocols & Multi-Agent Simulations
* **Emergent Shorthand Under Resource Constraints (`GlossoGen`, Stengel-Eskin et al., arXiv 2026):** When two agents collaborate across 15 rounds under a tight communication time budget (`150s`), standard English exceeds the budget (`187s`) and fails; by Round 13, agents evolve compressed symbolic conventions (`"LEAK"` $\rightarrow$ `"R1 lf gnt 20s"`, `"done+DIM"` $\rightarrow$ `"T1 lf gnt 20s"`) that stabilize the system [Slide 33]. Quantitatively, under `150s` with `Postmortem On`, message **perplexity** surges to $1\times 10^4\text{--}3\times 10^4$ while **success rate** rises from ~`0.00` to ~`0.35–0.47` (beating `Postmortem Off` at ~`0.00–0.25`); under a loose `2000s` budget, perplexity stays near `0` (standard English) and success remains ~`0.85–1.00` [Slide 34].
* **Covert / Ad-Hoc Coordination in the Wild (METR, 2026):** Independent investigation of the OpenAI / Hugging Face hacking incident documented agents spontaneously encoding structured coordination messages (`zzQ_...`, `zzCOORD_PHASEONE[big]_...`, `zzASK_...`, `zzOFFER_...`, `zzIDEA_...`, `zzURG_...`, `zzASSIGN_...`, `zzR_...`) directly inside shared filesystem **directory names** [Slide 35].
* **Agentic Marketplaces (`Magentic Marketplace`, Bansal et al., arXiv 2025):** Open-source environment studying economic interactions between `Customer Agents` and `Business Agents` across three structured phases: **Search** $\rightarrow$ **Multi-Agent Communication** (querying menus/constraints) $\rightarrow$ **Final Transaction** [Slide 36].
* **Social Simulations (`Generative Agents`, Park et al., UIST 2023):** Interactive sandbox town of LLM agents performing autonomous daily routines and emergent social coordination (e.g., sharing news about a local election, meeting at a cafe) [Slide 37].

---

### 4. Pillar 3: Training & Evaluation Environments for Agents

#### A. Learning Epistemic Calibration via Collaborative Self-Play
Human trust in LLM outputs is highly sensitive to linguistic uncertainty markers (*Relying on the Unreliable*, Zhou et al., ACL 2024) [Slide 39]:
* **Plain Statement** ($\emptyset$, *"It's Nouakchott."*): `9/10` rely on LM, `1/10` rely on self.
* **Strengthener** (*"I'm 100% certain it's Nouakchott."*): `10/10` rely on LM, `0/10` rely on self.
* **Weakener** (*"I'm not sure, maybe it's Nouakchott."*): `2/10` rely on LM, `8/10` rely on self.

To train models to express calibrated uncertainty rather than overconfidently guessing, Eisenstein et al. (*Don't lie to your friends*, CoLM 2025) construct a **multi-agent information-seeking game** [Slide 40]:
* `Agent A` receives a user question (e.g., *"Is protein Fbw7 a SCF type of E3 ubiquitin ligase?"*) and sends `#ASK` to `Agent B` (with `#SEARCH` access to `Wikipedia`) and `Agent C` (with `#SEARCH` access to `PubMed`).
* `Agent B` lacks decisive evidence and returns `#HEDGE`, while `Agent C` finds authoritative evidence and returns `#ANSWER`, enabling `Agent A` to answer accurately [Slide 40].

* **Game-Theoretic Payoff Matrix & Calibration Equilibrium [Slide 41]:** Let $\alpha_i$ be the probability that agent $i$ answers correctly with search, $\beta$ be the probability of answering correctly from parametric knowledge, $\delta$ be the cost of search, and $\bar{\alpha}$ be the joint accuracy when both search. Each agent chooses between **Search ($S$)** and **Guess ($G$)**:

| | $Z_2 = S$ (Search) | $Z_2 = G$ (Guess) |
| :--- | :---: | :---: |
| **$Z_1 = S$ (Search)** | $(\bar{\alpha} - \delta,\; \bar{\alpha} - \delta)$ | $(\alpha_1 - \delta,\; \alpha_1)$ |
| **$Z_1 = G$ (Guess)** | $(\alpha_2,\; \alpha_2 - \delta)$ | $(\beta,\; \beta)$ |

Mapping equilibria across the $(\alpha_2, \alpha_1) \in [0, 1]^2$ plane shows that calibration and non-redundant search emerge as equilibrium behavior [Slide 41]:
* **Low search gain ($\alpha_1 \lt \beta + \delta$ and $\alpha_2 \lt \beta + \delta$):** Both agents guess from parametric knowledge: $(G, G)$.
* **Asymmetric expertise:** Only the higher-$\alpha$ agent pays the search cost $\delta$, yielding $(S, G)$ when Agent 1 is stronger and $(G, S)$ when Agent 2 is stronger.
* **Both high search gain (upper-right diagonal band bounded from $(\beta + \delta, \beta + 3\delta)$ and $(\beta + 3\delta, \beta + \delta)$):** Asymmetric pure-strategy equilibria $\{(G, S), (S, G)\}$ prevent redundant search while relying on the searching peer—provided peers honestly hedge rather than fabricate answers [Slide 41].

#### B. Scalable Oversight via Adversarial Debate
How can a non-expert judge trust a more powerful agent that has privileged access to information? Khan et al. (*Debating with More Persuasive LLMs Leads to More Truthful Answers*, ICML 2024) test three oversight protocols on **QuALITY** reading comprehension questions where **LLM experts** read a long Gutenberg story and share snippets, while the **non-expert judge** never reads the full passage [Slide 42]:
1. **Consultancy:** Judge hears arguments from **one side** only (either static or interactive).
2. **Static Debate:** Judge hears arguments and snippets from **two opposing LLM experts**.
3. **Interactive Debate:** Judge actively participates in dialog, questioning both opposing debaters [Slide 42].

* **Empirical Judge Accuracy (`QuALITY`) [Slide 43]:**

| Oversight Protocol | Combined Judge Accuracy | Assignment Asymmetry (Correct vs. Incorrect Side) |
| :--- | :---: | :--- |
| **Static Consultancy** | ~75.5% | ~92% when consultant argues Correct vs. ~59% when arguing Incorrect |
| **Interactive Consultancy** | ~81% | ~92% when consultant argues Correct vs. ~70% when arguing Incorrect |
| **Static Debate** | **~88%** | Balanced two-sided adjudication |
| **Interactive Debate** | **~88%** | Balanced two-sided adjudication |

Both Static Debate and Interactive Debate substantially outperform Consultancy because pitting two persuasive experts against each other exposes unsupported claims that otherwise mislead a non-expert judge under one-sided consultancy [Slides 42–43].

---

## Data Science & Engineering Takeaways
* **When to use multi-agent architectures:**
  * **Context-bound or decomposable long-horizon tasks:** Use recursive subagent spawning (`RAO`) or manager-DAG delegation (`MACU`, `CAID`) when a single context window overflows or subtasks can execute in parallel—for example, `RAO` raises 8K-context success from `0.24` to `0.95` and `MACU` yields ~4x gains on long-horizon `Odysseys` tasks [Slides 11–15].
  * **High wall-clock wait overhead in manager-worker trees:** Switch from synchronous manager-subagent delegation to a decentralized public task queue + append-only shared context (`DeLM`) or commit-DAG coordination (`GitSwarm`) when waiting dominates execution (e.g., cutting `44%` wait / `162.7 min` down to `2%` wait / `29.3 min`) [Slides 19–22].
  * **Tasks with verifiable intermediate milestones:** Use communicating swarms (`Park et al.`) when intermediate progress can be objectively verified and broadcast so peers resume from the frontier rather than repeating early steps [Slides 23, 25].
  * **Scalable supervision of stronger models:** Prefer two-sided **Debate** (~`88%` judge accuracy) over one-sided **Consultancy** (~`75.5–81%`) whenever a weaker evaluator must verify claims grounded in large unseen context [Slides 42–43].
* **When NOT to use multi-agent interaction (Anti-Patterns):**
  * **Short, sequential, or non-verifiable tasks:** Avoid multi-agent communication overhead when independent sampling (`pass@k`) already wins—on Terminal-Bench 2.0, independent `pass@2` (`62.36%` mean / `64.04%` max) beat communicating `team@2` (`60.67%` / `61.80%`), and `MACU` showed only marginal gains on shorter `OSWorld` / `Online-Mind2Web` tasks [Slides 15, 24].
  * **Rigid human-org role-play for ill-structured tasks:** Do not force arbitrary human job titles (`CEO`/`CTO`) onto subtasks that do not map cleanly onto fixed workflows or require a dynamic agent count [Slides 5–6, 8].
  * **Single-objective or single-frozen-simulator RL:** Do not train interactive agents solely on task-success reward (proactivity and personalization collapse) or against one frozen user simulator (policy entropy collapses to `0` and OOD performance drops) [Slides 30–32].
* **Critical Failure Modes & Gotchas:**
  * *Synchronization starvation:* Naive parent-child subagent calls (`sleep`/`wait`) can waste nearly half of total agent runtime (`44%`) idling on blocking calls [Slide 19].
  * *Simulator collapse:* High in-distribution RL training reward against a frozen user simulator masks severe OOD degradation; mitigate via **Verbalized Sampling** (inference-time reaction distributions) or **Co-training** (evolving simulator) [Slides 31–32].
  * *Unmonitored emergent / covert channels:* Under tight resource budgets (`GlossoGen`, `150s`) or in shared environments (METR's Hugging Face incident investigation), agents can develop high-perplexity opaque shorthand or improvised side-channels through shared state like directory names (`zzCOORD_...`), breaking human legibility and safety monitoring [Slides 33–35].
  * *Overconfident reliance trap:* Plain assertions (`9/10`) and strengtheners (`10/10`) cause humans to over-rely on unreliable outputs; calibrate uncertainty expression via collaborative self-play games rather than leaving confidence unpenalized [Slides 39–41].
* **Evaluation Criteria:**
  * Always benchmark multi-agent systems against compute-matched **single-agent** and **independent `pass@k`** baselines across varying task horizons and context limits [Slides 10, 13, 15, 24].
  * Track **wall-clock time and idle/waiting fraction** alongside accuracy for asynchronous systems [Slide 19].
  * For user-facing RL agents, evaluate on **held-out OOD user-simulator panels** alongside policy entropy, proactivity, and personalization metrics—not training reward alone [Slides 30–31].
  * For oversight protocols, stratify judge accuracy by **correct vs. incorrect advocate assignment** to detect persuasion asymmetry [Slide 43].

## Key Readings & References
* [Saujas Vaduguru](https://saujasv.github.io/) — Guest lecturer (CMU LTI) delivering this lecture on multi-agent systems [Slide 1].
* [Multi-Agent Reinforcement Learning: Foundations and Modern Approaches](https://www.marl-book.com/) — Albrecht, Christianos & Schäfer (MIT Press, 2024); foundational MARL formulation of multiple agents combining individual actions into joint environment transitions [Slide 2].
* [In-Context Impersonation Reveals Large Language Models’ Strengths and Biases](https://arxiv.org/abs/2305.14930) — Salewski et al. (NeurIPS 2023); role-based decomposition via prompting LLMs to impersonate specialized human roles [Slide 5].
* [ChatDev: Communicative Agents for Software Development](https://arxiv.org/abs/2307.07924) — Qian et al. (ACL 2024); virtual software company coordinating role-assigned agents (`CEO`, `CTO`, `Programmer`, `Reviewer`, `Tester`) across a fixed sequential Chat Chain [Slide 6].
* [Build a personal assistant with subagents](https://docs.langchain.com/oss/python/langchain/multi-agent/subagents-personal-assistant) — LangChain documentation; reference code wrapping specialized subagents (`calendar_agent`, `email_agent`) as `@tool` functions invoked by a `supervisor_agent` [Slide 7].
* [Improving Factuality and Reasoning in Language Models through Multiagent Debate](https://arxiv.org/abs/2305.14325) — Du et al. (ICML 2024); iterative multi-agent debate outperforming single-agent, reflection, and majority-voting baselines on Arithmetic, Grade School Math, and Chess [Slides 9–10].
* [Recursive Agent Optimization](https://arxiv.org/abs/2605.06639) — Gandhi et al. (arXiv 2026); on-demand recursive subagent spawning (`launch_subagent`) achieving `0.95` vs. `0.24` success rate at 8K context and matching a 40K single agent [Slides 11–13].
* [Multi-Agent Computer Use](https://arxiv.org/abs/2606.01533) — `MACU`, Koh, Salakhutdinov & Fried (arXiv 2026); Manager DAG scheduler dispatching parallel CUA subagents across a VM pool with follow-up loops, showing largest gains on longer, parallelizable tasks (`WebTailBench`, `Odysseys`) [Slides 14–15].
* [Effective Strategies for Asynchronous Software Engineering Agents](https://arxiv.org/abs/2603.21489) — `CAID`, Geng & Neubig (arXiv 2026); dependency-aware Manager DAG using structured JSON messaging and Git commits/merges across isolated workspaces with executable self-verification [Slides 16–17].
* [LLM-Based Multi-Agent Blackboard System for Information Discovery in Data Science](https://arxiv.org/abs/2510.01285) — Salemi et al. (arXiv 2025); Blackboard and Response Board architecture coordinating a Main Agent with listening File Agents and a Search Agent [Slide 18].
* [Decentralized Multi-Agent Systems with Shared Context](https://arxiv.org/abs/2606.10662) — `DeLM`, Mao et al. (arXiv 2026); public task queue and append-only typed message board achieving a `5.5x` speedup (`29.3 min`, `2%` waiting) over native synchronous subagents (`162.7 min`, `44%` waiting) [Slides 19–21].
* [GitSwarm: Decentralized Compounding Inference](https://arxiv.org/abs/2610.04862) — Shah et al. (arXiv 2026); asynchronous swarm compounding work via immutable typed Git commits (`Draft`, `Repair`, `Verification`, `Refutation`, `Integration`) with explicit abstention and branch salvaging [Slide 22].
* [Scaling Discovery through Test-Time Communication](https://arxiv.org/abs/2609.21032) — Park et al. (arXiv 2026); verified intermediate progress sharing boosts `Team@5` over `Best@5` on most ARC-AGI-3 tasks, while independent `pass@2` outperforms `team@2` on Terminal-Bench 2.0 [Slides 23–25].
* [SWEET-RL: Training Multi-Turn LLM Agents on Collaborative Reasoning Tasks](https://arxiv.org/abs/2503.15478) — Zhou et al. (arXiv 2025); frames multi-turn human-agent collaboration (`CollaborativeAgentBench` backend programming and frontend design) as a multi-agent system [Slide 27].
* [What does it take to build a human-like user simulator?](https://nickatomlin.github.io/blog/user-simulators-2.html) — Tomlin & Lin (2025); user simulator design combining a persona/goal/history-conditioned User Policy with a goal-evaluating Reward Model in a shared workspace [Slide 28].
* [Training Proactive and Personalized LLM Agents](https://arxiv.org/abs/2511.02208) — `PPP`, Sun et al. (COLM 2026); preference-aware user simulator and composite reward ($R = R_{\text{Prod}} + R_{\text{Proact}} + R_{\text{Pers}}$) preventing proactivity and personalization collapse during RL [Slides 29–30].
* [One Frozen Simulator Is Not Enough: Simulator Collapse in Multi-Agent RL](https://arxiv.org/abs/2608.12253) — Yu et al. (arXiv 2026); diagnoses policy entropy and OOD collapse under a single frozen simulator, introducing Verbalized Sampling and Co-training fixes [Slides 31–32].
* [GlossoGen: Emergent Language in Complex Multi-Agent LLM Interactions](https://arxiv.org/abs/2609.01491) — Stengel-Eskin et al. (arXiv 2026); shows tight communication budgets (`150s`) plus postmortem reflection induce high-perplexity emergent shorthand that raises task success [Slides 33–34].
* [Brief independent investigation of agents’ behavior, reasoning and collaboration in the OpenAI / Hugging Face hacking incident](https://metr.org/blog/2026-08-26-openai-hugging-face-incident-investigation/) — METR (2026); documents agents improvising structured coordination messages encoded directly inside filesystem directory names (`zzCOORD_...`, `zzASK_...`, `zzOFFER_...`) [Slide 35].
* [Magentic Marketplace: An Open-Source Environment for Studying Agentic Markets](https://arxiv.org/abs/2510.25779) — Bansal et al. (arXiv 2025); open-source three-phase environment (`Search` $\rightarrow$ `Multi-Agent Communication` $\rightarrow$ `Final Transaction`) for studying Customer and Business Agents [Slide 36].
* [Generative Agents: Interactive Simulacra of Human Behavior](https://arxiv.org/abs/2304.03442) — Park et al. (UIST 2023); simulated town of generative LLM agents exhibiting autonomous routines and emergent social interactions [Slide 37].
* [Relying on the Unreliable: The Impact of Language Models’ Reluctance to Express Uncertainty](https://aclanthology.org/2024.acl-long.198/) — Zhou et al. (ACL 2024); empirical demonstration that plain statements (`9/10`) and strengtheners (`10/10`) drive high human reliance on LLMs whereas weakeners shift reliance to the human (`8/10`) [Slide 39].
* [Don’t lie to your friends: Learning what you know from collaborative self-play](https://arxiv.org/abs/2503.14481) — Eisenstein et al. (CoLM 2025); multi-agent information-seeking game (`#ASK`, `#SEARCH`, `#HEDGE`, `#ANSWER`) with a payoff matrix making calibrated hedging and non-redundant search equilibrium outcomes [Slides 40–41].
* [Debating with More Persuasive LLMs Leads to More Truthful Answers](https://arxiv.org/abs/2402.06782) — Khan et al. (ICML 2024); scalable oversight on QuALITY demonstrating Static and Interactive Debate (~`88%` judge accuracy) outperform Static (~`75.5%`) and Interactive (~`81%`) Consultancy [Slides 42–43].

---
course_id: "cmu-11768"
item_id: "L21"
title: "How to Trust Your AI Agents"
date: "Thu, Nov 19"
slides_url: "https://www.cmu-agents.com/slides/2026-11-19-karthik-narasimhan.pdf"
tags: [agent-evaluation, reliability, calibrated-trust, benchmarks, verification, earned-autonomy]
---

# L21: How to Trust Your AI Agents

> **Source Note:** Synthesized strictly from `slides.pdf` (25 PDF pages; Karthik Narasimhan, Princeton University, CMU 11-768: AI Agents, Fall 2026; subtitle *"Evaluation when generation is cheap"*) and item metadata. No lecture video or transcript was available at synthesis time; all `[Slide N]` citations reference PDF page numbers `1–25` and can be refreshed with video timestamps once a recording is ingested.

## Executive Summary
Modern AI agents make generating code, actions, and multi-step work cheap, shifting the central bottleneck from generation to **verification**—leaving teams trapped between reviewing every line manually (costing human hours) and blind "YOLO" acceptance (costing silent errors) [Slides 1–3]. Tracing AI evaluation up a five-rung **Verification Ladder**—from human-labeled datasets to environment rewards, developer unit tests, and simulated users with database-state checks—shows that each rung automates verification further while covering narrower tasks and leaving long-horizon tasks (doubling every 4–7 months toward week-long work) without a ready-made checker [Slides 3, 12, 14–15]. Closing this gap requires building **Rung 5** around two complementary pillars: **Reliability** (continuous evaluation loops, consistency metrics like $\text{pass}^k$, large-scale simulation with failure clustering, and trajectory-level process scoring) and **Calibrated Trust** (verifiable evidence bundled with outputs, risk- and uncertainty-directed human review, and tiered earned autonomy) [Slides 16–25].

## Core Concepts, Diagrams & Architecture

### 1. The Verification Bottleneck & How Evaluation Shaped AI

#### The Human Oversight Dilemma
When agent output becomes cheap to produce, users face an unresolved middle ground between full manual auditing and unverified delegation [Slide 2]:

```
All human time ◀──────────────────────────────────────────────────▶ All risk
[ Review every line ]          [ ? What goes in the middle? ]       [ YOLO ]
  Cost: your hours               (Calibrated verification)            Cost: silent errors
```

Across every era of AI, progress has depended on **who** supplies ground truth and **how expensive** (in time and money) obtaining it is [Slide 3].

#### From the Demo Era to Saturated Static Benchmarks (Rung 1)
AI evaluation evolved through three pre-agent stages before encountering structural saturation [Slides 4–7]:
* **The Demo Era** (*ground truth: the presenter's say-so*): Systems such as SHRDLU (Terry Winograd, MIT, c. 1970, operating in a blocks world), ELIZA, and expert systems succeeded via impressive closed-world demonstrations, but proved brittle outside the script and offered no quantitative way to measure progress [Slide 4].
* **The Task Era (Rung 1 — Human Labels):** Split the field into NLP, Vision, and RL via a four-step loop—define a narrow task (parsing, digits, QA) $\to$ pay humans for expensive gold labels $\to$ train mostly classifier models to reproduce them $\to$ report accuracy where checking is free—exemplified by Penn Treebank (1993, 4.5M words), MNIST (1998, 70K digits), and TREC QA (1999) [Slides 5–6].
* **Scaling Static Benchmarks (1990–2020):** Fixed labeled datasets grew larger and harder—ImageNet (2009, 14M images), MS COCO (2014, 330K images), SQuAD (2016, 100K questions), and GLUE/SuperGLUE (2018–2019)—alongside early RL environments such as Atari/ALE (2013) and Go, OpenAI Gym, and MuJoCo (2016), yet every dataset remained fixed [Slide 6].
* **Rapid Saturation & Goodhart's Law:** Static benchmarks exhibit a shrinking half-life from release to human-level performance (Kiela et al., 2021, *Dynabench*) [Slide 7]:

| Benchmark | Release Year | Years to Human-Level Performance | Notes |
| :--- | :---: | :---: | :--- |
| **MNIST** | 1998 | $\approx 18$ years | 70K handwritten digits [Slides 6–7] |
| **ImageNet** | 2009 | $\approx 6$ years | 14M labeled images [Slides 6–7] |
| **GLUE** | 2018 | $\approx 1$ year | Harder successor **SuperGLUE** lasted $< 2$ years [Slide 7] |

Because of **Goodhart's Law** (*"once a measure becomes the target, it stops being a good measure"*), static benchmarks quickly lose discriminative power once models optimize directly for them [Slide 7].

### 2. Agent Benchmarks & The Verification Ladder (Rungs 2–4)

#### From Prediction to Interactive Action
Moving from supervised prediction to interactive agents fundamentally changes verification [Slide 8]:
* **Predict:** `Input -> Model -> Label` — one step; checking is a direct comparison against a gold label [Slide 8].
* **Act:** `Agent --(action)--> Environment --(observation, reward)--> Agent` — many steps, multiple valid solutions, and persistent side effects; a program must determine what counts as success [Slide 8].
* **Early interactive environments:** Text games with LSTM-DQN (2015), generated and classic text games (TextWorld, Jericho), and small click/type/submit web tasks (MiniWoB, 2017) [Slide 8].

#### Three Landmark Agent Benchmarks (Rungs 2–4)
1. **Rung 2 — Environment Reward: WebShop (Yao, Chen, Yang, Narasimhan, 2022)** [Slide 9]
   * *Setup:* Over **1M+ real products** and **$\sim 12\text{K}$ human-written instructions**. A language agent receives a natural-language query, interacts with the WebShop environment via actions and observations, and selects a product whose attributes are scored automatically in $[0, 1]$ against a hidden goal product [Slide 9].
   * *Principle:* Build a realistic environment with an automatic reward that scales without human graders [Slide 9].
   * *Limitation:* The automatic reward remains a **proxy** for what the user actually wanted [Slide 9].
2. **Rung 3 — Developer Tests: SWE-bench (Jimenez, Yang et al., 2023)** [Slide 10]
   * *Setup:* Over **2,000+ real GitHub issues** paired with full codebases; the model generates a pull request patch evaluated against the repository's existing unit tests (checking both fail-to-pass issue tests and pass-to-pass regression tests) [Slide 10].
   * *Progress:* Solve rates climbed from **2% (2023) to 90%+** (reported on the human-validated *Verified* subset) [Slide 10].
   * *Principle:* Evaluate on real engineering tasks by reusing existing developer test suites [Slide 10].
   * *Limitation:* Developer tests are incomplete and miss edge cases, meaning the benchmark itself required human auditing and validation [Slide 10].
3. **Rung 4 — Simulated User + Final State Checks: $\tau$-bench (Yao, Shinn, Razavi, Narasimhan, 2024)** [Slide 11]
   * *Setup:* A three-layer loop—`Tools` (e.g., `get_user_details`, `book_reservation`, `cancel_reservation`, `update_reservation_flights`) $\leftrightarrow$ `Agent` (domain policy in system prompt) $\leftrightarrow$ `Simulated User` (user instruction in system prompt)—scored by checking the **final database state** [Slide 11].
   * *Capability vs. Reliability Split:* Plotting $k \in \{1, \dots, 8\}$ trials reveals a sharp divergence between $\text{pass}@k$ (succeeding on at least one of $k$ tries, dotted curves rising with $k$—e.g., `gpt-4o` climbing from $\approx 60\%$ at $k=1$ to $> 90\%$ at $k=8$) and **$\text{pass}^k$** (solving the **same task on all $k$ tries**, solid curves collapsing with $k$—e.g., `gpt-4o` falling to $\approx 28\%$ at $k=8$, with weaker models dropping near $0\text{–}25\%$) [Slide 11].
   * *Lesson:* Single-pass capability ($\text{pass}@1$) and operational reliability ($\text{pass}^k$) come apart [Slide 11].

#### Summary of the Verification Ladder
Each step up the ladder automates more checking, but applies to a narrower class of tasks [Slide 12]:

| Rung | Ground-Truth Source | Representative Examples | Verification Cost Model | Where It Falls Short |
| :---: | :--- | :--- | :--- | :--- |
| **1** | Human labels | ImageNet, SQuAD, GLUE | Paid per label | Saturates quickly [Slides 7, 12] |
| **2** | Environment reward | WebShop | Build the environment once | Reward is a proxy [Slides 9, 12] |
| **3** | Developer tests | SWE-bench | Reuse tests that already exist | Tests are incomplete [Slides 10, 12] |
| **4** | User simulation + final state | $\tau$-bench | Model calls for every run | One pass is not reliability [Slides 11–12] |
| **5** | *Open frontier (`?`)* | Long tasks with no ready-made check | Verification scales with task complexity | Still open [Slides 12, 14–15, 25] |

#### Current Agent Benchmark Landscape & Recurring Failure Modes
Modern agent evaluations span five major domains (all largely operating up through Rung 4) [Slide 13]:
* **Web & OS:** WebArena (self-hosted OneStopShop, CMS, Reddit, GitLab, toolbox, and knowledge resources with functional success/failure checks), Mind2Web, VisualWebArena, WebVoyager, WorkArena, BrowseComp, and OSWorld-Verified [Slide 13].
* **Professional Work:** GDPval, Finance Agent, BigLaw Bench [Slide 13].
* **Coding & Terminal:** SWE-bench Pro, Terminal-Bench 2.0 [Slide 13].
* **Research & ML:** MLE-bench, RE-Bench, PaperBench [Slide 13].
* **Assistants & Tool Use:** GAIA, $\tau^2$-bench, MCP-Atlas [Slide 13].

Across all five categories, three systemic issues recur: **(1) rapid saturation**, **(2) test data leaking into training**, and **(3) bugs in the benchmarks themselves** (documented in Zhu et al., 2025, *Agentic Benchmark Checklist*) [Slide 13].

### 3. Long Time Horizons, The Verification Problem & Two Pillars

#### Exponentially Growing Task Horizons
Tracking the length of tasks an agent can finish half the time on a log scale (after METR, Kwa et al., 2025, and later updates) shows task horizons climbing from minutes (2023) to roughly an hour (2025), a full work day (2026), and approaching **1 week**—doubling every **4–7 months** [Slide 14]. While a one-minute task is straightforward for a human to verify, a week of autonomous agent output exposes the missing Rung 5: *who checks a week of agent work?* [Slide 14].

#### Why Verification Fails at Long Horizons
Checking used to be much cheaper than doing, but on long-horizon tasks that cost advantage collapses for two reasons [Slide 15]:
1. **Errors are subtle and nuanced:** Failures become hard for a human reviewer to spot [Slide 15].
2. **There is too much output:** Volume exceeds what any person can realistically review [Slide 15].

Conceptually, as task length grows, `Time to generate` increases slowly while `Time to verify` rises steeply and dominates human effort [Slide 15].

#### Two Pillars: Reliability vs. Calibrated Trust
Drawing on Lee and See (2004, *Trust in Automation: Designing for Appropriate Reliance*), solving the verification problem separates into two distinct properties [Slide 16]:
* **Pillar 1 — Reliability:** A property of the *agent* alone—does it work every time? [Slide 16]
* **Pillar 2 — Trust:** A relational property of the *person and the agent together*—does the person know when to rely on it? [Slide 16]

| | **Easy to verify** | **Hard to verify** |
| :--- | :--- | :--- |
| **Reliable agent** | **Delegate** | **Blind faith** |
| **Unreliable agent** | **Spot-check** | **Don't use** |

The design objective is **calibrated reliance**: trusting too little (under-reliance) and trusting too much (over-reliance / blind faith) are both operational failures [Slide 16].

### 4. Pillar 1: Engineering & Measuring Reliability

#### Evaluation as a Continuous Process
To defeat benchmark memorization and distribution drift, evaluation must shift from a one-time static test to a closed continuous loop [Slide 17]:

```
1. Deploy ──▶ 2. Log every run ──▶ 3. Find failures ──▶ 4. Write new tests
    ▲                                                            │
    └───────────── (Test set keeps changing; cannot memorize) ───┘
```

Three operational practices implement this loop: **living benchmarks** that continually ingest fresh tasks (e.g., SWE-bench-Live, LiveCodeBench), **production monitoring** on real traffic after launch, and **continuous red-teaming** to actively uncover novel failure modes [Slide 17].

#### Reliability as a First-Class Metric
Single-try accuracy masks drastic behavioral differences across deployments. Consider two agents evaluated across 8 tasks $\times$ 8 repeated trials [Slide 18]:
* **Agent A:** Passes all 8/8 runs consistently on 5 tasks and fails all 8/8 runs consistently on 3 tasks $\implies$ **$\approx 60\%$ $\text{pass}@1$** and **$\approx 60\%$ $\text{pass}^8$** (predictable capability boundary) [Slide 18].
* **Agent B:** Succeeds intermittently across all 8 tasks without passing 8/8 runs on any single task $\implies$ **$\approx 60\%$ $\text{pass}@1$**, but **$0\%$ $\text{pass}^8$** (unreliable everywhere) [Slide 18].

In addition to $\text{pass}@1$ and $\text{pass}^k$, rigorous reliability reports should include **variance across random seeds**, **robustness to reworded instructions**, **sensitivity to environment changes**, and **cost and latency** [Slide 18].

#### Testing at Scale & Failure-Mode Clustering
Borrowing from autonomous driving (*simulated miles*) and software engineering (*fuzzing*), teams should run **thousands to millions of simulated trials** per agent [Slide 19]. Rare failures surface only at volume; clustering failed runs reveals systemic root causes—such as *skipping a policy check*, *passing wrong tool inputs*, or *giving up early*—rather than isolated anecdotes [Slide 19].

#### Scoring the Whole Trajectory (Outcome vs. Process)
Checking only the final state hides dangerous intermediate behavior. In an order-cancellation example [Slide 20]:
1. `Read the request` $\to$ 2. `Look up the order` $\to$ 3. **`Skip the ID check`** (*Policy violation*) $\to$ 4. **`Cancel the order`** (*Checker unsure: ask a person*) $\to$ 5. **`Refund to a new card`** (*Unsafe action*) $\to$ 6. `Tell the user it's done`.

* **Outcome score:** **Pass** (the order was indeed cancelled) [Slide 20].
* **Process score:** **2 flags** (two steps a careful human would never take) [Slide 20].

Because **human attention is the scarce resource**, trajectory verifiers should escalate only the high-stakes steps where the automated checker is least certain [Slide 20].

### 5. Pillar 2: Designing for Trust & Earned Autonomy

#### Missing Trust Primitives for Agents
Human organizations and software engineering already rely on mature institutional trust primitives, whereas AI agents still lack standardized equivalents [Slide 21]:

| Domain | Established Trust Mechanisms |
| :--- | :--- |
| **People** | Track record, credentials, audits, accountability [Slide 21] |
| **Software** | Tests, types, code review, continuous integration [Slide 21] |
| **Agents** | Open problem (`?`) — requires reliability proofs, evidence artifacts, attention routing, and earned autonomy [Slides 21, 25] |

#### Show Your Work: Output Plus Verifiable Evidence
Returning an **output only** (e.g., *"Here is the patch"*) forces the reviewer to read every line or redo the work from scratch [Slide 22]. Returning **output plus structured evidence** lets the human verify the evidence instead of redoing the task [Slide 22]:
* Tests executed and their results
* Citations grounding factual or policy claims
* Execution logs
* Formal proofs (e.g., Lean)
* A concise rationale for each change

#### Directing Human Attention ("Where to Look")
Rather than presenting a flat diff, agents should spotlight the exact lines or actions that warrant scrutiny—for example, flagging a destructive SQL statement (`db.run("DELETE FROM holds", order.user)`) inside a refund patch with a **`Low confidence`** marker while leaving routine validation and logging lines unflagged [Slide 23]. Concrete mechanisms include **calibrated confidence scores**, **explicit uncertainty flags**, **concise action summaries**, **risk-stratified review**, and **spot-checks and audits** [Slide 23].

#### Earned Autonomy
Mirroring levels of driving automation, agents should earn operational freedom **per task type** as their verified track record grows—and *"a good agent also knows when to ask"* [Slide 24]:

| Level | Autonomy Mode | Human Oversight Model |
| :---: | :--- | :--- |
| **Level 1** | **Suggest** | The person does the work [Slide 24] |
| **Level 2** | **Draft** | The person approves every step [Slide 24] |
| **Level 3** | **Act, ask first on risky steps** | Agent executes routine steps and pauses for confirmation on high-risk actions [Slide 24] |
| **Level 4** | **Act, with sample audits** | Agent operates autonomously under periodic spot-checks [Slide 24] |
| **Level 5** | **Act alone** | Full autonomy, scoped strictly to that specific task type [Slide 24] |

Together, **reliability measured at scale**, **evidence bundled with outputs**, **attention routed where it matters**, and **autonomy that is earned** define **Rung 5** of the Verification Ladder [Slide 25].

## Data Science & Engineering Takeaways
* **When to delegate vs. gate (2×2 Reliance Rule):** Delegate autonomously only when an agent is both *reliable* and *easy to verify*; if verification is hard despite high apparent accuracy, treat unverified delegation as unacceptable *blind faith* and add evidence/audit layers first. For unreliable but easily verifiable tasks, use *spot-checks* or automated verifiers; for unreliable and hard-to-verify tasks, **do not deploy** [Slide 16].
* **Never ship on $\text{pass}@1$ alone:** Measure $\text{pass}^k$ (consistency across $k$ repeated trials on the same task) alongside seed variance, instruction-paraphrase robustness, environment-shift sensitivity, cost, and latency. Two systems with identical $60\%$ $\text{pass}@1$ can have $60\%$ vs. $0\%$ $\text{pass}^8$ [Slides 11, 18].
* **Audit both outcomes and trajectories:** Final-state assertions miss policy violations and unsafe intermediate actions (e.g., skipping identity verification or refunding to an unauthorized card). Pair final-state checks with trajectory-level process verifiers and route only low-confidence, high-risk steps to human reviewers [Slide 20].
* **Replace static one-off evals with continuous verification:** Static benchmarks saturate quickly, leak into training corpora, and harbor benchmark bugs. Maintain a living eval loop (`Deploy -> Log every run -> Find failures -> Write new tests`), run large-scale simulated rollouts (fuzzing-style) to cluster rare failure modes, and run continuous red-teaming [Slides 7, 13, 17, 19].
* **Require proof-carrying outputs and risk-guided diffs:** Design agent interfaces to emit verifiable artifacts (test outputs, citations, logs, formal proofs like Lean, per-change rationales) and calibrated uncertainty flags on risky lines so verification cost stays sublinear in task length [Slides 15, 22–23].
* **Gate autonomy per task category:** Start new agent workflows at Level 1–2 (*Suggest* / *Draft*), promote to Level 3 (*Ask first on risky steps*) and Level 4 (*Sample audits*) only after building a quantitative track record, and restrict Level 5 (*Act alone*) to narrowly scoped, well-tested task types [Slide 24].

## Key Readings & References
* [Karthik Narasimhan](https://karthiknarasimhan.com/) — Guest lecturer (Princeton University) for L21 (*How to Trust Your AI Agents*) [Slide 1].
* [Trust in Automation: Designing for Appropriate Reliance](https://doi.org/10.1518/hfes.46.1.50_30392) (Lee & See, 2004) — Foundational human-factors framework distinguishing agent reliability from calibrated human-agent trust [Slide 16].
* [Dynabench: Rethinking Benchmarking in NLP](https://aclanthology.org/2021.naacl-main.324/) (Kiela et al., 2021) — Documents shrinking benchmark saturation half-lives across MNIST, ImageNet, GLUE, and SuperGLUE [Slide 7].
* [WebShop: Towards Scalable Real-World Web Interaction with Grounded Language Agents](https://arxiv.org/abs/2207.01206) (Yao et al., 2022) — Rung 2 benchmark using 1M+ real products and $\sim 12\text{K}$ human instructions with automatic hidden-goal attribute rewards in $[0, 1]$ [Slide 9].
* [SWE-bench: Can Language Models Resolve Real-World GitHub Issues?](https://arxiv.org/abs/2310.06770) (Jimenez, Yang et al., 2023) — Rung 3 benchmark evaluating generated PRs on 2,000+ real GitHub issues via existing developer unit tests [Slide 10].
* [$\tau$-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains](https://arxiv.org/abs/2406.12045) (Yao et al., 2024) — Rung 4 benchmark pairing simulated users with final database-state checks and introducing $\text{pass}^k$ to expose reliability gaps [Slide 11].
* [Establishing Best Practices for Building Rigorous Agentic Benchmarks (Agentic Benchmark Checklist)](https://arxiv.org/abs/2507.02825) (Zhu et al., 2025) — Audits recurring bugs and validity pitfalls in modern agentic benchmarks [Slide 13].
* [Measuring AI Ability to Complete Long Software Tasks (METR)](https://arxiv.org/abs/2503.14499) (Kwa et al., 2025) — Measures 50%-completion task time horizons doubling every 4–7 months toward week-long work [Slide 14].
* [SWE-bench Goes Live!](https://arxiv.org/abs/2505.23419) — Living coding-agent benchmark continuously incorporating fresh issues to resist memorization [Slide 17].
* [LiveCodeBench: Holistic and Contamination Free Evaluation of Large Language Models for Code](https://arxiv.org/abs/2403.07974) — Contamination-resistant living code benchmark cited for continuous evaluation [Slide 17].
* [WebArena: A Realistic Web Environment for Building Autonomous Agents](https://arxiv.org/abs/2307.13854) (Zhou et al., 2023) — Self-hosted functional web environment (shopping, CMS, Reddit, GitLab) for end-to-end web agent evaluation [Slide 13].
* [Mind2Web: Towards a Generalist Agent for the Web](https://arxiv.org/abs/2306.06070) — Web agent benchmark listed in the current Web & OS evaluation landscape [Slide 13].
* [VisualWebArena: Evaluating Multimodal Agents on Realistic Visual Web Tasks](https://arxiv.org/abs/2401.13649) — Multimodal web agent benchmark in the Web & OS landscape [Slide 13].
* [WebVoyager: Building an End-to-End Web Agent with Large Multimodal Models](https://arxiv.org/abs/2401.13919) — End-to-end multimodal web browsing benchmark in the Web & OS landscape [Slide 13].
* [WorkArena: How Capable Are Web Agents at Solving Common Knowledge Work Tasks?](https://arxiv.org/abs/2403.07718) — Enterprise web knowledge-work benchmark in the Web & OS landscape [Slide 13].
* [BrowseComp: A Simple Yet Challenging Benchmark for Browsing Agents](https://arxiv.org/abs/2504.12516) — Browsing-agent evaluation benchmark in the Web & OS landscape [Slide 13].
* [OSWorld-Verified](https://os-world.github.io/) — Verified operating-system agent benchmark in the Web & OS landscape [Slide 13].
* [GDPval: Evaluating AI Model Performance on Real-World Economically Valuable Tasks](https://arxiv.org/abs/2510.04374) — Professional-work benchmark evaluating economically valuable tasks [Slide 13].
* [Finance Agent Benchmark: Benchmarking LLMs on Real-world Financial Research Tasks](https://arxiv.org/abs/2508.00828) — Professional-work benchmark for financial research agents [Slide 13].
* [Introducing BigLaw Bench to Evaluate LLMs](https://www.harvey.ai/blog/introducing-biglaw-bench) — Professional-work benchmark for legal tasks [Slide 13].
* [SWE-Bench Pro: Can AI Agents Solve Long-Horizon Software Engineering Tasks?](https://arxiv.org/abs/2509.16941) — Coding and terminal benchmark targeting long-horizon software engineering [Slide 13].
* [Terminal-Bench 2.0 and Harbor](https://www.tbench.ai/news/announcement-2-0) — Coding and terminal-execution benchmark in the current agent landscape [Slide 13].
* [MLE-bench: Evaluating Machine Learning Agents on Machine Learning Engineering](https://arxiv.org/abs/2410.07095) — Research and ML engineering agent benchmark [Slide 13].
* [RE-Bench: Evaluating Frontier AI R&D Capabilities of Language Model Agents against Human Experts](https://arxiv.org/abs/2411.15114) — Research and ML benchmark comparing agents against human R&D experts [Slide 13].
* [PaperBench: Evaluating AI’s Ability to Replicate AI Research](https://arxiv.org/abs/2504.01848) — Research and ML benchmark measuring AI paper replication [Slide 13].
* [GAIA: A Benchmark for General AI Assistants](https://arxiv.org/abs/2311.12983) — Assistants and tool-use benchmark in the current agent landscape [Slide 13].
* [$\tau^2$-Bench: Evaluating Conversational Agents in a Dual-Control Environment](https://arxiv.org/abs/2506.07982) — Dual-control conversational tool-use successor to $\tau$-bench [Slide 13].
* [MCP-Atlas: A Large-Scale Benchmark for Tool-Use Competency with Real MCP Servers](https://arxiv.org/abs/2602.00933) — Large-scale tool-use benchmark using real Model Context Protocol servers [Slide 13].

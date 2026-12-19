---
course_id: "cmu-11768"
item_id: "L18"
title: "Interaction 2: Human-Agent Interaction"
date: "Tue, Nov 10"
slides_url: "https://www.cmu-agents.com/slides/2026-11-10-valerie-chen.pdf"
tags: [human-agent-interaction, mixed-initiative, user-mental-modeling, prediction-powered-inference, rubric-critic, code-comprehension]
---

# L18: Interaction 2: Human-Agent Interaction

> **Source Note:** Synthesized strictly from `slides.pdf` (89 slides, Valerie Chen, Stanford University, guest lecture for CMU 11-768, Tue, Nov 10, 2026; deck titled *"Rethinking Human-AI Collaboration in the Agentic Era"*) and item metadata. No lecture video or transcript was available at synthesis time; all citations reference `[Slide N]` and can be refreshed with video timestamps once a recording is ingested.

## Executive Summary
Autonomous task completion alone is an inadequate objective for real-world AI agents because models operate inside ongoing human workflows rather than as standalone predictors [Slides 2–5, 12]. Moving from single-turn pre-agent classifiers to multi-turn collaborative agents introduces new interaction, learning, and evaluation challenges across the full task lifecycle [Slides 6–14]. This lecture organizes human-agent interaction around three pillars: **(1) optimizing agentic interactions** by adapting classical mixed-initiative and Human-AI guidelines via user mental modeling (`ToM-SWE`) and carefully timed proactive interventions [Slides 15–40]; **(2) learning from sparse, multi-turn interaction signals** through Prediction-Powered Inference (`PULSE`), rubric-supervised critic models, and real-time RL [Slides 41–63]; and **(3) measuring downstream human and codebase effects**, showing that coding agents boost productivity while degrading user comprehension and downstream code maintainability unless paired with disciplined review habits and structured upskilling [Slides 64–88].

## Core Concepts, Diagrams & Architecture

### 1. From Completion to Collaboration: Process-Centric Human-Agent Interaction

#### Case Study: Completion vs. Collaborative Scaffolding in Data Science
In a motivating case study (*Scaling Collaborative Effort with Agents*, Shen*, Chen* et al., ACL Findings 2026), a user asks a data science agent to evaluate an investment decision for opening a coffee shop in Seattle using provided data [Slides 2–4]:
* **End-to-end completion paradigm (Failure Mode):** After confirming a high-level plan, the agent disappears into execution and returns a massive final artifact (270 words summarizing actions plus 770 lines of code). When something goes wrong, the user must manually read the code and interrogate the agent (`"What did you do for ...? Can you ...?"`) [Slide 2].
* **Process-centric collaborative paradigm:** The agent generates an initial subset of analysis (summary statistics), asks the user to verify assumptions, and requests missing domain background (`"By the way how is this data collected?"`). This lowers verification cost and builds shared context for subsequent analysis decisions [Slides 3–4].

| Design Dimension | Completion Paradigm | Collaborative Paradigm |
| :--- | :--- | :--- |
| **What a helpful agent should do** | Complete analysis end-to-end; have data scientists review at the end [Slide 2] | Support the user's analysis process, execute subtasks, and provide scaffolds [Slide 4] |
| **Success criterion** | Final output is insightful [Slide 2] | Process gives users domain and data knowledge to make subsequent analysis decisions [Slide 4] |

Across high-stakes domains, **process is the key** because end-to-end autonomy creates recurring domain-specific failure modes [Slide 5]:

| Domain | Agent Role | Key Process Failure Mode |
| :--- | :--- | :--- |
| **Math** | Reference theorems, ideation, making conjectures, checking proofs | Proof errors that are subtly incorrect [Slide 5] |
| **Science** | Ideation, experiment execution, literature synthesis, data analysis | Lack of multi-round collaboration (debate/discussion) [Slide 5] |
| **Education** | Provide explanations of problem solving | Short-term goals in conflict with longer-term learning [Slide 5] |
| **Finance** | Generate automated financial advice | Fails to confirm client's goals or assess risk tolerance [Slide 5] |
| **Data Science** | Efficient execution of analysis actions | Lack of domain knowledge and assuming full context [Slide 5] |

#### Pre-Agent Era vs. Current Agent Era Interaction Topology
Models are no longer standalone predictors (`Claude Sonnet 5.5`, `GPT 6 Astra`, `Gemini 4 Argon`); they participate in collaborative work inside interactive environments (`Codex`, `Cursor`, `Claude Code`) [Slide 12]. This shifts the human–AI action trajectory from an isolated invocation to an interleaved multi-step process [Slides 6–11]:

```
Pre-Agent Era (e.g., news classifier) [Slides 6–8, 16, 43]
  AI Model:                    (a_5^A)
                              ↗       ↘
  Human:    (a_1^H)-(a_2^H)-(a_3^H)-(a_4^H)   (a_6^H)-(a_7^H)-(a_8^H)
                             ^               ^
          Users know exactly when       Easier to verify;
          to invoke the model           limited ways to follow up

Current Agent Era (e.g., Cursor) [Slides 9–11, 22, 45]
  LLM Agent:        (a_2^A)-------(a_4^A)-(a_5^A)-(a_6^A)
                   ↗       ↘     ↗                       ↘
  Human:    (a_1^H)         (a_3^H)                       (a_7^H)-(a_8^H)
                   ^        ^                             ^
            User can use the agent differently      Multiple follow-up paths
            during the collaboration process        create new collaboration challenges
```

To address these challenges, the lecture develops a **three-pillar research agenda** for building LM agents in collaborative workflows [Slides 13–14, 89]:
1. **Optimize interactions for agentic contexts** [Slides 15–40].
2. **Learn from interaction in agentic contexts** [Slides 41–63].
3. **Understand downstream effects of agent usage** [Slides 64–88].

---

### 2. Pillar 1: Optimizing Interactions for Agentic Contexts

#### Classical Foundations: Mixed-Initiative & Human-AI Guidelines
Agentic interaction builds directly on pre-2000s HCI theory and 2019 Human-AI design guidelines [Slides 17–21, 40]:
* **Mixed-Initiative Interaction (Hearst et al., IEEE Intelligent Systems 1999):** *"A flexible interaction strategy in which each agent (human or computer) contributes what it is best suited at the most appropriate time."* [Slide 17]
* **Principles of Mixed-Initiative User Interfaces (Horvitz, CHI 1999):** Illustrated by Microsoft Research's **LookOut** email-to-calendar assistant (inferring an appointment with probability $p(\text{Sched}) = 0.96$ and offering a lightweight scheduling UI), Horvitz defines **12 principles** [Slides 18–19]:
  1. Value-added automation; 2. Uncertainty about user goals; 3. User's attention and timing; 4. Costs, benefits, uncertainty $\rightarrow$ ideal action; 5. Dialog to resolve key uncertainties; 6. Direct invocation and termination; 7. Minimize cost of poor guesses; 8. Scope precision to uncertainty; 9. Refine results together; 10. Socially appropriate behavior; 11. Memory of recent interactions; 12. Learn by observing [Slide 19].
* **18 Guidelines for Human-AI Interaction (Amershi et al., CHI 2019):** Empirically validated across product categories (e.g., E-commerce, Navigation, Activity Trackers, Autocomplete, Email, Voice Assistants, Web Search) and organized into four lifecycle phases [Slides 20–21, 42]:
  * *Initially:* **G1** Make clear what the system can do; **G2** Make clear how well it can do it.
  * *During interaction:* **G3** Time services based on context; **G4** Show contextually relevant information; **G5** Match relevant social norms; **G6** Mitigate social biases.
  * *When wrong:* **G7** Support efficient invocation; **G8** Support efficient dismissal; **G9** Support efficient correction; **G10** Scope services when in doubt; **G11** Make clear why the system did what it did.
  * *Over time:* **G12** Remember recent interactions; **G13** Learn from user behavior; **G14** Update and adapt cautiously; **G15** Encourage granular feedback; **G16** Convey the consequences of user actions; **G17** Provide global controls; **G18** Notify users about changes.

#### Mapping 2019 Guidelines to Agentic Workflows
While classical principles remain relevant, agents change the assumptions at every phase of interaction [Slides 24–27, 29, 35]:

| Interaction Phase | Trajectory Locus | 2019 Assumption | Agent Era Reality | Horvitz (1999) Principles | Amershi et al. (2019) Guidelines |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Before** | User initiates ($a_1^H$) [Slide 24] | Invoke pre-defined service | Articulate goal and constraints | Uncertainty about goals; Scope precision | **G1, G2, G3** [Slides 24, 27] |
| **During** | Agent executes ($a_2^A$) [Slide 25] | Wait for prediction | Monitor progress, interrupt/steer | Attention and timing; Direct termination | **G4, G7, G8** [Slides 25, 27] |
| **After** | User reviews ($a_3^H$) [Slide 26] | Accept or override model prediction | Check outcomes and request follow-up | Cost of poor guesses; Refine together | **G9, G11, G16** [Slides 26, 27] |

#### From Reactive to Proactive AI
A core design lever across these phases is shifting from **reactive** systems (which only generate output after an explicit prompt) to **proactive** systems that decide *both* timing and content from multi-source context (user prompts, prior sessions, code) [Slide 28]:

$$
\text{Reactive: } \text{output} = \text{LM}(\text{prompt})
$$

$$
\text{Proactive: } (\text{when to show},\ \text{what to show}) = \text{LM}(\text{context})
$$

#### Before Interaction: User Mental Modeling with ToM-SWE
When users issue underspecified requests (e.g., `> make me a website`), standard coding agents execute ~100 actions and spend 30 minutes building the wrong product (e.g., a shopping guidance site instead of the user's personal academic site) [Slides 30–31]. **ToM-SWE** (Zhou et al. [incl. Chen], ICML 2026) pairs the primary SWE agent with a dedicated **Theory-of-Mind (ToM) Agent** backed by **External Hierarchical Memory** [Slides 31–33]:

```
                                   ToM-SWE Architecture [Slides 32–33]
┌──────────────┐      ┌───────────┐  "Instructions unclear.   ┌───────────┐  /search(website building...)  ┌──────────────────────────────┐
│ User Session │ ───▶ │ SWE Agent │   Consult ToM..."         │ ToM Agent │ ─────────────────────────────▶ │ External Hierarchical Memory │
│ "Make me a   │ ◀─── │           │ ◀──────────────────────── │           │ ◀───────────────────────────── │ 1. Overall User Model        │
│  website..." │      └───────────┘  "personal website,       └───────────┘  Results: {university          │ 2. Session User Model        │
└──────────────┘                      prefer Vercel; academic                 professor...}                │ 3. Raw Previous Sessions     │
                                      style; concise comms"         ▲                                      └──────────────────────────────┘
                                                                    └──── [Sleeptime] /update(tier, operation)
```

* **Sleeptime Memory Consolidation:** Offline/sleeptime updates consolidate raw previous sessions into session-level and overall user models—paralleling Letta's *Sleep-time Compute* (Lin et al.) and Anthropic's *Dreaming* memory pipeline (`Transcripts` $\leftrightarrow$ `Memory notes` $\leftrightarrow$ `Memory representations` $\leftrightarrow$ `Injected context`) [Slide 33].
* **In-the-Wild Usage ($n = 174$):** Across real deployments, ToM-SWE suggestions achieved **74.7% Accepted**, **11.5% Partial**, and **13.8% Rejected** [Slide 34].
* **Qualitative Scope & Limitations:** Users noted *"ToM helps me explicitly write out rules I already have in my previous conversations."* ToM-SWE is most useful for **somewhat underspecified queries that have prior context**, but **still struggles with very vague queries** [Slide 34].

#### During & After Interaction: Proactive Interventions Field Study
Kuo et al. [incl. Chen] (*Developer Interaction Patterns with Proactive AI: A Five-Day Field Study*, IUI 2026) instrumented **JetBrains Fleet** with proactive interventions across two phases of the coding workflow (`Implement functionality` $\rightarrow$ `Start iterating on code` $\rightarrow$ `Stop iterating on code` $\rightarrow$ `Committing / pushing changes`) [Slides 36–37]:
* **Intervention Triggers:** (1) *During code iteration*—detecting ambiguous prompts (*Formulating need*) or declined AI edits (*Executing idea*); and (2) *After writing code*—offering proactive **Code Review** before committing/pushing changes [Slides 36, 38].
* **Empirical Scale & Usability:** Over a 5-day longitudinal field study collecting **229 interactions across 5,732 intervention points** (~4.0% engagement rate), participants reported strong usability (% Agree + Strongly Agree): **93%** Quick to Learn, **87%** Easy to Use, **86%** Would use often, and **67%** Well Integrated [Slides 37–38].
* **Interaction Timing Insight:** Across Days 1–5, developer engagement shifted heavily away from mid-iteration interventions (*Iterate on Code*) and concentrated overwhelmingly in **Code Review** (post-coding) by Days 3–5, showing that proactive AI requires careful timing so it does not disrupt active flow [Slides 38, 40].

---

### 3. Pillar 2: Learning from Interaction in Agentic Contexts

#### Why Pre-Agent Preference Learning Breaks for Agents
In the pre-agent RLHF paradigm (Ouyang et al., NeurIPS 2022), preference learning compares two static single-turn outputs (`Response A` vs. `Response B`) for a single prompt [Slides 43–44]. In the agent era, learning must evaluate **multi-turn trajectories** (`Trajectory A` vs. `Trajectory B`) where **most user interactions never receive explicit ratings or feedback** [Slides 45–47]. While prior work relied on narrow proxies (e.g., unit tests or synthetic star ratings), real deployments produce vast streams of **unlabeled multi-turn interactions** containing rich implicit feedback [Slide 47].

#### PULSE: Efficiently Comparing Agent Designs in Deployment
Coding agents combine multiple architectural levers (Sumers et al., 2024)—language model, memory, reasoning and planning—making live A/B comparison expensive when explicit user ratings are sparse [Slide 48]. **PULSE** (Chen et al., *How can we assess human-agent interactions? Case studies in software agent design*, ICML 2026) leverages unlabeled trajectories via **Prediction-Powered Inference (PPI)** (Angelopoulos et al., Science 2023) in a two-stage pipeline [Slides 49–52]:

```
[Labeled + Unlabeled Trajectories]
        │
        ▼
1. Train rating predictor f: X -> R  (extracting interpretable interaction features from X)
        │
        ▼
2. Compute PPI-augmented effect size Delta_augment combining f, labeled (n_c), and unlabeled (N_c) runs
```

* **Statistical Formulation [Slide 51]:** For each design group $c \in \{A, B\}$, observe $n_c$ labeled samples $(X_i, Y_i)_{i=1}^{n_c} \sim \mathcal{D}$ and $N_c$ unlabeled trajectories $\tilde{X}_j \sim \mathcal{D}$ ($j = 1, \dots, N_c$). Given a trained rating predictor $f : \mathcal{X} \rightarrow \mathbb{R}$, the PPI mean estimator for group $c$ is:

$$
\hat{\mu}_c(\lambda_c) = \frac{1}{n_c} \sum_{i=1}^{n_c} Y_i + \lambda_c \left( \frac{1}{N_c} \sum_{j=1}^{N_c} f(\tilde{X}_j) - \frac{1}{n_c} \sum_{i=1}^{n_c} f(X_i) \right)
$$

Comparing designs $A$ and $B$ yields the PPI-augmented estimator versus the labeled-only naive baseline [Slide 51]:

$$
\hat{\Delta}_{\text{augment}} = \hat{\mu}_A(\hat{\lambda}_A) - \hat{\mu}_B(\hat{\lambda}_B) \qquad \text{vs.} \qquad \hat{\Delta}_{\text{naive}} = \frac{1}{n_A} \sum_{i \in A} Y_i - \frac{1}{n_B} \sum_{i \in B} Y_i
$$

* **Training $f$ Over High-Dimensional Trajectories $X$ [Slides 53–54]:** Rather than feeding raw, complex multi-turn action/observation trajectories $X$ directly into a black-box predictor, PULSE extracts structured behavioral and interaction signals—e.g., *Total user messages*, *Did the agent fail to test code?*, *User sentiment*, and *Did the agent commit code?*—to predict user rating $y$. This structured feature extraction **improves correlation by over 26%** compared to baselines given raw $X$ directly [Slide 54].
* **OpenHands Production Deployment Results (15k+ Users) [Slides 55–58]:** Deployed on **OpenHands** (65k+ GitHub stars, 400+ OSS contributors, 5M+ downloads) across multiple months and **over 15k users** (predominantly Python, JavaScript, TypeScript; ~80%+ English; top tasks: Fix Bugs, De novo Program, Add Feature; most sessions spanning 1–50 user messages) [Slides 55–56]:
  * **Component Impact on User Experience [Slide 57]:**
    * Changing the **LLM** had the largest effect (**6–8% difference**).
    * Changing the **reasoning strategy** had a smaller but statistically significant effect (**3% difference**, e.g., `No Plan -> Show Plan`).
    * Reducing **memory** had **no significant difference**.
  * **Statistical Efficiency [Slide 58]:** Across live comparisons (`Claude-3.7 -> Claude-4`, `Claude-4 -> GPT-5`, and `No Plan -> Show Plan`), **PULSE reduces confidence intervals by up to 40%** while remaining faithful to $\hat{\Delta}_{\text{naive}}$, resolving statistically significant gains (`Claude-3.7 -> Claude-4` and `No Plan -> Show Plan`) that were inconclusive under $\hat{\Delta}_{\text{naive}}$.

#### Implicit Interaction Signals for Model Development & Inference Control
Implicit user-agent signals also drive critic training and post-training RL [Slides 59–63]:

* **Rubric-Supervised Critic from Sparse Real-World Outcomes (Wang et al. [incl. Chen], COLM 2026) [Slides 59–60]:**

```
Real-World User-Agent   ──▶ Segments (Unit of work:      ──┬──▶ Dense Critic Rubrics (24 features, 100% of data) ──┐
Interactions                user -> bash/edit -> finish)   │                                                      ├──▶ Semi-Supervised
                                                           └──▶ Sparse Production Outcomes (PR merge/close,       │      Multi-Task Critic
                                                                commit code survival; 4–6% of data) ──────────────┘
                                                                       │
                      Predictions: task success (0.75), misunderstood intention (0.45), did not follow instruction (0.21), scope creep (0.73)
                      Applications: Best-of-K reranking  |  Early stopping  |  Trajectory selection for data curation
```

  Combining dense LLM-annotated rubrics (100% coverage) with sparse production signals (4–6% coverage) yields strong improvements across evaluation and test-time compute metrics (SWE-bench comparisons use mixed-outcome tasks) [Slide 60]:

| Capability / Metric | Baseline | Critic Model | Gain |
| :--- | :---: | :---: | :---: |
| **Predict real-world success** (Code-survival AUC) | `0.45` (Synthetic only) | **`0.69`** (Synthetic + real-world) | **+0.24 AUC** [Slide 60] |
| **Choose better solutions** (SWE-bench success, best of 8) | `57.9%` (Random selection) | **`73.8%`** (Critic selection) | **+15.9 pp** [Slide 60] |
| **Stop earlier** (Average attempts per task) | `8` (Exhaustive sampling) | **`1.35`** (Critic early stopping) | **83% fewer attempts** [Slide 60] |

* **Real-Time RL from Implied User Feedback (Cursor Composer, Mar 26, 2026) [Slide 61]:** Industrial coding agents operationalize this loop continuously—each real-time RL cycle collects **billions of tokens** from user interactions with the current checkpoint, distills them into reward signals from **implied user feedback**, and updates model weights [Slide 61].

---

### 4. Pillar 3: Understanding Downstream Effects of Agent Usage

Autonomous benchmarks such as SWE-bench measure behavioral equivalence of generated patches in isolation, missing how agent automation reshapes human cognition, codebase health, and workforce skills [Slide 65].

#### Copilots vs. Coding Agents: Productivity Up, Understanding Down
In *Code with Me or for Me?* (Chen et al., CHI 2026), developers completed tasks with **GitHub Copilot** vs. **OpenHands** [Slides 66–68]:
* **Task Correctness Rate:** Coding agents substantially outperformed copilots (~**0.60** vs. ~**0.25** task correctness rate) [Slide 67].
* **Developer Experience Survey (`OpenHands` vs. `GitHub Copilot`) [Slide 68]:**

| Statement | Agree / Strongly Agree | Disagree / Strongly Disagree |
| :--- | :---: | :---: |
| **C1:** Experienced less cognitive load using OpenHands | **75%** | 10% |
| **C2:** Able to accomplish new tasks with OpenHands | **70%** | 5% |
| **C3:** Able to accomplish tasks faster with OpenHands | **50%** | 35% |
| **C4:** More in the flow using OpenHands | **45%** | 30% |
| **C5:** More satisfied using OpenHands | **45%** | 40% |
| **C6:** **Better understanding of OpenHands outputs** | **25%** | **55%** |

#### Measuring Code Comprehension with On-the-Fly Quizzes (*(Im)Paired Programming*)
To rigorously test the understanding gap, Balepur et al. [incl. Chen] (*(Im)Paired Programming: Coding Agents Improve Productivity but Harm Understanding*, NAACL 2027) ran a controlled study comparing **Group A: Agent** (AI directly edits user's code, $n = 27$) vs. **Group B: Chat** (chatbot provides high-level syntax; user writes code, $n = 27$) across a three-stage workflow [Slides 69–78]:
1. **Step 1 — Initial Website Task:** Users build a web app (e.g., *Zic-Zac-Zoe*) to pass test cases using their assigned tool [Slide 70].
2. **Step 2 — Personalized On-the-Fly Comprehension Quiz:** Because every participant generates unique code, predefined flashcards fail. Instead, an **LLM + AST (`import ast`) agent** parses each user's actual submitted code and instantiates base question templates into personalized questions in real time, operationalizing programmer comprehension dimensions from Wyrich et al. (2023) [Slides 71–73]:
   * *(1) Multi-Select (Memory):* e.g., *"What JS functions exist in the code?"*
   * *(2) Comparison (Authorship):* e.g., *"Which code snippets is yours?"*
   * *(3) Multiple-Choice (Purpose/Behavior):* e.g., *"What would happen if `id` changed?"*
3. **Step 3 — Surprise Extension Task Without Agents:** Users must implement three additional requirements with only the chatbot (no agent), testing transferable understanding [Slide 74].

* **Quantitative Results ($n = 27$ per group) [Slides 75–78]:**

| Evaluation Stage | Pattern (Chat vs. Agent) | Statistical Result | Key Takeaway |
| :--- | :--- | :---: | :--- |
| **Initial Task Completion** | Agent (~0.95) $\gg$ Chat (~0.55) | $p = 0.00,\ d = 1.4$ | Users are far more productive with agents [Slide 75] |
| **Comprehension Questions** | Chat (~0.82) $\gg$ Agent (~0.67) | $p = 0.00,\ d = 0.9$ | On-the-fly quizzes expose significantly poorer code understanding under agents [Slide 76] |
| **Extension Task (All Users)** | Agent (~0.53) $>$ Chat (~0.45) | $p = 0.45,\ d = 0.2$ | Slight, non-significant advantage for agent users overall [Slide 77] |
| **Extension Task ($\text{Initial} > 0.50$)** | Chat (~0.69) $>$ Agent (~0.53) | $p = 0.18,\ d = 0.5$ | Reversal after conditioning on initial success shows agent extension gains came mostly from higher starting accuracy [Slide 78] |

* **What Differentiates "Top Users" on Comprehension [Slide 79]:**
  1. *Avoid "lazy" prompting—use technical syntax:*

| Prompting Strategy | Comprehension ($\uparrow$) |
| :--- | :---: |
| Asking the agent to explain the codebase (*"First, explain the whole project"*) | `0.635` |
| Copying criteria (*"Add a status element in a paragraph tag..."*) | `0.654` |
| Iterative debugging (*"Now there is a problem where it only shows player B..."*) | `0.692` |
| Turning criteria into syntax (*"Broadcast `statusMessage` to a `p` tag under the `h1` tag"*) | **`0.743`** |

  2. *Actually read edits individually rather than auto-accepting:*

| Review Interaction | Comprehension ($\uparrow$) |
| :--- | :---: |
| Auto-Accept | `0.615` |
| Override Changes | `0.661` |
| Hit Accept (All) | `0.664` |
| **Hit Accept (Each)** | **`0.777`** |

  3. *Strive for simpler code:* Linear regression ($y_{\text{out}} = \text{Comprehension}$) shows negative coefficient estimates ($\beta < 0$) for **Lines of Code**, **Volume**, and **Proportion of Comments** (and slightly positive for Entropy), indicating verbose, comment-heavy code reduces comprehension [Slide 79].

#### Downstream Maintainability: Verbose Agent Code Hurts Agents Too
Patel et al. [incl. Chen] (*Is Agent Code Less Maintainable Than Human Code?*, EMNLP 2026) evaluated downstream coding agents building on top of prior **agent-authored (`AA`)** vs. **human-authored (`HA`)** code [Slide 80]:

| Downstream Task Type | Average $\Delta$ Resolve Rate (`AA - HA`) |
| :--- | :---: |
| **Bug fixes** | **-4.05 pp** [Slide 80] |
| **Feature implementation** | **-6.25 pp** [Slide 80] |
| **Feature + refactoring** | **-6.82 pp** [Slide 80] |
| **Refactoring** | **-8.21 pp** [Slide 80] |

* **Root Causes [Slide 80]:** (1) Agent edits tend to **add more lines** than humans ($p = 0.04$); (2) agents tend to **add input validation or error-handling code** and fail to handle it properly in follow-up code ($p = 0.01$).

#### Upskilling Novices to Collaborate with Agents
Because employers increasingly evaluate AI fluency (e.g., **Forward Deployed Engineer (FDE)** roles bridging pilot prototypes and production systems), Padmakumar et al. [incl. Chen] (*Upskilling Together: Learning Workplace Skills with AI Agents*) studied whether structured training changes novice agent-collaboration trajectories [Slides 81–86]:
* **Study Pipeline:** `Pre-assessment` $\rightarrow$ `Students Work With Claude Code or Codex` across **10 Modules / 32 FDE Tasks** $\rightarrow$ `Post-assessment`, graded with holistic rubrics across three FDE dimensions (with top performers referred to companies) [Slides 83–84].
* **Rubric Score Gains (`Claude Code` vs. `Codex`) [Slides 84–85]:**

| FDE Evaluation Dimension | Claude Code Gain | Codex Gain |
| :--- | :---: | :---: |
| **Requirements Elicitation** | **+0.23\*\*\*** | **+0.18\*\*\*** |
| **Prototyping** | **+0.38\*\*\*** | **+0.28\*\*\*** |
| **Slide Presentation** | **+0.21\*\*\*** | **+0.09\*\*** |

  Learning is **non-linear** (Requirements Elicitation median rises from **0.30** pre to **0.54** post), with creative students achieving outsized gains [Slide 85].
* **Week 1 $\rightarrow$ Week 4 Behavioral Shifts [Slide 86]:**
  * *Collaboration mode:* Human-only (`H5`) drops **35% $\rightarrow$ 22%**, Shared but human-led (`H3–H4`) rises **41% $\rightarrow$ 48%**, and Agent-led (`H1–H2`) rises **24% $\rightarrow$ 30%**.
  * *Familiarity with AI agents (Mean [95% CI]):* **+1.29 [+0.78, +1.79]** for Claude Code vs. **+0.92 [+0.50, +1.35]** for Codex.
  * *Oversight in recorded workflows ($\Delta$ pp):* Significant increases in **Reviewing AI output (+13\* pp)** and **Editing AI output (+13\* pp)**, alongside **Writing detailed prompts (+7 pp)** and stable **Reading own deliverable (+0 pp)** [Slide 86].

## Data Science & Engineering Takeaways
* **When to design collaborative, interactive, or proactive agent patterns:**
  * Use **process-centric scaffolding** (presenting intermediate summaries, checking assumptions, asking for data provenance) in exploratory domains like data science, finance, science, and education where missing domain context invalidates end-to-end autonomy [Slides 2–5].
  * Add **user mental modeling (`ToM-SWE`)** with hierarchical memory (`Overall`, `Session`, `Raw`) and offline/sleeptime consolidation when users repeatedly issue moderately underspecified queries anchored in prior cross-session context [Slides 31–34].
  * Trigger **proactive interventions at natural task boundaries** (e.g., post-coding **Code Review** before commit/push) rather than interrupting active editing loops [Slides 36, 38].
  * Use **PULSE (PPI)** for online agent harness A/B testing whenever explicit user ratings are sparse but unlabeled interaction logs are abundant—cutting confidence interval widths by up to 40% [Slides 49–58].
  * Train **rubric-supervised multi-task critics** combining 100%-coverage dense rubrics with 4–6% sparse production outcomes (PR merges, code survival) for best-of-$K$ reranking, early stopping, and trajectory curation [Slides 59–60].
* **When NOT to use these techniques (Anti-Patterns):**
  * Do **not** assume end-to-end "fire-and-forget" code generation is optimal when human owners must subsequently maintain, extend, or verify the codebase—comprehension drops substantially ($d = 0.9$) and verbose agent edits degrade future resolve rates by 4–8 pp [Slides 2, 76, 80].
  * Do **not** deploy `ToM-SWE`-style memory lookup expecting it to rescue *completely vague* queries lacking prior context—explicit clarification remains necessary [Slide 34].
  * Do **not** fire proactive suggestions mid-flow during active code iteration without high-precision timing; empirical engagement migrates strongly away from mid-iteration prompts toward post-coding review [Slide 38].
  * Do **not** train reward/rating predictors $f$ directly on raw, high-dimensional multi-turn logs $X$ when interpretable behavioral features (user sentiment, test-execution checks, commit events, turn counts) improve rating correlation by >26% [Slides 53–54].
* **Critical Failure Modes & Gotchas:**
  * *Code comprehension illusion:* Lower perceived cognitive load (75% agree) and high initial pass rates (~95%) mask severe understanding loss (55% report worse understanding; quiz accuracy drops from ~0.82 to ~0.67), which surfaces when users must extend code without the agent [Slides 68, 75–78].
  * *Auto-accept & lazy prompting traps:* Using `Auto-Accept` (`0.615` comprehension) or asking the agent to explain the whole project (`0.635`) correlates with much weaker understanding than per-edit acceptance (`Hit Accept (Each)`, `0.777`) and syntax-level prompting (`0.743`) [Slide 79].
  * *Compounding agent-code technical debt:* Agent-generated code adds more lines ($p = 0.04$) and mishandled validation/error handling ($p = 0.01$), penalizing future agent refactoring by up to `-8.21 pp` [Slide 80].
  * *Low-impact harness tuning:* In large-scale OpenHands deployments, swapping the underlying LLM (6–8%) and surfacing explicit reasoning plans (3%) mattered significantly, whereas shrinking memory showed no significant UX impact—prioritize A/B budget accordingly [Slides 57–58].
* **Evaluation Criteria for Collaborative Agents:**
  * Pair **offline task-completion benchmarks** with **online PPI-augmented user-experience metrics** (`PULSE`) and **sparse production outcomes** (PR merge rate, commit code survival AUC) [Slides 51, 58–60].
  * Evaluate **human comprehension dynamically** via LLM+AST personalized quizzes covering Memory, Authorship, and Purpose/Behavior rather than static flashcards [Slides 72–73].
  * Track **longitudinal downstream quality**: multi-step code maintainability (`AA - HA` resolve rate delta) and human oversight behaviors (rate of reviewing and editing AI outputs) [Slides 80, 86].

## Key Readings & References
* [Valerie Chen](https://valeriechen.github.io/) — Guest lecturer (Stanford University) presenting *"Rethinking Human-AI Collaboration in the Agentic Era"* [Slide 1].
* [Guidelines for Human-AI Interaction](https://www.microsoft.com/en-us/research/publication/guidelines-for-human-ai-interaction/) — Amershi et al. (CHI 2019); establishes 18 Human-AI guidelines (G1–G18) across four lifecycle stages and anchors the 2019-vs.-agent-era interaction comparison [Slides 20–21, 24–27, 29, 35, 42].
* [Completion ≠ Collaboration: Scaling Collaborative Effort with Agents](https://arxiv.org/abs/2510.25744) — Shen*, Chen* et al. (ACL Findings 2026); introduces the Seattle coffee-shop data science case study contrasting end-to-end completion against scaffolded process-centric collaboration [Slides 2–4].
* [How can we assess human-agent interactions? Case studies in software agent design](https://arxiv.org/abs/2510.09801) — Chen et al. (ICML 2026); presents PULSE, combining interpretable trajectory features and PPI across 15k+ OpenHands users to tighten design-comparison confidence intervals by up to 40% [Slides 49–58].
* [Code with Me or for Me? How Increasing AI Automation Transforms Developer Workflows](https://arxiv.org/abs/2507.08149) — Chen et al. (CHI 2026); compares GitHub Copilot and OpenHands on correctness (~0.60 vs. ~0.25), cognitive load (75% lower), and output understanding (55% worse) [Slides 66–68].
* [(Im)Paired Programming: Coding Agents Improve Productivity but Harm Understanding](https://arxiv.org/abs/2607.26375) — Balepur et al. [incl. Chen] (NAACL 2027); deploys LLM+AST on-the-fly personalized quizzes ($n = 27$ per group) demonstrating higher completion ($d = 1.4$) alongside lower comprehension ($d = 0.9$) and analyzing top-user review/prompting habits [Slides 69–79].
* [Mixed-Initiative Interaction](https://www.microsoft.com/en-us/research/publication/mixed-initiative-interaction/) — Hearst et al. (IEEE Intelligent Systems 1999); defines mixed-initiative interaction as human and computer each contributing what they do best at the most appropriate time [Slide 17].
* [Principles of Mixed-Initiative User Interfaces](https://www.microsoft.com/en-us/research/publication/principles-mixed-initiative-user-interfaces/) — Horvitz (CHI 1999); articulates 12 mixed-initiative principles (illustrated via LookOut) mapped to before/during/after agent workflows [Slides 18–19, 24–26].
* [TOM-SWE: User Mental Modeling for Software Engineering Agents](https://arxiv.org/abs/2510.21903) — Zhou et al. [incl. Chen] (ICML 2026); pairs a SWE agent with a Theory-of-Mind agent and three-tier hierarchical memory with sleeptime updates, achieving 74.7% acceptance across $n = 174$ real-world queries [Slides 31–34].
* [Developer Interaction Patterns with Proactive AI: A Five-Day Field Study](https://arxiv.org/abs/2601.10253) — Kuo et al. [incl. Chen] (IUI 2026); 5-day JetBrains Fleet study (229 interactions across 5,732 intervention points) showing high usability and growing user preference for post-coding review over mid-iteration interruptions [Slides 36–38].
* [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155) — Ouyang et al. (NeurIPS 2022); represents the pre-agent single-turn preference-comparison paradigm contrasted against multi-turn agent trajectory learning [Slide 44].
* [Cognitive Architectures for Language Agents](https://arxiv.org/abs/2309.02427) — Sumers et al. (2024); frames coding agents as modular assemblies of LLM, memory, and reasoning/planning components for deployment optimization [Slides 48, 57].
* [Prediction-Powered Inference](https://arxiv.org/abs/2301.09633) — Angelopoulos et al. (Science 2023); provides the statistical estimator $\hat{\mu}_c(\lambda_c)$ enabling PULSE to incorporate large unlabeled interaction logs into unbiased effect-size estimation [Slide 51].
* [A Rubric-Supervised Critic from Sparse Real-World Outcomes](https://arxiv.org/abs/2603.03800) — Wang et al. [incl. Chen] (COLM 2026); trains a semi-supervised multi-task critic from 24 dense rubrics (100% coverage) and sparse production signals (4–6% coverage), raising code-survival AUC to 0.69, SWE-bench best-of-8 to 73.8%, and cutting attempts by 83% [Slides 59–60].
* [40 Years of Designing Code Comprehension Experiments: A Systematic Mapping Study](https://doi.org/10.1145/3626522) — Wyrich et al. (2023); underpins the programmer understanding taxonomy (Memory, Authorship, Purpose/Behavior) and surprise extension-task evaluation in *(Im)Paired Programming* [Slides 73–74].
* [Is Agent Code Less Maintainable Than Human Code?](https://arxiv.org/abs/2606.21804) — Patel et al. [incl. Chen] (EMNLP 2026); quantifies downstream resolve-rate drops (`-4.05 pp` to `-8.21 pp`) when agents build on agent-authored vs. human-authored code due to verbosity ($p = 0.04$) and mishandled validation/error handling ($p = 0.01$) [Slide 80].

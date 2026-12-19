---
course_id: "cmu-11768"
item_id: "L04"
title: "Agent Capabilities 3: Skills and Memory"
date: "Thu, Sep 3"
video_url: "https://www.youtube.com/watch?v=6zigF2a-2Pw&list=PLSN0qpDfUvTM&index=4"
slides_url: "https://www.cmu-agents.com/slides/lecture-04-memory-and-skills.pdf"
tags: [agent-memory, agent-skills, progressive-disclosure, skill-induction, workflow-memory, memory-consolidation]
---

# L04: Agent Capabilities 3: Skills and Memory

## Executive Summary
Even million-token context windows eventually overflow across multi-task lifespans, and raw interaction traces are too costly and noisy to carry forward verbatim. External memory and reusable **skills** solve this by persisting inspectable, model-portable procedural and factual artifacts outside the context window so agents improve across tasks without retraining weights or starting from scratch. Building effective memory-and-skill systems requires managing the full lifecycle: standardized progressive disclosure for authored skills, conflict-aware external memory operations, choosing between flexible text workflows and testable executable code skills (or polymorphic interfaces), learning generalizable strategies from failures, pruning unused skills to prevent over-retrieval distraction, and training skill inducers end-to-end with multi-task reinforcement learning.

## Core Concepts, Diagrams & Architecture

### 1. Updating Agents Across Tasks: Taxonomy of Experience, Memory & Skills
Real-world agent tasks exhibit substantial recurring substructure (e.g., searching a shopping site via `goto store -> find search box -> fill(query) -> click Search` before diverging into task-specific finishes like adding to a wish list vs. reporting a price range) [02:07](https://youtu.be/6zigF2a-2Pw?t=127) [Slide 2]. Rather than re-discovering these procedures on every episode, agents can be updated across three storage locations [04:40](https://youtu.be/6zigF2a-2Pw?t=280) [Slide 3]:

| Location | Pros | Cons |
| :--- | :--- | :--- |
| **Context Window** | High fidelity to what happened | Costly, noisy, does not decide what matters [04:49](https://youtu.be/6zigF2a-2Pw?t=289) |
| **External Artifacts** *(focus of L04)* | Inspectable, editable, retrievable, portable across models [06:26](https://youtu.be/6zigF2a-2Pw?t=386) | Must be induced, selected, and maintained [04:12](https://youtu.be/6zigF2a-2Pw?t=252) |
| **Model Weights** *(SFT / RL)* | Faster inference, broad behavior change | Slower updates, opaque, model-specific [06:45](https://youtu.be/6zigF2a-2Pw?t=405) |

Externalized agent experience falls into three granularity levels [09:19](https://youtu.be/6zigF2a-2Pw?t=559) [Slide 4]:
* **Episode:** Full trace of every observation, action, and chain-of-thought—maximum fidelity and token cost; useful when exact products, prices, or sequences matter again [09:27](https://youtu.be/6zigF2a-2Pw?t=567), [42:42](https://youtu.be/6zigF2a-2Pw?t=2562).
* **Fact:** Declarative knowledge about the user or environment (e.g., *"This store shows prices only on the product page."*)—useful when facts recur or need updating [10:06](https://youtu.be/6zigF2a-2Pw?t=606).
* **Skill:** Reusable procedural knowledge about *how to act* (e.g., `fill search box -> click search -> open result`) abstracted from instance specifics—useful only when the subtask repeats [11:02](https://youtu.be/6zigF2a-2Pw?t=662), [11:35](https://youtu.be/6zigF2a-2Pw?t=695).

**Memory vs. Skill Intersection** [11:44](https://youtu.be/6zigF2a-2Pw?t=704) [Slide 5]:
* **Memory** is information saved from the agent's own interactions (e.g., a previous product purchased).
* **Skill** is reusable knowledge about how to act in code, text, or both (e.g., a human-written release checklist).
* **Induced Skill** sits at their intersection: a reusable procedure the agent extracts from its own prior episodes [12:22](https://youtu.be/6zigF2a-2Pw?t=742).

**Skill Creation Pathways** [12:54](https://youtu.be/6zigF2a-2Pw?t=774) [Slide 6]:

| Dimension | Skills as Instructions (Human-Authored) | Skills as Learning (Agent-Induced) |
| :--- | :--- | :--- |
| **Author** | Person or organization | The agent |
| **Source** | Existing expertise, policy, documentation | Its own episodes and outcomes |
| **Strength** | Known intent and provenance [13:12](https://youtu.be/6zigF2a-2Pw?t=792) | Works where the skill must be discovered [13:23](https://youtu.be/6zigF2a-2Pw?t=803) |
| **Main Burden** | Expert time to write and maintain [13:20](https://youtu.be/6zigF2a-2Pw?t=800) | Judging outcomes, verification, curation [13:39](https://youtu.be/6zigF2a-2Pw?t=819) |

### 2. Authored Skills, AgentSkills Standard & Progressive Disclosure
When a user repeatedly gives an agent the same fixed specification (e.g., reviewing Python PRs with Black 88-char formatting, custom Ruff rules, type hints, Google-style docstrings, and Pytest), packaging it as a file-based skill avoids manual repetition [14:15](https://youtu.be/6zigF2a-2Pw?t=855) [Slide 8]. Under the **AgentSkills** standard [15:31](https://youtu.be/6zigF2a-2Pw?t=931), [21:08](https://youtu.be/6zigF2a-2Pw?t=1268) [Slide 9], a skill is a directory containing a required `SKILL.md` (YAML frontmatter with `name`, `description`, and `triggers`, followed by Markdown instructions—balancing human and machine readability [21:59](https://youtu.be/6zigF2a-2Pw?t=1319)) plus optional bundled assets:

```
python-review/
├── SKILL.md       # Required: YAML metadata + Markdown instructions (textual skill)
├── scripts/       # Optional: executable code (programmatic skill)
├── references/    # Optional: supplementary documentation loaded on demand
└── assets/        # Optional: templates and resources (e.g., Jinja templates)
```

To avoid bloating the context window with every installed skill, harnesses implement **Progressive Disclosure** across three levels [17:41](https://youtu.be/6zigF2a-2Pw?t=1061), [24:36](https://youtu.be/6zigF2a-2Pw?t=1476) [Slides 9–11]:

| Level | Artifact | Context Window Behavior & Tool Flow (HermesAgent Example) |
| :--- | :--- | :--- |
| **1** | `SKILL.md` YAML metadata (`name`, `description`) | Always loaded in the system prompt under `<available_skills>` ($\approx 3\text{k}$ tokens in Hermes) [19:45](https://youtu.be/6zigF2a-2Pw?t=1185) [Slides 10–11] |
| **2** | `SKILL.md` Markdown body | Loaded once as a tool result when the model calls `skill_view('python-review')` (or `invoke_skill`) [25:37](https://youtu.be/6zigF2a-2Pw?t=1537) [Slide 11] |
| **3** | Bundled files (`scripts/`, `references/`, `assets/`) | Scripts run in terminal so only **script output** enters context (code itself never enters); reference docs load only when requested via `skill_view('python-review', 'references/docstring-style.md')` [26:00](https://youtu.be/6zigF2a-2Pw?t=1560) [Slide 11] |

* **Skill Sources & Maintenance:** Packages can be *bundled* with the harness, *installed/written* by humans (e.g., under `.agents/skills/`), or *created by the agent* (e.g., Hermes's `skill_manage` to create/patch/delete; OpenHands's `/skill-creator` drafting from a completed workflow) [29:36](https://youtu.be/6zigF2a-2Pw?t=1776) [Slide 14]. OpenHands advises drafting skills immediately after a completed workflow rather than from scratch, then iteratively maintaining them [30:06](https://youtu.be/6zigF2a-2Pw?t=1806), [30:47](https://youtu.be/6zigF2a-2Pw?t=1847) [Slide 15]:
  `review skill -> log each run -> score each run (model judge counts suggestions humans kept) -> find recurring failures (e.g., ~15% ignoring repo conventions, ~10% approving PRs with critical flaws) -> patch SKILL.md`.
* **Empirical Gains & Limits (SkillsBench):** Evaluated across 87 quality-filtered real-work tasks in 8 domains (curated from 2,014,000 deduplicated ecosystem skills and 400 submitted tasks, run across 18 model–harness configurations including OpenHands, Claude Code, Codex CLI, and Gemini CLI for 9,396 pytest-verified trajectories) [26:37](https://youtu.be/6zigF2a-2Pw?t=1597) [Slide 12]:
  * Curated human-authored skills raise the average pass rate from **33.9% to 50.5%** (**+16.6 pp**) [28:22](https://youtu.be/6zigF2a-2Pw?t=1702) [Slide 13].
  * **Focused skills outperform large bundles:** Tasks with 1–3 skills improve more than tasks with $\ge 4$ skills, and shorter `SKILL.md` files yield larger gains [28:44](https://youtu.be/6zigF2a-2Pw?t=1724) [Slide 13].
  * **Negative transfer:** Skills still **hurt performance on 13 of 87 tasks** by displacing a better default strategy [29:12](https://youtu.be/6zigF2a-2Pw?t=1752) [Slide 13]. Furthermore, asking models to generate skills *a priori* from a task description alone degrades performance [30:18](https://youtu.be/6zigF2a-2Pw?t=1818).

### 3. External Memory Architectures: Facts, Feedback & Episodes
Foundational agent memory systems store facts, reflections, or full trajectories outside the context window:
* **OS-Inspired Hierarchical Memory (MemGPT; Packer et al., 2023):** Treats the finite context window as fast RAM and external databases as slower disk, with reads and writes issued via model tool calls [32:51](https://youtu.be/6zigF2a-2Pw?t=1971) [Slide 17]:

```
┌──────────────────────── LLM Finite Context Window ────────────────────────┐
│ [System Instructions]  [Working Context]  [FIFO Queue]  -> [Output Buffer]│
│  (Read-Only static)    (R/W via funcs)    (R/W via QM)                    │
└───────────────────────────────▲──────────────▲────┬───────────────────────┘
                                │              │    │
 [Archival Storage] ◀──▶ [Function Executor] ◀─┼──▶ [Queue Manager] ──▶ [Recall Storage]
   (R/W via funcs)              ▲              │                         (Write via QM,
                                └──────────────┴────────────────────────  Read via funcs)
```

* **Conflict-Aware Memory Updates (Mem0; Chhikara et al., 2025):** Append-only memories become stale when user facts change (e.g., changing jobs or being laid off) [35:06](https://youtu.be/6zigF2a-2Pw?t=2106). Mem0 runs a two-phase pipeline [35:27](https://youtu.be/6zigF2a-2Pw?t=2127) [Slide 18]:
  1. *Extraction Phase:* An LLM extracts candidate memories from incoming messages plus a conversation summary and the last $m$ messages.
  2. *Update Phase:* Embedding retrieval fetches the top-$s$ similar memories from the database, and an LLM issues a tool call selecting one of four actions: `ADD` (nothing similar stored), `UPDATE` (messages modify an existing memory), `DELETE` (messages negate an existing memory), or `NOOP` (duplicate or irrelevant). Conceptually, this acts as a text-based analog to DeltaNet overwriting stored values instead of append-only linear attention [38:00](https://youtu.be/6zigF2a-2Pw?t=2280).
* **Verbal Trajectory Feedback (Reflexion; Shinn et al., NeurIPS 2023):** Improves multi-attempt performance via `attempt -> evaluator: predict reward -> reflection: generate feedback -> retry the same task`, conditioning subsequent attempts on concise natural-language diagnosis of what went wrong (e.g., naming a single battle instead of the full campaign) [39:08](https://youtu.be/6zigF2a-2Pw?t=2348) [Slide 19].
* **Similar-Trajectory Conditioning (ExpeL, Agent S, Synapse, ICAL):** Stores whole trajectories (successes and failures, optionally rewritten/annotated) gathered offline, online, or hand-written, and retrieves the top-similar runs via text embeddings of task descriptions (optionally filtered by domain) as few-shot in-context examples plus extracted insights—"RAG for agents" [41:23](https://youtu.be/6zigF2a-2Pw?t=2483), [42:24](https://youtu.be/6zigF2a-2Pw?t=2544), [43:22](https://youtu.be/6zigF2a-2Pw?t=2602) [Slide 20].

### 4. Online Skill Induction: Text Workflows vs. Executable Code
Drawing on program induction and library learning precursors—**Voyager** (hierarchical Minecraft JS skills with automatic curriculum and self-verification), **DreamCoder** (library compression over solved programs), **Stitch** (fast symbolic compression), **LAPS** (NL-guided induction/search), and **LILO** (LLM + Stitch + LLM documentation) [46:49](https://youtu.be/6zigF2a-2Pw?t=2809) [Slide 23]—modern agents induce skills in an **online evaluation setting** where tasks arrive sequentially, successful episodes update skill memory before the next task arrives, and cumulative success rate is tracked over the stream [48:28](https://youtu.be/6zigF2a-2Pw?t=2908) [Slide 24].

Every induced skill follows a three-stage **Skill Lifecycle** [50:33](https://youtu.be/6zigF2a-2Pw?t=3033) [Slide 25]:
```
LEARN:    episode  ──▶ judge ──▶ induce ──▶ admit ──▶ memory
USE:      memory   ──▶ select/retrieve ──▶ act ──▶ outcomes
MAINTAIN: outcomes ──▶ add ──▶ repair ──▶ retire ──▶ memory
```

#### Textual Workflows: Agent Workflow Memory (AWM; Wang et al., ICLR 2025)
AWM applies an LLM judge to each completed episode (admitting only episodes predicted to be correct so errors do not pollute memory [53:14](https://youtu.be/6zigF2a-2Pw?t=3194)), then few-shot prompts an LLM to extract common non-overlapping sub-routines of at least two steps with descriptive variable placeholders (e.g., `fill(757, "{term}")`), storing them as text + action templates in context [51:32](https://youtu.be/6zigF2a-2Pw?t=3092) [Slides 26–27]. On online WebArena map tasks, AWM compounds simpler workflows (finding a place, getting coordinates/routes) into complex multi-step tasks, widening the cumulative success rate gap over a memoryless baseline to **22.5 percentage points** after 40 examples [54:23](https://youtu.be/6zigF2a-2Pw?t=3263) [Slide 28].

#### Programmatic Code Skills: Agent Skill Induction (ASI; Wang et al., COLM 2025) & SkillWeaver (Zheng et al., 2025)
Instead of prompting the agent to mimic text hints step by step, **ASI** induces typed Python functions with docstrings and usage examples (e.g., `search_reviews(search_box_id, search_button_id, search_term)`) that are registered directly as callable tools [55:33](https://youtu.be/6zigF2a-2Pw?t=3333), [57:36](https://youtu.be/6zigF2a-2Pw?t=3456) [Slides 29–30]. Crucially, ASI prompts the LM to rewrite the original episode using the proposed functions and **executes** the rewritten trajectory against the environment before passing the resulting state to the judge—verifying both functional correctness and actual skill usage prior to memory admission [58:33](https://youtu.be/6zigF2a-2Pw?t=3513) [Slide 30]. **SkillWeaver** extends this admission loop (`propose_skill -> practice -> reward_model -> memory.add / revise`) with static code linting—for example, flagging an unused `color` parameter in an induced `identify_pill` function and patching the function before storage [59:30](https://youtu.be/6zigF2a-2Pw?t=3570) [Slide 31].

* **Task Compression & Efficiency Gains:** Because GUI agents pay heavy token and latency overhead to re-observe screenshots and generate chain-of-thought on every turn [62:23](https://youtu.be/6zigF2a-2Pw?t=3743), collapsing multi-step workflows into one tool call yields dramatic compression—for instance, updating both billing and shipping addresses drops from hitting the **50-step cap** (no memory) to **4 steps** with code skills (`navigate_to_address_settings`, `update_address_details`) [61:12](https://youtu.be/6zigF2a-2Pw?t=3672) [Slide 32]. Averaged over five WebArena sites with repeated structure [62:48](https://youtu.be/6zigF2a-2Pw?t=3768) [Slide 33]:

| Representation | Checkpoints Reached ($\uparrow$) | Steps per Task ($\downarrow$) | Strengths | Weaknesses |
| :--- | :---: | :---: | :--- | :--- |
| **No Memory** *(baseline)* | 41.3% | 24.5 | No maintenance overhead | Redundant exploration, hits step caps |
| **Retrieved Episode** *(Slide 36)* | — | — | Preserves concrete behavior | Long, hard to transfer |
| **Text Skills** *(AWM)* | 59.5% | 20.6 | Flexible guidance; agent adapts to UI changes | Manual; agent still emits every low-level step |
| **Code Skills** *(ASI)* | **80.2%** | **15.0** | Executable, testable, hierarchical, efficient | Rigid; breaks when DOM/UI changes |

#### Cross-Site Generalization & Polymorphic Skills (PolySkill; Yu et al., ICLR 2026)
Code skills are brittle across environments: a `sort_listings` skill induced on a WebArena shopping site calls `select_option` on a dropdown, which breaks on `target.com` where Sort opens a sidebar of radio buttons [63:21](https://youtu.be/6zigF2a-2Pw?t=3801) [Slide 34]. **PolySkill** solves this with object-oriented abstraction [64:20](https://youtu.be/6zigF2a-2Pw?t=3860) [Slide 35]:
* An **Abstract Domain Class** (e.g., `AbstractShoppingSite`) defines primitive method signatures (`search_product`, `add_to_cart`, `checkout`) and writes higher-level **compositional skills** (`find_and_add_to_cart`, `purchase_item`) once against those abstract methods.
* Each site subclass (`AmazonWebsite`, `TargetWebsite`) implements only the site-specific primitive browser actions, enabling cross-site reuse while keeping only the active site's implementations in context [65:14](https://youtu.be/6zigF2a-2Pw?t=3914).

### 5. Lifecycle Challenges: Failures, Judges, Over-Retrieval, Consolidation & RL Training
* **Learning from Failures (ReasoningBank; Ouyang et al., ICLR 2026):** Purely positive induction wastes signal from failed episodes. For example, searching `"Bluetooth headphones Sony"` on a store with OR-search semantics returns 5,578 results across departments, exhausting the step limit during pagination; ReasoningBank induces high-level text **strategies** from such failures (*"Search query optimization"*, *"Adjust number of items displayed per page"*, *"Use filters available"*) [66:22](https://youtu.be/6zigF2a-2Pw?t=3982) [Slide 38]. On WebArena shopping (Gemini-2.5-flash; no-memory baseline **39.0%**), adding failure episodes helps strategy induction substantially but hurts workflow induction [67:52](https://youtu.be/6zigF2a-2Pw?t=4072) [Slide 39]:
  * **Synapse** (trajectories): $40.6\% \rightarrow 41.7\%$ (minimal gain)
  * **AWM** (workflows): $44.4\% \rightarrow 42.2\%$ (**degrades** by $-2.2$ pp)
  * **ReasoningBank** (strategies): $46.5\% \rightarrow \mathbf{49.7\%}$ (**improves** by $+3.2$ pp)
* **Judge Calibration Sensitivity:** Because online induction relies on an imperfect LLM-as-a-Judge to label trajectories, ReasoningBank simulated judge accuracy from 100% (oracle) down to 50% (coin flip) [68:50](https://youtu.be/6zigF2a-2Pw?t=4130) [Slide 40]. Success rate falls from **52.4%** (100% accuracy) to **49.7%** (90%), **48.7%** (80%), **49.7%** (70%), and **47.6%** (60% and 50%)—demonstrating sensitivity to judge quality while still outperforming no memory (39.0%) across a broad calibration range [69:56](https://youtu.be/6zigF2a-2Pw?t=4196).
* **The Cost of Over-Retrieval:** Retrieving too many memories degrades performance just as large skill bundles do in SkillsBench [70:25](https://youtu.be/6zigF2a-2Pw?t=4225) [Slide 41]. In ReasoningBank on WebArena shopping, success rate jumps from **39.0%** ($k=0$) to **49.7%** ($k=1$), then steadily declines to **46.0%** ($k=2$), **45.5%** ($k=3$), and **44.4%** ($k=4$) due to irrelevant retrieved items and model distraction [71:03](https://youtu.be/6zigF2a-2Pw?t=4263).
* **Memory Consolidation & Forgetting (TroVE; Wang et al., ICML 2024):** To keep skill libraries compact and avoid distraction, TroVE applies frequency-based eviction, dropping any induced function used fewer than
  $$\frac{1}{2}\log_{10}(n)$$
  times after $n$ examples seen so far [71:55](https://youtu.be/6zigF2a-2Pw?t=4315) [Slide 42]. This shrinks the function library by **74%** on MATH (Algebra), **83%** on HiTab, and **90%** on GQA [Slide 42].
* **Training the Skill Inducer via RL (SAGE & AgeMem; ACL 2026):** Prompting an LLM to guess reusable skills is ad hoc because Task 1's reward only reflects whether Task 1 succeeded—not whether saving a skill helps future tasks [72:41](https://youtu.be/6zigF2a-2Pw?t=4361) [Slide 43]. **SAGE** (two related tasks per rollout) and **AgeMem** (one long multi-task trajectory) place future tasks inside the RL training rollout, optimizing directly through the non-differentiable save/retrieve loop [73:57](https://youtu.be/6zigF2a-2Pw?t=4437). SAGE shapes Task 1's reward to explicitly incentivize reuse:
  $$R_1 = r_1 + \mathbf{1}[\text{both succeed}] \cdot \mathbf{1}[\text{task 2 reused its skill}]$$
  On AppWorld test-normal (Qwen2.5-32B), scenario completion rises from **55.4%** (outcome only) and **56.6%** (both tasks succeed) to **60.7%** (successful skill reuse) [74:36](https://youtu.be/6zigF2a-2Pw?t=4476) [Slide 43].

### 6. Ownership of Memory Decisions (Human vs. Agent)
Designing a production skill system requires balancing four tensions—*exact episode vs. general skill*, *flexible guidance vs. committed execution*, *reuse vs. explore/replace*, and *grow vs. update/merge/delete* [Slide 44]—and dividing ownership cleanly between humans and agents [Slide 45]:

| Decision | Human Effort Is Valuable When... | Agent Effort Is Valuable When... |
| :--- | :--- | :--- |
| **Author or Induce** | The skill or policy is already known | It must be discovered through interaction |
| **Verify and Admit** | Correctness is normative or high-stakes | Outcomes are executable and cheap to test |
| **Select and Use** | Rare exceptions need contextual judgment | Routing repeats and produces feedback |
| **Maintain** | Accountability requires an owner | Drift is visible in outcomes and repairable |

## Data Science & Engineering Takeaways
* **When to use authored skills vs. induced skills:** Author `SKILL.md` packages (or draft them right after a successful run and review them) when organizational policies, coding conventions, or compliance checklists are known upfront [12:54](https://youtu.be/6zigF2a-2Pw?t=774), [30:06](https://youtu.be/6zigF2a-2Pw?t=1806) [Slide 45]. Use online skill induction when recurring task structure must be discovered in an interactive environment with verifiable or judgeable outcomes [13:23](https://youtu.be/6zigF2a-2Pw?t=803), [48:28](https://youtu.be/6zigF2a-2Pw?t=2908).
* **When to choose code skills vs. text skills vs. strategies:**
  * Use **code skills** (ASI / SkillWeaver) for repeated, stable environments (same website/API) where execution-based verification, linting, hierarchical composition, and step/token compression yield large accuracy and latency wins [57:17](https://youtu.be/6zigF2a-2Pw?t=3437), [62:48](https://youtu.be/6zigF2a-2Pw?t=3768); wrap them in **abstract domain interfaces** (PolySkill) if transferring across multiple sites [64:20](https://youtu.be/6zigF2a-2Pw?t=3860).
  * Use **text skills / high-level strategies** (AWM / ReasoningBank / `SKILL.md` Markdown) when environments drift frequently or when distilling lessons from **failed** episodes [55:57](https://youtu.be/6zigF2a-2Pw?t=3357), [67:52](https://youtu.be/6zigF2a-2Pw?t=4072).
  * Combine both via the AgentSkills package structure: keep adaptive instructions in `SKILL.md` and deterministic heavy lifting in `scripts/` so script source code never consumes context tokens [23:10](https://youtu.be/6zigF2a-2Pw?t=1390), [26:00](https://youtu.be/6zigF2a-2Pw?t=1560) [Slide 11].
* **When NOT to use skills or memory:** Do not invest in skills for one-off, non-repeating tasks [11:35](https://youtu.be/6zigF2a-2Pw?t=695), [71:25](https://youtu.be/6zigF2a-2Pw?t=4285); do not ask models to invent skills *a priori* without grounding in prior trajectories [30:18](https://youtu.be/6zigF2a-2Pw?t=1818); and do not dump large skill collections or many retrieved memories ($k \ge 4$) into the prompt [19:21](https://youtu.be/6zigF2a-2Pw?t=1161), [70:50](https://youtu.be/6zigF2a-2Pw?t=4250).
* **Critical Failure Modes & Gotchas:**
  * *Over-specification & literalism:* Agent-written skills often over-infer extra steps that downstream models follow too literally [08:05](https://youtu.be/6zigF2a-2Pw?t=485); conversely, a skill can displace a stronger default strategy (hurting 13/87 tasks on SkillsBench) [29:12](https://youtu.be/6zigF2a-2Pw?t=1752).
  * *Over-retrieval distraction:* Injecting too many skills or memories drops accuracy (ReasoningBank peaks at $k=1$ and drops steadily through $k=4$) [70:54](https://youtu.be/6zigF2a-2Pw?t=4254) [Slide 41]; mitigate with progressive disclosure, domain-conditional filtering, and frequency-based forgetting (e.g., TroVE's $\frac{1}{2}\log_{10}(n)$ threshold) [24:17](https://youtu.be/6zigF2a-2Pw?t=1457), [72:15](https://youtu.be/6zigF2a-2Pw?t=4335).
  * *Memory poisoning & staleness:* Admitting failed traces into workflow memory (AWM) degrades performance [68:22](https://youtu.be/6zigF2a-2Pw?t=4102); append-only factual stores accumulate contradictions without `UPDATE`/`DELETE` conflict resolution (Mem0) [35:06](https://youtu.be/6zigF2a-2Pw?t=2106).
  * *UI / DOM brittleness:* Hardcoded element IDs or widget assumptions (dropdown vs. sidebar) break induced code skills when pages change [46:00](https://youtu.be/6zigF2a-2Pw?t=2760), [63:48](https://youtu.be/6zigF2a-2Pw?t=3828).
* **Evaluation Criteria:** Measure **paired lift** (with skills vs. no skills) rather than assuming skills always help [27:30](https://youtu.be/6zigF2a-2Pw?t=1650), [29:27](https://youtu.be/6zigF2a-2Pw?t=1767); track **cumulative online success rate** and **steps/tokens per task** over sequential task streams [49:46](https://youtu.be/6zigF2a-2Pw?t=2986), [63:05](https://youtu.be/6zigF2a-2Pw?t=3785); monitor **trigger precision/recall** and **human acceptance rates** (e.g., PR suggestions kept) for iterative patching [20:51](https://youtu.be/6zigF2a-2Pw?t=1251), [31:18](https://youtu.be/6zigF2a-2Pw?t=1878); and audit **judge calibration** and **skill reuse rate** when automating admission [69:20](https://youtu.be/6zigF2a-2Pw?t=4160), [74:12](https://youtu.be/6zigF2a-2Pw?t=4452).

## Key Readings & References
* [OpenHands: How to Create Effective Agent Skills](https://www.openhands.dev/blog/20260227-creating-effective-agent-skills) — Practical guide to authoring AgentSkills packages (`SKILL.md`, scripts, references, assets) from completed workflows and maintaining them via judge-scored PR feedback loops [14:15](https://youtu.be/6zigF2a-2Pw?t=855), [30:47](https://youtu.be/6zigF2a-2Pw?t=1847) [Slides 8–9, 14–15].
* [SkillsBench](https://arxiv.org/abs/2602.12670) — Benchmark of 87 curated real-work tasks across 8 domains and 18 model–harness configurations showing +16.6 pp average lift from focused human-authored skills, regressions on 13/87 tasks, and poor *a priori* model skill generation [26:37](https://youtu.be/6zigF2a-2Pw?t=1597), [30:18](https://youtu.be/6zigF2a-2Pw?t=1818) [Slides 12–13].
* [MemGPT](https://arxiv.org/abs/2310.08560) — Introduces an OS-inspired memory hierarchy separating working context from external archival and recall storage managed through agent-issued function calls [32:51](https://youtu.be/6zigF2a-2Pw?t=1971) [Slide 17].
* [Agent Workflow Memory (AWM)](https://arxiv.org/abs/2409.07429) — Online induction of reusable, parameterized textual action workflows gated by an LLM judge, achieving compounding cross-task gains (+22.5 pp gap after 40 map tasks) [51:32](https://youtu.be/6zigF2a-2Pw?t=3092), [54:23](https://youtu.be/6zigF2a-2Pw?t=3263) [Slides 26–28].
* [Agent Skill Induction (ASI)](https://arxiv.org/abs/2504.06821) — Induces executable Python tool functions validated by re-running rewritten trajectories, raising WebArena checkpoint success to 80.2% while cutting steps per task from 24.5 to 15.0 [57:36](https://youtu.be/6zigF2a-2Pw?t=3456), [62:48](https://youtu.be/6zigF2a-2Pw?t=3768) [Slides 29–30, 32–34].
* [ReasoningBank](https://arxiv.org/abs/2509.25140) — Distills high-level textual strategies from both successes and failures (49.7% vs. 46.5% success-only on WebArena shopping) and analyzes judge calibration sensitivity and over-retrieval degradation [66:47](https://youtu.be/6zigF2a-2Pw?t=4007), [68:50](https://youtu.be/6zigF2a-2Pw?t=4130), [70:46](https://youtu.be/6zigF2a-2Pw?t=4246) [Slides 38–41].

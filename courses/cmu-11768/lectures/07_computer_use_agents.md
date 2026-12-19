---
course_id: "cmu-11768"
item_id: "L07"
title: "Computer Use Agents"
date: "Tue, Sep 15"
video_url: "https://www.youtube.com/watch?v=jwGluLrrqjQ&list=PLSN0qpDfUvTM&index=7"
slides_url: "https://www.cmu-agents.com/slides/lecture-07-computer-use-agents.pdf"
tags: [computer-use-agents, gui-agents, vision-language-models, agent-evaluation, simulated-environments, reinforcement-learning]
---

# L07: Computer Use Agents

## Executive Summary
**Computer Use Agents (CUAs)** interact directly with rendered graphical user interfaces (browser, desktop, and mobile) through the exact same observation and action space as humans—screenshots in, clicks/scrolls/keystrokes out—enabling automation across arbitrary software without custom APIs. Over nine years, CUAs have progressed from failing on toy web grids (*MiniWoB*) to matching or exceeding median human performance on hours-long CAD and enterprise workflows (*OSWorld 2.0*, *CUA-World-Long*). Building strong CUAs requires a three-stage VLM training pipeline—large-scale GUI grounding pre-training, supervised fine-tuning on human and privileged-teacher synthetic trajectories, and reinforcement learning inside resettable simulated environments (*CUA-Gym*, *Gym-Anything*)—paired with trajectory- and rubric-aware evaluation; with raw capability largely established, the open bottlenecks are speed/cost, personalization, non-blocking UX, and multi-agent coordination.

## Core Concepts, Diagrams & Architecture

### 1. What Are Computer Use Agents & the Observe–Reason–Act Loop
CUAs observe rendered GUIs across **browsers**, **desktops**, and **mobile devices**, execute human-like low-level actions (`left_click`, `scroll`, `type_text`, `swipe`, `wait`), and inspect the resulting screen state [02:19](https://youtu.be/jwGluLrrqjQ?t=139)–[03:07](https://youtu.be/jwGluLrrqjQ?t=187) [Slide 2]. They operate in a closed **Observe–Reason–Act** loop until completion or budget exhaustion [03:12](https://youtu.be/jwGluLrrqjQ?t=192)–[06:06](https://youtu.be/jwGluLrrqjQ?t=366) [Slides 3–8]:

```
                        [USER TASK: "Buy a blue mug"]
                                      |
                                      v
+-------------------------+     +----------------------------+     +--------------------------+
| ENVIRONMENT OBSERVATION | --> |         CUA MODEL          | --> |      INFRASTRUCTURE      |
| Observe State ->        |     | Reasoning + Action JSON    |     | Validate Action ->       |
| Screenshot              |     | e.g. {"mouse": {"left_click|     | Execute on OS / Browser  |
+-------------------------+     |       ": [33, 201]}}       |     +--------------------------+
            ^                   +----------------------------+                   |
            |                                                                    |
            +-------- Action changes state -> sleep / capture new screenshot ----+
```

* **Handling UI Latency & Loading Screens:** Unlike pure code/math environments, GUIs have asynchronous UI lag. Most production harnesses pause/sleep (e.g., ~3 seconds) after executing an action before capturing the next screenshot, and train models to emit explicit `wait` actions whenever a loading state is still visible [55:46](https://youtu.be/jwGluLrrqjQ?t=3346)–[56:40](https://youtu.be/jwGluLrrqjQ?t=3400).
* **Reward Signal:** Upon termination, an environment verifier, LLM/VLM judge, or human assigns a binary (`0`/`1`) or partial rubric score [05:37](https://youtu.be/jwGluLrrqjQ?t=337)–[05:53](https://youtu.be/jwGluLrrqjQ?t=353) [Slide 8].

---

### 2. A Brief History of CUAs (2017–2026)
CUA progress closely tracks the realism of available environments [06:40](https://youtu.be/jwGluLrrqjQ?t=400)–[12:08](https://youtu.be/jwGluLrrqjQ?t=728) [Slides 9–15]:

| Era | Milestone Environments / Models | Core Paradigm Shift |
| :--- | :--- | :--- |
| **2017–2022** | *MiniWoB* (Shi et al., ICML 2017), *MiniWoB++* (2018), *WebShop* (Yao et al., NeurIPS 2022) | Simplified synthetic toy grids and simulated Amazon shopping; early game-style RL struggled severely [06:42](https://youtu.be/jwGluLrrqjQ?t=402)–[08:13](https://youtu.be/jwGluLrrqjQ?t=493) [Slides 9–10] |
| **2022–2024** | *WebArena* (ICLR 2024), *VisualWebArena* (ACL 2024), *OSWorld* (NeurIPS 2024) | Self-hosted real open-source web apps seeded with scraped data and full Linux desktop VMs [08:16](https://youtu.be/jwGluLrrqjQ?t=496)–[09:26](https://youtu.be/jwGluLrrqjQ?t=566) [Slides 11–12] |
| **2025–2026** | *MyPCBench* (Jang et al., 2026), *CUA-World / Gym-Anything* (Aggarwal et al., 2026) | Coding agents synthesize complete realistic mock apps + personal histories end-to-end; real specialized desktop software (e.g., 3D Slicer, astronomy, biology) with loaded domain files [09:29](https://youtu.be/jwGluLrrqjQ?t=569)–[11:06](https://youtu.be/jwGluLrrqjQ?t=666) [Slides 13–14] |
| **Sep 2026** | *GPT-6 Astra* (e.g., SolveSpace 3D CAD demo at 30× speed) | Matches or beats median human baselines on most benchmarks, but remains slow and very expensive [11:10](https://youtu.be/jwGluLrrqjQ?t=670)–[12:06](https://youtu.be/jwGluLrrqjQ?t=726) [Slide 15] |

---

### 3. Benchmarks & Evaluation Taxonomy
Unlike math or software engineering where unit tests cleanly decide correctness, CUA tasks are often less strictly verifiable and can be graded along three axes [12:41](https://youtu.be/jwGluLrrqjQ?t=761)–[14:08](https://youtu.be/jwGluLrrqjQ?t=848) [Slide 17]:
1. **Action:** Did it click the target? (fast grounding / imitation checks).
2. **Outcome:** Is the right item in the cart? (programmatic end-state checks or evidence judging).
3. **Process:** Did it respect constraints? (e.g., did not click checkout or make unwanted modifications).

Benchmarks span four escalating levels [14:13](https://youtu.be/jwGluLrrqjQ?t=853) [Slide 18]:

#### A. Static Evaluations (02A)
Given a single fixed screenshot and instruction (no environment rollout), evaluate whether `(x, y) ∈ target box` or whether target element, operation, and value match a recorded demonstration [14:23](https://youtu.be/jwGluLrrqjQ?t=863)–[17:16](https://youtu.be/jwGluLrrqjQ?t=1036) [Slide 19].
* **Strength & Failure Mode:** Extremely fast and cheap, but suffers high **false negatives** because many distinct valid actions exist from any screen (e.g., adjusting dates before clicking the `CAR` tab) and *"a correct step is not a completed task"* [17:20](https://youtu.be/jwGluLrrqjQ?t=1040)–[18:02](https://youtu.be/jwGluLrrqjQ?t=1082).
* **Key Benchmarks:**
  * **ScreenSpot-Pro** (*Li et al., 2025*): `1,581` high-res screenshots (e.g., `2560 × 1440` Blender UIs), `23` professional apps, `3` OSes; point-in-box grounding [15:21](https://youtu.be/jwGluLrrqjQ?t=921) [Slides 20–21].
  * **Mind2Web** (*Deng et al., NeurIPS 2023*): `2,350` tasks across `137` sites and `31` domains; offline next-action matching [16:19](https://youtu.be/jwGluLrrqjQ?t=979) [Slides 22–23].
  * **AITW** (`715K` episodes, `5.69M` examples), **AndroidControl** (`15,283` demos, `833` apps, paired high/low-level instructions), and **AgentNetBench** (`100` desktop tasks, `17.63` avg steps, `2,143` actions) [Slides 86–88].

#### B. End-to-End Web Evaluations (02B)
* **Programmatic State Verifiers (Simulated Sandboxes):** Query backend databases/HTML after rollout (e.g., `cart.item == blue_mug`, `cart.price < 20`, `orders.count == 0`) [18:17](https://youtu.be/jwGluLrrqjQ?t=1097)–[19:32](https://youtu.be/jwGluLrrqjQ?t=1172) [Slide 25].
  * **WebArena** (*Zhou et al., ICLR 2024*): `812` long-horizon tasks across `4` self-hosted domains with handwritten functional checks; verifier omissions (e.g., Task 476 checks repo name at URL without checking emptiness) still allow **reward hacking** (such as adding every item on the site to the cart) [19:34](https://youtu.be/jwGluLrrqjQ?t=1174)–[21:40](https://youtu.be/jwGluLrrqjQ?t=1300), [43:06](https://youtu.be/jwGluLrrqjQ?t=2586) [Slides 26–27].
  * **VisualWebArena** (*Koh et al., ACL 2024*): `910` tasks across `3` self-hosted sites (`25.2%` image-input tasks) requiring multimodal perception that raw HTML cannot solve [21:55](https://youtu.be/jwGluLrrqjQ?t=1315)–[22:40](https://youtu.be/jwGluLrrqjQ?t=1360) [Slide 28].
* **LLM / VLM-as-Judge (Live Web):** When running on the real web without backend state access, a VLM judge evaluates `task + final answer + screenshots + action history` against rubrics [22:45](https://youtu.be/jwGluLrrqjQ?t=1365)–[24:12](https://youtu.be/jwGluLrrqjQ?t=1452) [Slide 29].
  * **WebVoyager** (*He et al., ACL 2024*): `643` tasks on `15` live websites, `85.3%` judge–human agreement—high realism, low reproducibility (and leaves visible agent artifacts on live sites like AllRecipes) [24:15](https://youtu.be/jwGluLrrqjQ?t=1455)–[26:18](https://youtu.be/jwGluLrrqjQ?t=1578) [Slides 30–31].
  * **Online-Mind2Web / WebJudge** (*Xue et al., COLM 2025*): `300` tasks across `136` live websites, `85.7%` WebJudge–human agreement [26:22](https://youtu.be/jwGluLrrqjQ?t=1582)–[28:17](https://youtu.be/jwGluLrrqjQ?t=1697) [Slide 32]. Manual evaluation exposed severe **benchmark drift** and judge inflation compared to self-reported WebVoyager numbers:
    * `Browser Use`: `89% -> 30%` (`-59%`) | `Agent-E`: `61% -> 28%` (`-33%`) | `OpenAI Operator`: `87% -> 61%` (`-26%`) | `Claude Computer Use 3.5`: `52% -> 29%` (`-23%`).
* **Human Review & Adjudication:** Remains the gold standard for calibrating judges and resolving subtle constraint violations (e.g., Reviewer A `PASS` vs. Reviewer B `FAIL` $\rightarrow$ adjudicated `FAIL` because an order confirmation proves a forbidden purchase occurred) [28:20](https://youtu.be/jwGluLrrqjQ?t=1700)–[29:36](https://youtu.be/jwGluLrrqjQ?t=1776) [Slide 33].

#### C. End-to-End Desktop & Mobile Evaluations (02C)
* **OSWorld** (*Xie et al., NeurIPS 2024*): `369` tasks across `9` real Linux desktop apps (LibreOffice, Chrome, VS Code, etc.) with custom end-state evaluators (e.g., `compare_table(saved_workbook, gold_workbook, rules)` checking untouched cells, labels, and running balances) [30:13](https://youtu.be/jwGluLrrqjQ?t=1813)–[32:08](https://youtu.be/jwGluLrrqjQ?t=1928) [Slides 35–36].
* **WindowsAgentArena** (*Bonatti et al., 2024*): `154` tasks across `11` Windows programs; parallel Azure VMs compress multi-day evaluations into a `20 min` sweep [32:11](https://youtu.be/jwGluLrrqjQ?t=1931)–[32:48](https://youtu.be/jwGluLrrqjQ?t=1968) [Slide 37].
* **Additional Enterprise & Mobile Suites:** **WorkArena** (`33` ServiceNow templates / `19,912` instances), **WorkArena++** (`682` composite enterprise workflows), **AndroidWorld** (`116` task families, `20` apps, $\infty$ parameterized instances), and **MobileWorld** (`201` tasks, `62.2%` cross-app, mixing GUI actions, user clarification, and MCP tool calls) [Slides 89–92].

#### D. Long-Horizon Computer Use (02D)
Because frontier models have largely saturated 10–20 minute benchmarks, evaluation has shifted to hours-long workflows requiring **hybrid outcome + process checks** (catching invalid shortcuts or forbidden clicks even when final state looks plausible) and **partial rubric credit** to avoid overly sparse 0/1 rewards [33:14](https://youtu.be/jwGluLrrqjQ?t=1994)–[36:14](https://youtu.be/jwGluLrrqjQ?t=2174) [Slide 39]:

| Benchmark | Scale & Horizon | Verifier & Key Design Property |
| :--- | :--- | :--- |
| **Odysseys** *(Jang*, Koh*, Fried, Salakhutdinov, 2026)* | `200` live-web tasks, `6.1` rubrics avg, `100`-step cap | Rubric-based LLM judge (LLM-generated with privileged info, human-verified); grades partial workflow progress (e.g., `7/8 = 0.875` vs. `0.0` perfect) [36:18](https://youtu.be/jwGluLrrqjQ?t=2178)–[37:36](https://youtu.be/jwGluLrrqjQ?t=2256), [45:48](https://youtu.be/jwGluLrrqjQ?t=2748) [Slides 40–41] |
| **OSWorld 2.0** *(Yuan, Zhou, Xiong et al., 2026)* | `108` workflows, `1.6 h` median human time, `318` avg agent calls | Partial + binary checks + separate safety audit; exposes deep verification failures (e.g., FreeCAD STEP file exists at Step 251 yet mismatches blueprint geometry) [37:39](https://youtu.be/jwGluLrrqjQ?t=2259)–[40:14](https://youtu.be/jwGluLrrqjQ?t=2414) [Slides 42–44] |
| **CUA-World-Long** *(Aggarwal et al., 2026)* | `200` tasks (1 hard task/app across 8 domains), `>500` steps | Checklist VLM verifier (`8` quality criteria); GPT-6 nearing ~`90%` [40:20](https://youtu.be/jwGluLrrqjQ?t=2420)–[41:13](https://youtu.be/jwGluLrrqjQ?t=2473) [Slide 45] |
| **MyPCBench** *(Jang et al., 2026)* & **WeaveBench** *(Li et al., 2026)* | MyPCBench: `184` tasks, `17` apps (`68%` multi-app); WeaveBench: `114` hybrid GUI+CLI tasks (`16` median switches) | Seeded single-persona personal digital life (per-rubric judge) and trajectory-aware judging of interleaved GUI + CLI workflows [Slides 93–94] |

---

### 4. Modeling CUAs: Interleaved Visual-Action VLMs & Action Spaces
Modern CUAs are general-purpose Vision-Language Models (VLMs) trained as autoregressive policies over interleaved screenshots and past actions [49:07](https://youtu.be/jwGluLrrqjQ?t=2947)–[52:44](https://youtu.be/jwGluLrrqjQ?t=3164) [Slides 47–56]:

$$\pi_\theta(a_t \mid \text{goal},\; o_{\le t},\; a_{\lt t})$$

```
Tokenized Context at Step t (Causal Transformer):
[Goal Tokens] [v_{0,1}...v_{0,N}] [Action 0 Tokens] [v_{1,1}...v_{1,N}] [Action 1 Tokens] ... [v_{t,1}...v_{t,N}]
                                                                                                      |
                                                                                                      v
                                                                                     Predict Action t: click(x_t, y_t)
```

* **Multimodal Representation:** Text goals and actions pass through the text tokenizer/embedding layer, while screenshots pass through a vision encoder + projector into continuous visual tokens concatenated directly into the sequence [51:32](https://youtu.be/jwGluLrrqjQ?t=3092)–[52:44](https://youtu.be/jwGluLrrqjQ?t=3164) [Slide 56].
* **Screenshots vs. Accessibility Trees / Code Tools:** Pure screenshot inputs are simple, OS-agnostic, and surprisingly effective across Windows/Linux/macOS [44:45](https://youtu.be/jwGluLrrqjQ?t=2685), [53:48](https://youtu.be/jwGluLrrqjQ?t=3228)–[55:00](https://youtu.be/jwGluLrrqjQ?t=3300). Frontier systems (e.g., GPT-6 Astra) optionally augment screenshots with OS accessibility trees when available and interleave **bash/code calls** whenever programmatic execution is faster than clicking [44:06](https://youtu.be/jwGluLrrqjQ?t=2646), [69:28](https://youtu.be/jwGluLrrqjQ?t=4168)–[69:47](https://youtu.be/jwGluLrrqjQ?t=4187).
* **Normalized Coordinates:** To transfer across resolutions and screen sizes (laptop $\leftrightarrow$ tablet), coordinates are typically normalized (e.g., `0–1000` or `0–999`, where `(0, 0)` is top-left and `(1000, 1000)` is bottom-right) [68:15](https://youtu.be/jwGluLrrqjQ?t=4095)–[68:40](https://youtu.be/jwGluLrrqjQ?t=4120).
* **Action Schema Fragmentation Across Frontier Models** [52:48](https://youtu.be/jwGluLrrqjQ?t=3168)–[53:20](https://youtu.be/jwGluLrrqjQ?t=3200) [Slide 57]:

| Frontier Model | Action Interface | Output Schema Example |
| :--- | :--- | :--- |
| **GPT-6 Astra** | Python / PyAutoGUI or native computer tool | `pyautogui.click(x, y)` / `computer_call: actions=[...]` |
| **Fable / Opus 5** | Native computer tool calls (1+ per response) | `tool_use: left_click`, `input: {coordinate: [x, y]}` |
| **Gemini 3.8 Flash** | Computer-use function calls (normalized) | `functionCall: click`, `args: {x, y} ∈ 0–999` |
| **Qwen 3.8** | Function calls (app-defined GUI schema) | XML-style `<tool_call><function=...>...</tool_call>` |
| **Muse Spark** | Scripts + direct GUI actions (action batches) | App-specific tool / script output |
| **Kimi K3** | Function calls (app-defined GUI schema) | `tool_calls[].function` name + JSON arguments |

*(Every provider uses a different schema, making cross-model evaluation and reproducibility notoriously painful [Slide 57].)*

---

### 5. Training Pipeline: Pre-Training $\rightarrow$ SFT $\rightarrow$ Simulated RL
Computer use is typically trained as one capability inside a general frontier VLM across three stages [57:11](https://youtu.be/jwGluLrrqjQ?t=3431)–[72:52](https://youtu.be/jwGluLrrqjQ?t=4372) [Slides 59–74]:

1. **Stage 1 — Pre-Training (UI Grounding & Single-Step Actions):** Inject large volumes of noisy, cheaply scraped grounding data (e.g., JavaScript-extracted bounding boxes, labels, OCR, relative spatial layouts, and single-step click/type/swipe mappings as in *OS-Atlas* and *Mind2Web*) so the VLM learns what is on screen and how to localize coordinates [57:45](https://youtu.be/jwGluLrrqjQ?t=3465)–[59:03](https://youtu.be/jwGluLrrqjQ?t=3543), [61:56](https://youtu.be/jwGluLrrqjQ?t=3716)–[64:13](https://youtu.be/jwGluLrrqjQ?t=3853) [Slides 59–60].
2. **Stage 2 — Post-Training SFT (Behavior Cloning on Human + Synthetic Traces):**
   * **Human Demonstrations:** Recorded multi-turn screenshot–action trajectories—e.g., **AgentNet** (*OpenCUA*, `22,625` desktop tasks across 3 OSes, `18.6` steps/traj) and **MolmoWebMix** (`36K` human trajectories) [59:23](https://youtu.be/jwGluLrrqjQ?t=3563)–[59:56](https://youtu.be/jwGluLrrqjQ?t=3596), [64:28](https://youtu.be/jwGluLrrqjQ?t=3868)–[65:34](https://youtu.be/jwGluLrrqjQ?t=3934) [Slides 61–62].
   * **Privileged-Information Synthetic Rollouts:** Analogous to training self-driving cars with LiDAR and discarding LiDAR at deployment, **MolmoWeb** rolls out an **AxTree teacher** with privileged accessibility metadata, filters for quality, and distills `105K` synthetic traces into pure screenshot-based SFT [65:37](https://youtu.be/jwGluLrrqjQ?t=3937)–[67:36](https://youtu.be/jwGluLrrqjQ?t=4056) [Slide 61].
   * **Trajectory Scale Trend:** Shifted from small web/mobile sets (*Mind2Web* `2.35K`, *AndroidControl* `15.3K`, *GUI Odyssey* `7.7K`) toward longer, cross-app multi-turn corpora (*AgentNet* `22.6K`, *MolmoWebMix* `141K` total) [Slide 62].
3. **Stage 3 — Post-Training RL in Resettable Simulated Environments:**
   * **Why Live-Web RL Fails:** Repeatedly rolling out tasks like booking an Uber involves **real money** (duplicate paid bookings), **real people** (dispatching drivers), and **no clean reset** (cancellation fees, wasted time) [71:05](https://youtu.be/jwGluLrrqjQ?t=4265)–[71:23](https://youtu.be/jwGluLrrqjQ?t=4283) [Slide 65].
   * **CUA-Gym (*Wang et al., 2026*, [Slides 66–69]):**
     * Builds **94 reusable, resettable mock web apps** (`Plan Agent -> Dev Agent -> Web Agent comparing Playwright UI against oracle Web-Tree -> Engineering State API: /state, /reset, /inject, /diff + SKILL.md`) plus **16 desktop apps** = **110 environments** (`38%` cross-app tasks).
     * Uses **information-isolated co-generation**: an Orchestrator runs an independent **Generator** (`initial_setup.py` + `golden_patch.py`) and **Discriminator** (`reward.py`) so world setup and reward agree, filtered via LLM majority voting and teacher rollouts $\rightarrow$ **`32,112` verified RLVR tuples**.
     * **Impact:** Starting from `3,578` SFT demos (~`0.53` on OSWorld-Verified), running **GSPO** RL on `10,858` verified tuples scales cleanly with tuple count (`1.4K` / `3K` / `12K` tuples) and lifts main **OSWorld** performance from **`62.2%` to `72.6%`** [71:39](https://youtu.be/jwGluLrrqjQ?t=4299)–[72:18](https://youtu.be/jwGluLrrqjQ?t=4338) [Slide 69]. RL also elicits long-horizon recovery that is prohibitively expensive to collect via human demos.
   * **Gym-Anything / CUA-World (*Aggarwal et al., 2026*, [Slides 70–73]):**
     * Selects **200 real installed software applications** across Linux, Windows, and Android grounded in GDP data across all `22/22` SOC occupation groups (`894` occupations).
     * Pairs a **Creation Agent** with an independent **Audit Agent** and shared memory (`M_general`, `M_software`), proposes 5 seed tasks per app, amplifies 75× with LLM + execution filtering $\rightarrow$ **`12,103` tasks** verified via privileged-evidence checklists.
     * Distilling ~`2,000` successful trajectories (`Kimi-K2.5` teacher $\rightarrow$ `Qwen3-VL-2B-Thinking` student) lifts CUA-World-Test checklist score from **`12.7` $\rightarrow$ `22.5` / 100** (perfect pass rate `1.6% -> 4.4%`), with both `# Software` diversity and `# Tasks` scaling smoothly [Slide 73].

---

### 6. What's Remaining? Four Open Frontiers
Even as raw CUA capability reaches human parity, four major engineering and research gaps remain [73:56](https://youtu.be/jwGluLrrqjQ?t=4436)–[74:15](https://youtu.be/jwGluLrrqjQ?t=4455) [Slides 77–80]:
1. **Speed & Cost (`Task time ≈ turns × time / turn`):** Multi-turn screenshots and per-step CoT inflate prefill and generation latency. Emerging remedies include **Sparse Thinking** (*Game-TARS*: `Think -> Act -> Act -> Act -> Think -> Act`, reasoning only at key decision points), action batching, and **Direct Action Prediction** (*FDM-1*: `Act -> Act -> Act` directly) [Slide 77].
2. **Personalization:** Generic defaults fail on real digital lives. Systems need revisable, confidence-weighted user models inferred from personal history (**GUM**, Shaikh et al. 2025) evaluated on rich persona worlds (**MyPCBench**: `17` apps, `184` tasks, `42K` records), paired with explicit user consent and forgetting controls [Slide 78].
3. **Infrastructure & UX:** CUAs must not hijack the user's live desktop; they need isolated background sessions (*Codex Background Computer Use*), real-time visibility, interactive mid-run correction/approval, and an easy off switch [Slide 79].
4. **Multi-Agent Coordination (*MACU*):** A Manager decomposes tasks into a dependency DAG, dispatches ready subtasks to parallel CUA subagents across isolated VMs, verifies results in a follow-up replanning loop, and synthesizes deliverables—with the next frontier combining heterogeneous CUA, coding, and tool agents without coordination conflicts (*"Parallelism helps only when coordination preserves correctness"*) [Slide 80].

## Data Science & Engineering Takeaways
* **Match the Evaluator to the Risk & Horizon:** Use static grounding benchmarks (*ScreenSpot-Pro*) only to diagnose pixel localization; use programmatic end-state sandboxes (*WebArena*, *OSWorld*) for reproducible regression testing; and add **process + rubric checks** (*Odysseys*, *OSWorld 2.0*, *WeaveBench*) for long-horizon tasks so agents cannot reward-hack outcome checks or violate irreversible constraints (e.g., unauthorized checkout) [17:50](https://youtu.be/jwGluLrrqjQ?t=1070), [34:46](https://youtu.be/jwGluLrrqjQ?t=2086), [47:04](https://youtu.be/jwGluLrrqjQ?t=2824).
* **Never Rely Uncritically on Live-Web Benchmarks or Unaudited LLM Judges:** Live sites drift, block automated traffic, and get polluted by prior runs; calibrate any LLM/VLM judge against human adjudication (noting `23–59%` drops observed in *Online-Mind2Web*) [24:39](https://youtu.be/jwGluLrrqjQ?t=1479), [28:20](https://youtu.be/jwGluLrrqjQ?t=1700) [Slide 32].
* **Prefer Hybrid GUI + Code/CLI Execution Over Pure Clicking:** When operating on a desktop/VM, allow the CUA to interleave shell/code/MCP tools with GUI actions whenever programmatic access is faster and less error-prone, while keeping normalized screenshot coordinates (`0–1000`) for cross-OS generality [44:45](https://youtu.be/jwGluLrrqjQ?t=2685), [68:19](https://youtu.be/jwGluLrrqjQ?t=4099), [69:33](https://youtu.be/jwGluLrrqjQ?t=4173).
* **Use Privileged Teachers for SFT and Resettable Sandboxes for RL:** Distill trajectories from stronger or accessibility-tree-equipped teachers (*MolmoWeb*) into screenshot-only students, then run RL (*GSPO*) inside independently audited, resettable mock/installed environments (*CUA-Gym*, *Gym-Anything*)—never run exploratory RL on live production accounts with real money or real users [65:47](https://youtu.be/jwGluLrrqjQ?t=3947), [71:05](https://youtu.be/jwGluLrrqjQ?t=4265) [Slides 65–69].
* **Optimize Latency via Sparse Thinking & Action Batching:** On routine multi-step GUI sequences, skip redundant per-step CoT (*Game-TARS* / *FDM-1*) and execute isolated background sessions so the agent neither burns excessive prefill cost nor blocks the user's cursor [Slides 77, 79].

## Key Readings & References
* [JY Koh](https://jykoh.com/) — Guest lecturer (CMU LTI / Meta TBD Lab) and co-author of VisualWebArena, Odysseys, and MACU.
* [WebArena](https://arxiv.org/abs/2307.13854) — Reproducible self-hosted web benchmark (812 tasks, 4 domains) introducing programmatic end-state functional verification.
* [VisualWebArena](https://arxiv.org/abs/2401.13649) — Multimodal extension of WebArena (910 visually grounded tasks, 25.2% image inputs) demonstrating tasks unsolvable from HTML alone.
* [OSWorld](https://arxiv.org/abs/2404.07972) — Real Linux desktop VM benchmark (369 tasks across 9 apps) with custom application-specific end-state evaluators.
* [OpenCUA](https://arxiv.org/abs/2508.09123) — Introduces the AgentNet human desktop trajectory dataset (22,625 tasks across 3 OSes) and the AgentNetBench offline desktop proxy.
* [CUA-Gym](https://arxiv.org/abs/2605.25624) — Synthesizes 94 resettable mock web apps (+ 16 desktop apps) and 32,112 independently verified RLVR tuples, boosting OSWorld performance from 62.2% to 72.6% via GSPO.
* [Multi-Agent Computer Use (MACU)](https://arxiv.org/abs/2606.01533) — Dependency-DAG manager orchestrating parallel VM-backed CUA subagents with iterative evidence verification and replanning.

---
course_id: "cmu-11768"
item_id: "L19"
title: "Search 1: Reranking and Critic Models"
date: "Thu, Nov 12"
slides_url: "https://www.cmu-agents.com/slides/lecture-20-search-basics.pdf"
tags: [test-time-compute, repeated-sampling, best-of-n, self-consistency, iterative-refinement, harness-optimization]
---

# L19: Search 1: Reranking and Critic Models

> **Source Note:** Synthesized strictly from `slides.pdf` (31 slides, Daniel Fried, CMU LTI, Thu, Nov 12, 2026; deck titled *"Search over Trajectories"* and numbered Lecture 20 on Slide 1, mapped to schedule slot `L19`) and item metadata. No lecture video or transcript was available at synthesis time; all citations reference `[Slide N]` and can be refreshed with video timestamps once a recording is ingested.

## Executive Summary
Single-pass agent rollouts frequently fail even when the underlying model already possesses the latent capability to solve the task. This lecture formalizes test-time search over agent trajectories as a modular trade-off between **exploration** (generating diverse candidate rollouts to maximize oracle coverage $\text{pass@}k$), **selection** (reranking or aggregating candidates via ground-truth checks, learned outcome reward models, execution consensus, or recursive tournament voting), and **refinement** (iteratively revising trajectories with feedback and cross-attempt summary sharing) [Slides 2–25, 30]. Because imperfect verifiers impose hard asymptotic accuracy ceilings and ungrounded self-critique can degrade accuracy, effective test-time scaling requires diagnosing whether a system is bottlenecked by coverage or by verification—and extending search up to the surrounding agent harness (`Meta-Harness`) or jointly across harness code and model weights (`WHALE`) [Slides 8, 15, 20, 27–30].

## Core Concepts, Diagrams & Architecture

### 1. Repeated Sampling, Parallel Attempts & Coverage ($\text{pass@}k$)

#### Independent Parallel Rollouts & Temperature Sampling
Rather than relying on a single deterministic rollout, **repeated sampling** launches multiple independent agent trajectories in parallel from the same initial task state and fresh environment (illustrated with parallel web-agent runs where Run 1 fails, Run 2 passes, and Run 3 fails) [Slides 2, 4]:
* **Token-level stochasticity:** Sampling the next token from the model's temperature-scaled softmax distribution injects randomness into both internal reasoning and tool actions [Slide 3]:

$$
P_T(x_t \mid x_{\lt t}) = \mathrm{softmax}(z_t / T)
$$

* **Reasoning-model constraint:** Certain reasoning models restrict or fix temperature at $T = 1.0$ (referencing Claude extended thinking docs and DeepSeek-R1 usage recommendations), limiting temperature tuning as a diversity knob [Slides 3, 7].
* **Batch parallelism (`Breadth Round 0`):** Because independent attempts (`A0`, `B0`, ...) start from the same task in fresh environments with no cross-attempt dependency, they can often be generated in a single parallel batch, with each trajectory producing a candidate output (e.g., a code patch) [Slide 4].

#### Coverage and $\text{pass@}k$
**Coverage ($\text{pass@}k$)** measures the probability that at least one of $k$ independent attempts succeeds. Assuming each attempt independently succeeds with fixed probability $p$ [Slide 5]:

$$
P(\text{all } k \text{ fail}) = (1 - p)^k
$$

$$
\text{pass@}k = P(\text{at least one succeeds}) = 1 - (1 - p)^k
$$

* **Oracle interpretation:** $\text{pass@}k$ represents the upper-bound success rate achievable with an **oracle** that can perfectly distinguish correct from incorrect candidates [Slide 6]. For a problem with $p = 25.0\%$, $\text{pass@}1 = 25.0\%$ rises rapidly to near $100\%$ by $k \approx 20\text{--}30$ [Slide 6].

#### Five Levers for Improving Coverage
To raise oracle coverage across diverse tasks, the lecture organizes five intervention points [Slide 7]:
1. **Sample more candidates** (scale breadth $k$).
2. **Increase sampling temperature** — effective for standard models (`Codex`, Chen et al. 2021), though *less applicable for reasoning models* with fixed temperature.
3. **Generate multiple responses in a single pass** (`Verbalized Sampling`, Zhang et al. 2025/2026) — *less applicable for multi-step agents*.
4. **Use a diverse set of prompts** (`Mode-conditioning`, Wu et al. 2025).
5. **Incentivize diversity / optimize for $\text{pass@}k$ during training** (`Rewarding the Unlikely`, He et al. 2025; `Differential Smoothing`, Gai et al. 2026; `MaxRL`, Tajwar et al. 2026).

#### The Coverage–Selection Gap
High coverage does not automatically yield high final accuracy because selecting the winning candidate is often the harder bottleneck [Slide 8]:
* **Codex · HumanEval (Chen et al., 2021, Figure 7):** As $k$ scales from $10^0$ to $10^2$, `Oracle` pass rate rises from ~0.18 to ~0.75, whereas heuristic rankers lag dramatically: `Mean logp` reaches only ~0.35, `Docstring backtranslation` plateaus around ~0.25, `Sum logp` stays near ~0.18, and `Random` fluctuates in ~0.18–0.27 [Slide 8].
* **Large Language Monkeys · MATH (Brown et al., 2024, Figure 7):** As $k$ scales from $10^0$ to $10^4$, `Coverage` approaches ~0.99 for both `Llama-3-8B-Instruct` (starting near ~0.26) and `Llama-3-70B-Instruct` (starting near ~0.48). In contrast, `Output vote` and `Score + vote` plateau around ~0.41 (8B) and ~0.58–0.59 (70B), while `Best-of-N` peaks early (~0.35 on 8B; ~0.53 on 70B) and **degrades** at larger $k$ (~0.31 on 8B; ~0.50 on 70B at $k = 10^4$) due to reward-model over-optimization/false positives [Slide 8].

---

### 2. Candidate Selection, Verification Signals & Imperfect Verifiers

#### Verification Signal Taxonomy
Selection methods rely on either exact **ground-truth checks** or **predicted correctness** signals (paralleling Madaan et al., *Self-Refine* §2) [Slide 10]:

| Signal Category | Mechanisms & Examples |
| :--- | :--- |
| **Ground-truth checks** | Math: formal proof checker. Code: passing reference unit/integration test cases [Slide 10]. |
| **Predicted correctness** | Code: passing model-predicted test cases. General: learned reward model / LLM-as-a-judge. Ensemble: similarity or consensus relative to other sampled outputs [Slide 10]. |

#### Outcome Reward Models & Best-of-$N$ Reranking
* **Best-of-$N$:** Score every candidate trajectory independently with a reward model and return the highest-scoring candidate (`Candidate A: 0.3`, `Candidate B: 0.8`, `Candidate C: 0.5` $\rightarrow$ `Return B`) [Slide 12].
* **Outcome Verifier Training (`SWE-Gym`, Pan et al., 2024/2025, §5.1.1 & Appendix B.6):** Trains an outcome verifier over complete OpenHands trajectories [Slide 11]:
  1. Label each training rollout using task test suites (`YES` / `NO`).
  2. Balance `YES` and `NO` examples and fine-tune the verifier on complete trajectories.
  3. At test time, score each new rollout by predicted `YES` probability and return the top-scoring run.
* **Empirical Inference-Time Scaling (`SWE-Gym`, Figure 1 bottom):** On SWE-Bench Verified, a single deterministic rollout ($N = 1, t = 0$) resolves ~20.6%. Sampling at $t = 0.5$ and selecting with the trained outcome verifier yields steady log-linear gains across $N \in \{2, 4, 8, 16\}$ rollouts: ~22.4% ($N = 2$), ~26.1% ($N = 4$), ~29.1% ($N = 8$), and ~32.0% ($N = 16$) [Slide 11].

#### Self-Consistency & Consensus over Execution Results
* **Self-Consistency as Minimum Bayes Risk (MBR) Decoding (Wang et al., 2022/2023; Welleck et al., 2024, §4.2.2):** Distinct reasoning chains $z$ can converge on the same final answer $a$ (e.g., `Reasoning A -> 42`, `Reasoning B -> 17`, `Reasoning C -> 42` $\rightarrow$ select `42`). Under 0–1 answer loss, the MBR estimator marginalizes over latent trajectories and approximates the marginal answer probability via empirical sample votes [Slide 13]:

$$
\hat{a}_{\text{MBR}} = \arg\max_{a} \underbrace{\sum_{z} p(z, a \mid x)}_{p(a \mid x)} \approx \arg\max_{a} \sum_{i=1}^{N} \mathbf{1}\{a^{(i)} = a\}
$$

* **Execution-Output Consensus (`MBR-Exec`, Shi et al., 2022; `AlphaCode`, Li et al., 2022):** When outputs are executable programs rather than scalar strings, syntactically different implementations can be functionally identical. Execute all candidate programs and group them by their runtime outputs [Slide 14]:

| Candidate | Code (Task: sum even numbers up to and including $n = 12$) | Execution Output | Cluster Size |
| :--- | :--- | :---: | :---: |
| **Candidate A** | `evens = range(2, n + 1, 2); return sum(evens)` | `42` | 2 (selected) |
| **Candidate B** | `evens = range(2, n, 2); return sum(evens)` | `30` | 1 |
| **Candidate C** | `m = n // 2; return m * (m + 1)` | `42` | 2 (selected) |

#### Imperfect Verification & Asymptotic Accuracy Ceilings
Verifier errors impose a strict upper bound on repeated sampling regardless of compute budget [Slide 15]. Consider a sequential accept/reject selection policy—*"Return the first accepted answer; otherwise return the last response"*—parameterized by base correctness $p$, true-positive acceptance rate $q$ (`Accept correct`), and false-positive acceptance rate $r$ (`Accept wrong`):
* **Slide 15 operating point ($p = 25.0\%$, $q = 95\%$, $r = 10\%$):** At $k = 1$, pass rate is $25.0\%$. While `Oracle coverage` reaches $100\%$, `Verifier-selected` saturates by $k \approx 20$ at an asymptotic ceiling of **$76.0\%$**, gaining nothing from scaling to $k = 1{,}000$ or $10{,}000$ [Slide 15].
* **Closed-form limit *(author verification of Slide 15's 76.0% asymptote)*:** Because an independent draw produces an accepted correct answer with probability $p q$ and an accepted wrong answer with probability $(1 - p) r$, as $k \to \infty$ the probability that the first accepted sample is correct converges to:

$$
\lim_{k \to \infty} P(\text{correct}) = \frac{p q}{p q + (1 - p) r} = \frac{0.25 \times 0.95}{0.25 \times 0.95 + 0.75 \times 0.10} = \frac{0.2375}{0.3125} = 0.76 = 76.0\%
$$

Thus, when base accuracy $p$ is low, even a modest false-positive rate $r$ drastically caps test-time scaling; reducing $r$ (improving verifier precision) raises the ceiling far more than increasing $k$.

---

### 3. Iterative Refinement & Combining Exploration with Refinement

#### Sequential Refinement Loops & Feedback Signals
**Iterative refinement** revises candidate solutions sequentially across rounds using prior attempts plus feedback (`A0 -> A1 -> A2`), while allowing multiple candidate chains (`A`, `B`, ...) to be refined in parallel (`Breadth`) [Slide 17]:

```
Refinement Topology [Slide 17]
  Breadth   Round 0        Round 1 (Prior work + feedback)    Round 2
     │       [ A0 ] ───────────────▶ [ A1 ] ───────────────▶ [ A2 ]
     │
     ▼       [ B0 ] ───────────────▶ [ B1 ] ───────────────▶ [ B2 ]
```

* **Verbal Reflection on Trajectories (`Reflexion`, Shinn et al., NeurIPS 2023):** Executes `attempt` $\rightarrow$ `evaluator: compute or predict reward` $\rightarrow$ `reflection: generate feedback` $\rightarrow$ `retry the same task` [Slide 18].
  * *Example:* Asked *"What was a series of battles ... fought on October 28, 1776 near White Plains, New York?"*, Attempt 1 outputs `Finish[Battle of White Plains]` (`incorrect`). Generated feedback notes that the question asked for a *series of battles* rather than one battle and resolves to provide the broader campaign name. Attempt 2 outputs `Finish[The New York and New Jersey campaign]` (`correct`) [Slide 18].
* **Feedback Taxonomy (paralleling verification signals) [Slide 19]:**
  * *Ground-truth checks:* proof-checker errors for math; reference test results for code (`Self-Debugging`, Chen et al. 2023 §3).
  * *Predicted correctness:* predicted test results for code (`Reflexion`, Shinn et al. 2023 §4.3); reward model / LLM-as-a-judge, including the agent critiquing itself (`Self-Refine`, Madaan et al. 2023 §2); comparison/similarity across other candidates (`PDR`).

#### Limits of Intrinsic Self-Refinement
Without oracle correctness labels, self-critique is unreliable: while some incorrect answers become correct, some correct answers flip to incorrect, and the model can preserve its original blind spot [Slide 20]. Empirical results from **Huang et al. (2023/2024, Figure 1)** using GPT-3.5 quantify this failure mode [Slide 20]:

| Benchmark (GPT-3.5) | No Change | Incorrect $\Rightarrow$ Incorrect | Correct $\Rightarrow$ Incorrect | Incorrect $\Rightarrow$ Correct | Net Accuracy Delta |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **GSM8K** | 74.7% | 8.9% | **8.8%** | 7.6% | **-1.2 pp** [Slide 20] |
| **CommonSenseQA** | 42.8% | 11.6% | **39.8%** | 5.8% | **-34.0 pp** [Slide 20] |

#### Combining Exploration and Refinement: Parallel-Distill-Refine (PDR)
**Parallel-Distill-Refine (`PDR`, Madaan et al., 2025, Figure 2; related: `Recursive Self-Aggregation`)** merges parallel exploration with sequential refinement by distilling multiple parallel candidates into a compact shared summary (**bounded workspace**) that conditions all candidates in the next round [Slide 21]:

```
Parallel-Distill-Refine (PDR) & Unified Test-Time Search [Slides 21, 30]
  Breadth   Round 0             Round 1 (Prior work + feedback)     Round 2
     │       [ A0 ] ─────────────▶ [ A1 ] ────────────────────────▶ [ A2 ] ──┐
     │           ╲               ╱     ╲                          ╱          ├──▶ [ Check / Select ]
     │            ╲ (shared     ╱       ╲ (shared                ╱           │       Final Answer
     │             ╲ summary)  ╱         ╲ summary)             ╱            │
     ▼       [ B0 ] ─────────────▶ [ B1 ] ────────────────────────▶ [ B2 ] ──┘
                    Sharing across attempts: bounded workspace / prior experience
```

---

### 4. Putting It Together for Long-Horizon Agents

Scaling test-time search to multi-step software engineering agents requires solving context blowup across long trajectories and noisy LLM judges (`Kim et al., Scaling Test-Time Compute for Agentic Coding, 2026`) [Slides 22–25]:

#### 1. Structured Trajectory Summarization
Because raw agent trajectories are too long to compare or reuse directly, an LLM generates a structured JSON summary of each rollout capturing diagnostic findings and proposed edits (Appendix G, Figure 23) [Slide 23]:
* `"key_discoveries"`: concise root-cause findings (e.g., `"Add(ZeroMatrix, ZeroMatrix) evaluates to scalar 0"`, `"MatAdd(0, ZeroMatrix, ZeroMatrix) canonicalizes to 0 because rm_id removes all identities and keeps the first one (0)"`).
* `"solution_approach"`: `"strategy"` describing the exact file/function patch (e.g., modifying `get_postprocessor` in `sympy/matrices/expressions/matexpr.py`).

#### 2. Recursive Tournament Voting (RTV)
**Recursive Tournament Voting (§2.3 & Figure 2)** scales LLM-as-a-judge selection across $N$ rollouts by comparing trajectory summaries in small groups of size $G$ and aggregating $V$ independent judge votes per matchup to suppress judge noise [Slide 24]:

```
Recursive Tournament Voting Example (N = 4, G = 2, V = 8) [Slide 24]
  Parallel Rollouts      Round 0 (1/4 pass = 0.25)        Round 1 (1/2 pass = 0.5)     Round 2 - Final (1/1 pass = 1.0)
  [Rollout 0 (PASS)] ──▶ [summary 0] ──┐
                                       ├──(V=8 votes)──▶ [summary 0] ──┐
  [Rollout 1 (FAIL)] ──▶ [summary 1] ──┘                               │
                                                                       ├──(V=8 votes)──▶ [summary 0 (WINNER)]
  [Rollout 2 (FAIL)] ──▶ [summary 2] ──┐                               │
                                       ├──(V=8 votes)──▶ [summary 3] ──┘
  [Rollout 3 (FAIL)] ──▶ [summary 3] ──┘
```

#### 3. Selection and Reuse Across Rounds
Following PDR, later agent rollouts condition on summaries selected from the prior round, and RTV is also applied to pick the final patch [Slide 25]. On **100 SWE-bench tasks** (mean rollout success before final selection, Figure 3 & Table 1), sharing multiple summaries beats single-rollout refinement, and using **RTV (`Select-K`)** to filter which summaries are reused yields further gains over `Random-K` [Slide 25]:

| Model | Single-rollout (Iter 0 $\to$ Iter 1) | Random-$K$ (Iter 0 $\to$ Iter 1) | Select-$K$ via RTV (Iter 0 $\to$ Iter 1) |
| :--- | :---: | :---: | :---: |
| **Claude-4.5-Sonnet** | 69.87 $\to$ 70.87 (+1.00) | 69.87 $\to$ 75.06 (+5.19) | 69.87 $\to$ **78.06 (+8.19)** [Slide 25] |
| **Gemini-3.1-Pro** | 72.69 $\to$ 73.75 (+1.06) | 72.69 $\to$ 76.94 (+4.25) | 72.69 $\to$ **79.25 (+6.56)** [Slide 25] |

---

### 5. Harness Optimization & Compute Allocation

#### Agent Harnesses & Automated Harness Search (`Meta-Harness`)
A **harness** is the surrounding orchestration code that controls how a model with fixed weights is called (e.g., formatting few-shot examples, assembling `PROMPT_TEMPLATE`, invoking `self.call_llm(prompt)`, and parsing JSON fields such as `extract_json_field(response, "final_answer")`) [Slide 27].

**Meta-Harness (Lee et al., 2026, Figure 2)** treats harness design itself as a trajectory/code search problem over fixed model weights [Slide 28]:

```
Meta-Harness Optimization Loop [Slide 28]
┌─────────────────────────────┐   (1) Propose Harness Code    ┌──────────────┐   ┌───────────────────────┐
│ Filesystem w/ All Experience│ ────▶ [ Proposer Agent ] ───▶ │ Harness Code │ + │ Frozen LLM Weights    │
│ (folders 1, 2, ... with     │         (Maximize Score)      └──────────────┘   └──────────┬────────────┘
│  prior code, traces, scores)│                                                             │ (2) Evaluate
└──────────────▲──────────────┘                                                             ▼     on Tasks
               │             (3) Store ALL Logs to Filesystem                      [ Proposed Code,       ]
               └────────────────────────────────────────────────────────────────── [ Reasoning Traces,    ]
                                                                                   [ Eval Score           ]
```

* **Proposer agent:** A coding agent that inspects prior harness code, scores, and execution traces stored in a persistent filesystem and edits the harness to maximize task reward [Slide 28].
* **Task evaluation:** Runs the candidate harness paired with fixed LLM weights on target tasks and persists all code, reasoning traces, and evaluation scores back to the filesystem [Slide 28].

#### Joint Weight and Harness Optimization (`WHALE`)
**WHALE (Kim et al., 2026, Figure 1(a–b), §§3–4)** jointly optimizes model weights and harness code via **alternating optimization**, outperforming harness-only, weight-only, and prompt+weight baselines across all three evaluated domains [Slide 29]:

| Adaptation Method | Optimization Scope | SearchQA (%) | Math (%) | Chess (%) |
| :--- | :--- | :---: | :---: | :---: |
| **Meta-Harness** | Harness only | 38.3 | 0.4 | 19.8 [Slide 29] |
| **Rejection SFT** | Weights only | 38.3 | 15.4 | 22.2 [Slide 29] |
| **Fast-Slow** | Prompts + weights | 35.3 | 17.9 | 25.7 [Slide 29] |
| **WHALE** | **Harness + weights** | **48.3** | **24.8** | **29.8** [Slide 29] |

#### Diagnostic Rule: Where to Spend Additional Compute
Synthesizing breadth, sequential refinement, cross-attempt sharing, and final selection yields a two-case diagnostic rule for allocating test-time compute [Slide 30]:
1. **If $\text{pass@}k$ scores are low:** spend compute on **increasing breadth** (more/more-diverse parallel rollouts) or **feedback conditioning** (iterative refinement and cross-attempt summary reuse).
2. **If final accuracy is much lower than $\text{pass@}k$:** spend compute on **improving the selector / verifier** (stronger reward models, execution consensus, or tournament vote aggregation) rather than blind additional sampling.

## Data Science & Engineering Takeaways
* **When to use these techniques:**
  * Use **parallel repeated sampling + execution checks** whenever ground-truth or fast executable verification exists (unit tests, proof checkers, deterministic runtime outputs for `MBR-Exec` clustering) so actual accuracy tracks $\text{pass@}k$ closely [Slides 5–6, 10, 14].
  * Train a **balanced outcome verifier (`SWE-Gym`)** on complete agent trajectories labeled by task tests when ground-truth tests are unavailable at inference time, enabling log-linear inference scaling [Slide 11].
  * Use **structured trajectory summarization + Recursive Tournament Voting (`RTV`) + `Select-K` reuse** for long-horizon coding agents where raw trajectories exceed judge context limits and single LLM-as-a-judge calls are noisy [Slides 23–25].
  * Use **Meta-Harness** when model weights are frozen (e.g., closed API models) and evaluation traces are available, or **WHALE** when both weights and harness code can be co-adapted on tasks where harness-only adaptation plateaus (e.g., Math: `0.4%` $\to$ `24.8%`) [Slides 28–29].
* **When NOT to use these techniques (Anti-Patterns):**
  * Do **not** rely on **ungrounded intrinsic self-refinement** (LLM critiquing its own reasoning without external verifier feedback); it degrades accuracy on reasoning benchmarks (`-1.2 pp` on GSM8K, `-34.0 pp` on CommonSenseQA) by flipping correct answers to incorrect [Slide 20].
  * Do **not** scale `Best-of-N` blindly to large $k$ under an uncalibrated reward model or high false-positive verifier; selection accuracy can plateau well below oracle coverage (e.g., $76.0\%$ limit at $p=0.25, q=0.95, r=0.10$) or even **decline** as $k$ increases (`Large Language Monkeys` MATH) [Slides 8, 15].
  * Do **not** rely solely on **temperature tuning** to increase candidate diversity on reasoning models that fix $T = 1.0$, or single-pass `Verbalized Sampling` for multi-step interactive agents; prefer diverse prompt conditioning (`Mode-conditioning`) or diversity-aware RL objectives [Slides 3, 7].
* **Critical Failure Modes & Gotchas:**
  * *False-positive dominance under low base accuracy:* In accept-first verification, asymptotic accuracy $\frac{p q}{p q + (1 - p) r}$ is heavily sensitive to false positives $r$ whenever $p$ is small—a $10\%$ false-positive rate caps accuracy at $76\%$ when $p = 25\%$ even with $95\%$ recall [Slide 15].
  * *Reward hacking / Best-of-$N$ regression:* On MATH (`Large Language Monkeys`), `Best-of-N` degrades beyond moderate $k$ while `Score + vote` and `Output vote` remain stable—combining scores with majority voting mitigates single-outlier verifier errors [Slide 8].
  * *Context bloat in multi-round agents:* Passing raw multi-turn trajectories across refinement rounds or directly to an LLM judge breaks down at scale; distill into compact structured summaries (`key_discoveries`, `solution_approach`) before pairwise/group tournament selection [Slides 21, 23–24].
* **Evaluation Criteria for Test-Time Search Systems:**
  * Always report **both $\text{pass@}k$ (oracle coverage) and verifier-selected final accuracy** as a function of $k$ to separate exploration bottlenecks from selection bottlenecks [Slides 6, 8, 30].
  * Measure **verifier calibration via true-positive ($q$) and false-positive ($r$) acceptance rates** rather than accuracy alone, since $r$ dictates the asymptotic test-time scaling ceiling [Slide 15].
  * For iterative refinement, track the **transition matrix** (`Correct -> Incorrect` vs. `Incorrect -> Correct`) to confirm refinement produces net positive improvement rather than blind-spot drift [Slide 20].
  * For multi-round summary reuse, ablate **`Select-K` against `Random-K` and `Single-rollout`** on mean rollout success before final selection to verify that both breadth sharing and selector quality contribute real lift [Slide 25].

## Key Readings & References
* [Large Language Monkeys: Scaling Inference Compute with Repeated Sampling](https://arxiv.org/abs/2407.21787v3) — Brown et al. (2024), Figure 7; demonstrates massive coverage gains on MATH up to $k = 10^4$ alongside the gap to `Output vote`, `Best-of-N`, and `Score + vote` [Slide 8].
* [Rethinking Thinking Tokens: LLMs as Improvement Operators (PDR)](https://arxiv.org/abs/2510.01123v1) — Madaan et al. (2025), Figure 2; introduces Parallel-Distill-Refine, sharing a distilled bounded-workspace summary across parallel refinement rounds [Slides 19, 21].
* [Scaling Test-Time Compute for Agentic Coding](https://arxiv.org/abs/2604.16529v1) — Kim et al. (2026), §2.3, Figures 2–3, Table 1, Appendix G; combines structured trajectory summarization, Recursive Tournament Voting (`RTV`), and `Select-K` cross-round summary reuse on SWE-bench [Slides 23–25].
* [Meta-Harness: End-to-End Optimization of Model Harnesses](https://arxiv.org/abs/2603.28052v1) — Lee et al. (2026), §3 & Figure 2; uses a coding proposer agent backed by a full-experience filesystem to optimize harness code around frozen LLM weights [Slides 27–28].
* [Evaluating Large Language Models Trained on Code (Codex)](https://arxiv.org/abs/2107.03374v2) — Chen et al. (2021), Figure 7; establishes $\text{pass@}k$ temperature scaling and shows heuristic rankers (`Mean logp`, `Sum logp`, `Docstring backtranslation`) trailing oracle coverage on HumanEval [Slides 7–8].
* [Verbalized Sampling](https://arxiv.org/abs/2510.01171v4) — Zhang et al. (2025/2026); improves coverage by eliciting multiple candidate responses in a single pass (noted as less applicable for multi-step agents) [Slide 7].
* [Mode-Conditioning](https://arxiv.org/abs/2512.01127v1) — Wu et al. (2025); improves candidate coverage by prompting across a diverse set of modes/prompts [Slide 7].
* [Rewarding the Unlikely](https://arxiv.org/abs/2506.02355v2) — He et al. (2025); incentivizes output diversity and $\text{pass@}k$ coverage during training [Slide 7].
* [Differential Smoothing](https://proceedings.mlr.press/v306/gai26a.html) — Gai et al. (2026); training-time optimization targeting diversity and $\text{pass@}k$ coverage [Slide 7].
* [MaxRL](https://proceedings.mlr.press/v306/tajwar26a.html) — Tajwar et al. (2026); RL training objective optimizing directly for $\text{pass@}k$ [Slide 7].
* [SWE-Gym](https://arxiv.org/abs/2412.21139v2) — Pan et al. (2024/2025), §5.1.1, Appendix B.6 & Figure 1 (bottom); trains a balanced `YES`/`NO` outcome verifier on complete OpenHands runs for log-linear inference-time scaling on SWE-Bench Verified [Slide 11].
* [Self-Consistency Improves Chain of Thought Reasoning in Language Models](https://arxiv.org/abs/2203.11171) — Wang et al. (2022/2023); aggregates multiple sampled reasoning chains by majority vote over final answers [Slide 13].
* [From Decoding to Meta-Generation](https://arxiv.org/abs/2406.16838v2) — Welleck et al. (2024), §4.2.2; formalizes self-consistency as Minimum Bayes Risk (MBR) decoding under 0–1 answer loss [Slide 13].
* [Natural Language to Code Translation with Execution (MBR-Exec)](https://aclanthology.org/2022.emnlp-main.231/) — Shi et al. (2022); executes sampled programs and selects via consensus clustering over runtime outputs [Slide 14].
* [Competition-Level Code Generation with AlphaCode](https://arxiv.org/abs/2203.07814) — Li et al. (2022); scales execution-based clustering and filtering across large candidate pools [Slide 14].
* [Reflexion: Language Agents with Verbal Reinforcement Learning](https://arxiv.org/abs/2303.11366) — Shinn et al. (NeurIPS 2023), §4.3; converts scalar or predicted evaluation feedback into verbal reflections stored across retry attempts [Slides 18–19].
* [Self-Refine: Iterative Refinement with Self-Feedback](https://arxiv.org/abs/2303.17651v2) — Madaan et al. (2023), §2; outlines verification/feedback signals and iterative self-critique refinement loops [Slides 10, 19].
* [Teaching Large Language Models to Self-Debug](https://arxiv.org/abs/2304.05128v2) — Chen et al. (2023), §3; refines generated code iteratively using ground-truth unit test execution feedback [Slide 19].
* [Large Language Models Cannot Self-Correct Reasoning Yet](https://arxiv.org/abs/2310.01798) — Huang et al. (2023/2024), Figure 1; empirically demonstrates that intrinsic self-correction without oracle labels degrades accuracy on GSM8K and CommonSenseQA [Slide 20].
* [Recursive Self-Aggregation](https://arxiv.org/abs/2509.26626v2) — Related multi-round parallel aggregation and refinement framework paired with PDR [Slide 21].
* [WHALE: A Simple Recipe for Joint Harness-Weight Optimization](https://arxiv.org/abs/2609.00196v1) — Kim et al. (2026), Figure 1(a–b), §§3–4; alternates model weight training with harness search, achieving top post-adaptation accuracy on SearchQA, Math, and Chess [Slide 29].
* [Tree Search for Language Model Agents (web-search example)](https://arxiv.org/abs/2407.01476) — VisualWebArena parallel trajectory sampling illustration used on the opening example slide [Slide 2].
* [Claude: extended thinking and sampling settings](https://platform.claude.com/docs/en/build-with-claude/extended-thinking) — Documentation illustrating fixed temperature constraints in reasoning models [Slide 3].
* [DeepSeek-R1 usage recommendations](https://github.com/deepseek-ai/DeepSeek-R1) — Model-specific sampling configuration guidelines for reasoning models [Slide 3].
* [Meta-Harness: few-shot text-classification baseline](https://github.com/stanford-iris-lab/meta-harness/blob/main/reference_examples/text_classification/agents/fewshot_memory.py#L92-L99) — Reference harness snippet illustrating editable orchestration code around fixed model weights [Slide 27].
* [Darwin Gödel Machine](https://arxiv.org/abs/2505.22954v3) — *(Course reading list)* Related self-improving agent/harness evolution reference listed in lecture metadata.
* [Group-Evolving Agents](https://arxiv.org/abs/2602.04837v1) — *(Course reading list)* Related population-level agent evolution reference listed in lecture metadata.

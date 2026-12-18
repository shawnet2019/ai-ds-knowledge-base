---
course_id: "cmu-11768"
item_id: "L08"
title: "Training 1: Supervised Fine-Tuning (SFT)"
date: "Thu, Sep 17"
video_url: "https://www.youtube.com/watch?v=O3HSU0AoILc&list=PLSN0qpDfUvTM&index=8"
slides_url: "https://www.cmu-agents.com/slides/lecture-08-sft.pdf"
primary_paper_url: "https://microsoft.ai/pdf/mai-thinking-1.pdf"
tags: [supervised-fine-tuning, agent-training, trajectory-distillation, loss-masking, agent-data-protocol, rl-cold-start]
---

# L08: Training 1: Supervised Fine-Tuning (SFT)

## Executive Summary
While context windows and external memory artifacts adapt agents without altering weights, **Supervised Fine-Tuning (SFT)** bakes tool-calling syntax, multi-turn persistence, and domain workflows directly into model parameters so every subsequent call inherits the behavior with zero prompt overhead. In frontier agent post-training pipelines, SFT serves two distinct roles: providing a clean **cold-start policy** before reinforcement learning (avoiding base-model RL pathologies such as language mixing and weak initial reward signal) and **self-distilling / consolidating** specialist RL policies back into a single generalist checkpoint. Building effective agentic SFT requires careful engineering across loss masking, chat-template invariance, teacher and task-source selection, cross-domain data standardization (Agent Data Protocol), token-vs.-sample mixture balancing, MoE load balancing, and whole-conversation packing, while evaluating end-to-end in live harnesses to overcome teacher-forcing exposure bias.

## Core Concepts, Diagrams & Architecture

### 1. Updating Model Weights & SFT's Place in the Agent Training Pipeline
An agent trajectory (e.g., from SWE-Gym) consists of interleaved `system`, `user`, `assistant`, and `observation` turns inside a sandboxed environment with tools such as `bash` and a file editor, where repository unit tests determine final success [00:49](https://youtu.be/O3HSU0AoILc?t=49). Updating an agent via **model weights** complements context-window conditioning and external memory/skills [01:55](https://youtu.be/O3HSU0AoILc?t=115):

| Update Mechanism | Pros | Cons |
| :--- | :--- | :--- |
| **Context Window** | High fidelity to recent interaction | Costly, noisy, does not decide what matters [02:04](https://youtu.be/O3HSU0AoILc?t=124) |
| **External Artifacts** *(Memory / Skills)* | Inspectable, editable, retrievable, portable across models | Must be induced, selected, and maintained [02:14](https://youtu.be/O3HSU0AoILc?t=134) |
| **Model Weights** *(SFT / RL)* | Faster inference, zero extra prompt tokens, broad behavior change [02:29](https://youtu.be/O3HSU0AoILc?t=149) | Expensive per training run, opaque, one-directional, model-specific [02:37](https://youtu.be/O3HSU0AoILc?t=157) |

Training on trajectories teaches four things simultaneously: (1) how to emit valid tool calls for a specific harness, (2) how to sustain long multi-turn conversations, (3) what tool results look like so the model waits for observations instead of fabricating them, and (4) whatever incidental habits appear in the demonstrations (extra commentary, repeated commands, or a single problem-solving style) [03:25](https://youtu.be/O3HSU0AoILc?t=205).

Modern frontier training stacks organize weight updates into a staged pipeline [04:11](https://youtu.be/O3HSU0AoILc?t=251), [05:34](https://youtu.be/O3HSU0AoILc?t=334) [MAI-Thinking-1, Fig. 12, p. 31]:

```
Pre-training ──▶ Mid-training ──▶ Cold-Start SFT ──▶ Domain Specialist RL ──▶ Consolidation SFT / On-Policy Distillation ──▶ Final RL
 (fixed corpus)  (fixed corpus)   (fixed corpus)     (live rollouts + rewards)  (distill specialists into 1 model)          (lightweight)
```

* **Why SFT Remains Essential Before RL:** Running RL directly on a base model (as in **DeepSeek-R1-Zero**) produced unreadable, mixed-language outputs; adding a few thousand curated SFT examples in **DeepSeek-R1** established a coherent cold-start policy for subsequent RL [06:26](https://youtu.be/O3HSU0AoILc?t=386). Similarly, **Kimi** trains tool calling and long-horizon task completion during SFT before RL [06:17](https://youtu.be/O3HSU0AoILc?t=377), while **MAI-Thinking-1** uses SFT for **self-distillation** (recovering from numeric collapses, migrating from raw prompts to native chat format, and transferring progress to newer base checkpoints) and **specialist consolidation** across STEM, SWE/agentic, and helpfulness/safety RL teachers [MAI-Thinking-1, Sec. 3.1.4 & 3.5, pp. 34–35, 49].

| Dimension | Supervised Fine-Tuning (SFT) | Reinforcement Learning (RL) |
| :--- | :--- | :--- |
| **Training Data** | Fixed corpus of recorded trajectories (stronger teacher or self) [05:06](https://youtu.be/O3HSU0AoILc?t=306), [07:23](https://youtu.be/O3HSU0AoILc?t=443) | Model's own live rollouts scored by a verifier or reward model [05:14](https://youtu.be/O3HSU0AoILc?t=314), [07:49](https://youtu.be/O3HSU0AoILc?t=469) |
| **Supervision Signal** | Dense: one target token at every assistant position [07:34](https://youtu.be/O3HSU0AoILc?t=454) | Sparse: one scalar reward per long multi-turn rollout [07:57](https://youtu.be/O3HSU0AoILc?t=477) |
| **Infrastructure** | Trajectories + GPUs [07:37](https://youtu.be/O3HSU0AoILc?t=457) | Live environment, isolated sandboxes, checkable rewards [08:04](https://youtu.be/O3HSU0AoILc?t=484) |
| **Core Strength** | Learning tool schemas, formats, and general agentic capabilities across long horizons [07:41](https://youtu.be/O3HSU0AoILc?t=461), [53:18](https://youtu.be/O3HSU0AoILc?t=3198) | Sharpening behaviors the model already attempts; domain-specific reasoning climbs [08:12](https://youtu.be/O3HSU0AoILc?t=492), [53:23](https://youtu.be/O3HSU0AoILc?t=3203) |
| **Primary Limitation** | Bounded by teacher ceiling; copies wrong or narrow demonstrations [07:44](https://youtu.be/O3HSU0AoILc?t=464), [56:15](https://youtu.be/O3HSU0AoILc?t=3375) | Fails if cold-start policy is too weak to achieve non-zero reward [08:19](https://youtu.be/O3HSU0AoILc?t=499) |

### 2. Trajectory Serialization, Loss Masking & Reasoning Balance
To train a language model on a multi-turn trajectory, a **chat template** renders the structured roles (`system`, `user`, `assistant`, `observation`) into a single flat token sequence delimited by model-specific special tokens (e.g., Qwen's `<|im_start|>`, `<|im_end|>`, `<tool_call>`) [08:35](https://youtu.be/O3HSU0AoILc?t=515). Once rendered and tokenized, the trainer discards role metadata and sees only the token sequence $x_{1:T}$ and a binary per-token loss mask $m_{1:T} \in \{0, 1\}^T$ [12:54](https://youtu.be/O3HSU0AoILc?t=774), [13:32](https://youtu.be/O3HSU0AoILc?t=812).

Agentic SFT is **imitation learning with teacher forcing** minimizing masked token-level cross-entropy loss [10:20](https://youtu.be/O3HSU0AoILc?t=620), [63:27](https://youtu.be/O3HSU0AoILc?t=3807), [64:20](https://youtu.be/O3HSU0AoILc?t=3860):

$$
\mathcal{L}_{\text{SFT}}(\theta) = -\frac{\sum_{t=1}^{T} m_t \log p_\theta(x_t \mid x_{\lt t})}{\sum_{t=1}^{T} m_t}
$$

* **Exact Mask Boundaries:** Standard agentic SFT sets $m_t = 0$ on `system`, `user`, `observation`, and assistant role-header tokens (treating them strictly as conditioning context), and sets $m_t = 1$ on assistant message content **plus the end-of-turn / stop token** [09:54](https://youtu.be/O3HSU0AoILc?t=594), [15:54](https://youtu.be/O3HSU0AoILc?t=954). Leaving the stop token unmasked is essential so the model learns when to yield control; in templates like Kimi's, separate special tokens distinguish ending a message, ending a tool call, and finishing the task [16:25](https://youtu.be/O3HSU0AoILc?t=985). Frameworks like **LLaMA-Factory** expose explicit switches such as `train_on_prompt`, `mask_history`, and sequence cutoff length [13:47](https://youtu.be/O3HSU0AoILc?t=827).
* **Open Question — Supervising on Observations:** Masking observations is the standard default because the environment produces tool outputs, and single-turn instruction-tuning findings where unmasking prompts helped (long prompts, short answers, small datasets) invert all three properties of agent trajectories [11:18](https://youtu.be/O3HSU0AoILc?t=678), [21:27](https://youtu.be/O3HSU0AoILc?t=1287). However, experimental work such as Meta's **Computational World Model** trains on code-execution outputs to build internal execution-semantics world models—improving planning on aligned tasks at the risk of consuming capacity on smaller models [12:03](https://youtu.be/O3HSU0AoILc?t=723).
* **Reasoning Blocks & Balanced SFT:** Long chain-of-thought (CoT) reasoning blocks introduce two masking decisions: whether reasoning remains in multi-turn context and whether it carries loss [17:02](https://youtu.be/O3HSU0AoILc?t=1022). For example, **Nemotron-3-Ultra** retains budget-truncated reasoning in context while masking the artificial cutoff from the loss [17:52](https://youtu.be/O3HSU0AoILc?t=1072). Because verbose reasoning traces vastly outnumber short tool-call tokens, unweighted token loss can let reasoning drown out execution correctness; **Balanced SFT** reweights reasoning vs. tool-call tokens so agents learn both planning and reliable multi-turn execution [18:27](https://youtu.be/O3HSU0AoILc?t=1107).
* **Sample-Weight vs. Token-Weight Skew:** Balancing an SFT mixture by trajectory count does *not* balance it by gradient-carrying tokens because reasoning/coding trajectories are far longer than chat responses [20:00](https://youtu.be/O3HSU0AoILc?t=1200) [MAI-Thinking-1, Table 10, p. 49]:

| Capability (MAI-Thinking-1 Consolidation SFT) | Sample Weight | Token Weight |
| :--- | :---: | :---: |
| **STEM and Coding** | 56% | 89% |
| **Agentic Capability** | 11% | 9% |
| **General Helpfulness and Safety** | 33% | 2% |

### 3. Trajectory Sourcing, Filtering, Teacher Selection & Scaling
Agent SFT data generation falls into a $2 \times 2$ taxonomy based on **who runs the task** and **whether runs are verifier-filtered** [22:32](https://youtu.be/O3HSU0AoILc?t=1352):

| Trajectory Generator | Keep All Runs | Keep Verifier-Passed Runs Only |
| :--- | :--- | :--- |
| **Stronger Teacher Model** | Plain distillation [23:15](https://youtu.be/O3HSU0AoILc?t=1395) | **Rejection-sampled distillation** *(dominant open agent SFT: SWE-Gym, Nemotron, Open-Source Agent)* [23:20](https://youtu.be/O3HSU0AoILc?t=1400), [24:04](https://youtu.be/O3HSU0AoILc?t=1444) |
| **Self (Target Model)** | Unfiltered self-SFT *(MAI ablation found similar results to pass-only, though MAI ultimately kept passing traces)* [23:37](https://youtu.be/O3HSU0AoILc?t=1417) [MAI-Thinking-1, p. 35] | **Expert Iteration / Self-Distillation** *(iterative generate–verify–SFT loop; MAI-Thinking-1 Sec. 3.1.4)* [23:50](https://youtu.be/O3HSU0AoILc?t=1430), [24:27](https://youtu.be/O3HSU0AoILc?t=1467) |

Empirical lessons from **SWE-Gym**, **Open-Source Agent**, and **MAI-Thinking-1**:
* **Passing Traces Still Contain Bad Habits:** Unit tests only validate the final repository state; a passing trajectory may thrash in an edit-test loop or leave debug `print` statements in the patch, and SFT cross-entropy imitates every intermediate action indiscriminately [26:12](https://youtu.be/O3HSU0AoILc?t=1572).
* **Length / Turn-Count Filtering:** In Open-Source Agent ablations, simply dropping trajectories with fewer than 5 turns yielded the best average gain—even though it occasionally discards clean 4-turn fixes and retains messy 14-turn runs—because very short traces either failed prematurely or solved the issue in one shot without demonstrating error recovery [27:26](https://youtu.be/O3HSU0AoILc?t=1646).
* **Clean Fixes vs. Error Recovery:** Comparing (A) a clean 4-turn fix, (B) a longer trajectory with a failed edit followed by test-driven recovery, and (C) 11 no-op turns: (C) teaches aimless looping and should be dropped, while mixing (A) and (B) teaches both first-try precision and error recovery without over-teaching mistakes [34:07](https://youtu.be/O3HSU0AoILc?t=2047), [59:15](https://youtu.be/O3HSU0AoILc?t=3555).
* **Strongest Benchmark Model $\neq$ Best SFT Teacher:** Open-Source Agent found that the top-ranked model at the time (**GPT-5.3-Codex**) was actually the *worst* SFT teacher—yielding smaller gains or regressions—likely due to incompatible reasoning/solution styles relative to the student. Testing multiple candidate teachers empirically on the student is far more reliable than picking by leaderboard rank [29:10](https://youtu.be/O3HSU0AoILc?t=1750).
* **Task Diversity Beats Repeated Rollouts:** Scaling trajectory count on a fixed task set improves resolution rates (saturating earlier on smaller models) [25:07](https://youtu.be/O3HSU0AoILc?t=1507), but upsampling extra rollouts from the *same* tasks plateaus or drops, whereas adding *new tasks* via synthetic augmentation keeps climbing [32:45](https://youtu.be/O3HSU0AoILc?t=1965). MAI-Thinking-1 independently confirms that for a fixed token budget, **prompt diversity** outperforms multiple traces per prompt, simple random sampling beats shortest-trace/heuristic filtering, and sampling traces across **multiple later RL checkpoints** (rather than early checkpoints or only the final checkpoint) maximizes diversity for subsequent RL [MAI-Thinking-1, pp. 35–36].
* **Task-Source Selection:** Source-to-benchmark alignment dominates SFT outcomes (e.g., SWE-Smith drives large gains on SWE-bench Verified but much less on Terminal-Bench); mixing **4–8** complementary sources is an empirical sweet spot before broader unfocused mixing stops helping [31:16](https://youtu.be/O3HSU0AoILc?t=1876).

### 4. Standardizing Multi-Source Agent Data: Agent Data Protocol (ADP)
Public agent datasets use incompatible schemas (e.g., **GoBrowse** records accessibility trees while **Mind2Web** records raw HTML), creating an $M \times N$ engineering burden when combining $M$ datasets to train $N$ distinct agent harnesses [37:50](https://youtu.be/O3HSU0AoILc?t=2270). **Agent Data Protocol (ADP)** introduces a canonical intermediate representation that reduces conversion complexity from $O(M \times N)$ to $O(M + N)$ [39:13](https://youtu.be/O3HSU0AoILc?t=2353):

```
[GoBrowse (a11y tree)] ──┐                        ┌──▶ [OpenHands Format]
[Mind2Web (HTML)]      ──┼──▶ [Canonical ADP IR] ─┼──▶ [Claude Code / SWE-Agent]
[SWE / Tool Datasets]  ──┘   (preserves raw obs)  └──▶ [Custom Harness]
```

* ADP preserves multimodal/structural observation variants (e.g., storing both HTML and accessibility trees) so downstream adapters choose the exact representation, system prompt, and long-context policy needed by the target harness, followed by automated verification that tool calls parse cleanly, match function schemas, and terminate properly [39:51](https://youtu.be/O3HSU0AoILc?t=2391), [40:36](https://youtu.be/O3HSU0AoILc?t=2436).
* **Cross-Domain Positive Transfer:** Holding the model, harness, and evaluation fixed, training on a diverse multi-source ADP mixture outperformed matching single-domain SFT *even on each domain's own benchmark* [41:23](https://youtu.be/O3HSU0AoILc?t=2483).

### 5. Production SFT Engineering: Recipes, MoE Routing, Packing & Template Drift
Production agentic SFT runs full-parameter fine-tuning at long context lengths (though LoRA remains viable under tight compute budgets) [43:55](https://youtu.be/O3HSU0AoILc?t=2635), [58:22](https://youtu.be/O3HSU0AoILc?t=3502):

| System | Sequence Length | Batch / Schedule & Key Recipe Choices |
| :--- | :---: | :--- |
| **Nemotron-3-Ultra** | 294K packed | Batch size 64, decaying LR; masks artificial budget-truncated reasoning cutoffs; open post-training data, checkpoints, and recipe [17:52](https://youtu.be/O3HSU0AoILc?t=1072), [42:57](https://youtu.be/O3HSU0AoILc?t=2577), [48:20](https://youtu.be/O3HSU0AoILc?t=2900) |
| **MAI-Thinking-1 (Self-Distillation & Consolidation SFT)** | 128K packed | Global batch 2,048, AdamW (wd $0.001$), cosine LR $1.7 \times 10^{-5} \rightarrow 5.2 \times 10^{-6}$ (2% warmup) for self-distillation ($\mathcal{O}(1\text{M})$ traces + mid-training data to preserve long-context); Consolidation SFT runs 4 epochs with LR $1 \times 10^{-5}$ decaying $2\times$; high **dropout 0.15** [43:14](https://youtu.be/O3HSU0AoILc?t=2594) [MAI-Thinking-1, pp. 35–37, 49] |
| **K2 Horizon** | 512K | 3-stage SFT with LR decay on high-quality subsets, recurrent SFT rounds after RL, plus open W&B loss curves, data, and intermediate checkpoints [43:33](https://youtu.be/O3HSU0AoILc?t=2613), [47:14](https://youtu.be/O3HSU0AoILc?t=2834), [57:48](https://youtu.be/O3HSU0AoILc?t=3468) |

Three critical systems failure modes distinguish production agent SFT from toy fine-tuning:
1. **MoE Expert Routing Collapse:** Fine-tuning sparse MoE models on narrow agentic trajectories causes a few experts to absorb nearly all tokens [44:16](https://youtu.be/O3HSU0AoILc?t=2656). **MAI-Thinking-1** counters this by setting the MoE load-balancing loss coefficient **$1000\times$ higher during SFT ($1 \times 10^{-2}$) than during RL ($1 \times 10^{-5}$)** alongside **dropout = 0.15**—preserving balanced routing and high policy entropy into subsequent RL without destabilizing RL updates [44:59](https://youtu.be/O3HSU0AoILc?t=2699) [MAI-Thinking-1, p. 37].
2. **Whole-Conversation Best-Fit Packing (Nemotron):** Rather than concatenating and splitting/truncating trajectories at fixed chunk boundaries (which induces hallucination from missing prefixes), assign each full conversation to the pack whose remaining capacity it fits most tightly, keep identical problems out of the same pack, and shuffle packs [45:33](https://youtu.be/O3HSU0AoILc?t=2733).
3. **Template Drift & Broken Prefix Invariance:** Training and serving chat templates must match down to exact whitespace [46:21](https://youtu.be/O3HSU0AoILc?t=2781). A subtle, fatal bug inside multi-turn tool loops occurs when a conditional thinking-block rule alters how an earlier assistant turn renders once a subsequent tool message is appended—breaking strict prefix invariance between turns [46:39](https://youtu.be/O3HSU0AoILc?t=2799).

### 6. Exposure Bias, Evaluation Rigor & SFT-to-RL Handoff
* **Teacher Forcing vs. Deployment (Exposure Bias):** SFT scores one action at a time conditioned on the *recorded* prefix, whereas at deployment the agent conditions on its *own* previous actions [48:50](https://youtu.be/O3HSU0AoILc?t=2930), [50:06](https://youtu.be/O3HSU0AoILc?t=3006). A single off-trajectory edit triggers a novel test failure never seen in the SFT corpus, where low training loss promises nothing about recovery behavior [49:13](https://youtu.be/O3HSU0AoILc?t=2953), [50:14](https://youtu.be/O3HSU0AoILc?t=3014).
* **Selecting SFT Checkpoints for RL Readiness:** Neither RL-from-base (barely moves / unreadable) nor SFT-alone (teacher-capped) matches SFT + RL [53:55](https://youtu.be/O3HSU0AoILc?t=3235). Over-training SFT—or using far more than $\mathcal{O}(1\text{M})$ traces during self-distillation—narrows the policy's output distribution and starves RL exploration [MAI-Thinking-1, p. 35]. Therefore, the optimal recipe picks an SFT checkpoint deliberately tuned for **downstream RL climbability** (preserving entropy and generalization) rather than maximizing standalone SFT benchmark score [53:01](https://youtu.be/O3HSU0AoILc?t=3181), [54:17](https://youtu.be/O3HSU0AoILc?t=3257).

## Data Science & Engineering Takeaways
* **When to Use Agentic SFT:**
  * Use SFT as a **cold-start stage before RL** to teach tool schemas, chat/stop tokens, and long-horizon general agentic competence [06:26](https://youtu.be/O3HSU0AoILc?t=386), [53:18](https://youtu.be/O3HSU0AoILc?t=3198).
  * Use **rejection-sampled distillation** when a stronger teacher model and verifiable environment (e.g., unit tests) exist [24:04](https://youtu.be/O3HSU0AoILc?t=1444).
  * Use **self-distillation / consolidation SFT** when resetting RL numerics after collapse, upgrading base checkpoints, switching chat formats, or merging parallel domain-specialist RL teachers into one unified model [MAI-Thinking-1, Sec. 3.1.4 & 3.5, pp. 34–35, 49].
* **When NOT to Rely on SFT Alone:**
  * Do **not** expect SFT to surpass the teacher ceiling when no stronger model exists—switch to RL / expert iteration on verifiable rollouts [55:14](https://youtu.be/O3HSU0AoILc?t=3314), [56:15](https://youtu.be/O3HSU0AoILc?t=3375).
  * Do **not** over-train SFT on massive duplicate/narrow datasets before RL, as policy narrowing harms downstream RL exploration [32:57](https://youtu.be/O3HSU0AoILc?t=1977) [MAI-Thinking-1, p. 35].
  * Do **not** use SFT when rapid, inspectable, model-portable iteration is required—prefer external skills/memory instead [02:14](https://youtu.be/O3HSU0AoILc?t=134), [03:00](https://youtu.be/O3HSU0AoILc?t=180).
* **Critical Failure Modes & Gotchas:**
  * *Masking & template bugs:* Masking out end-of-turn tokens prevents clean stopping; whitespace or conditional-thinking template drift breaks multi-turn prefix invariance [16:25](https://youtu.be/O3HSU0AoILc?t=985), [46:21](https://youtu.be/O3HSU0AoILc?t=2781).
  * *Token-share domination:* Long STEM/CoT traces can consume ~89% of loss tokens even at ~56% sample weight—monitor both sample and token distributions, and rebalance reasoning vs. tool-call loss [19:10](https://youtu.be/O3HSU0AoILc?t=1150), [20:36](https://youtu.be/O3HSU0AoILc?t=1236) [MAI-Thinking-1, Table 10, p. 49].
  * *Harness overfitting & teacher mismatch:* Collecting trajectories from a single harness (e.g., OpenHands) fails to transfer to other harnesses (Claude Code / Codex); top leaderboard models (e.g., GPT-5.3-Codex) can underperform as teachers [29:31](https://youtu.be/O3HSU0AoILc?t=1771), [51:32](https://youtu.be/O3HSU0AoILc?t=3092).
  * *MoE collapse & long-context forgetting:* Narrow SFT collapses MoE expert routing (fix with strong load-balancing loss $10^{-2}$ and dropout $0.15$) and erodes mid-trained long-context ability (fix by mixing mid-training data during self-distillation) [44:31](https://youtu.be/O3HSU0AoILc?t=2671) [MAI-Thinking-1, pp. 36–37].
  * *Conversation truncation:* Splitting or truncating trajectories mid-conversation induces hallucination—use best-fit whole-conversation packing [45:38](https://youtu.be/O3HSU0AoILc?t=2738).
* **Evaluation Criteria & Pre-Flight Checklist:**
  1. **20-example overfit sanity check:** Confirm loss drops near zero before full training; otherwise debug masking/template bugs upstream [50:43](https://youtu.be/O3HSU0AoILc?t=3043).
  2. **Live harness execution with verifiable outcomes:** Never substitute training loss for interactive rollout evaluation due to exposure bias [49:57](https://youtu.be/O3HSU0AoILc?t=2997), [50:58](https://youtu.be/O3HSU0AoILc?t=3058).
  3. **Leakage-free splits & harness transparency:** Keep all trajectories of a task on one side, split by repository when claiming cross-repo generalization, and verify published baselines aren't best-of-$N$ harnesses [51:06](https://youtu.be/O3HSU0AoILc?t=3066).
  4. **Out-of-domain regression tracking:** Measure non-target capabilities alongside the primary benchmark to detect catastrophic forgetting or mixture skew [52:07](https://youtu.be/O3HSU0AoILc?t=3127).

## Key Readings & References
* [Yueqi Song](https://yueqis.github.io/) — Guest lecturer (CMU) and co-author of **Agent Data Protocol (ADP)**, presenting agentic SFT masking, trajectory filtering, cross-domain multi-source mixtures, and SFT-to-RL handoff [00:00](https://youtu.be/O3HSU0AoILc?t=0), [37:33](https://youtu.be/O3HSU0AoILc?t=2253).
* [MAI-Thinking-1: Building a Hill-Climbing Machine](https://microsoft.ai/pdf/mai-thinking-1.pdf) — Microsoft AI technical report detailing self-distillation SFT ($\mathcal{O}(1\text{M})$ traces, prompt diversity, multi-checkpoint sampling, dropout $0.15$, $1000\times$ higher MoE load balancing during SFT vs. RL) and Consolidation SFT across STEM, agentic, and helpfulness/safety specialist teachers (Table 10 sample vs. token weights) [20:00](https://youtu.be/O3HSU0AoILc?t=1200), [43:14](https://youtu.be/O3HSU0AoILc?t=2594), [44:59](https://youtu.be/O3HSU0AoILc?t=2699) [MAI-Thinking-1, Sec. 3.1.4–3.1.5 & 3.5, pp. 34–37, 49].

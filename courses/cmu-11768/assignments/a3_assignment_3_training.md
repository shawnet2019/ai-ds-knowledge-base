---
course_id: "cmu-11768"
item_id: "A3"
title: "Assignment 3 · Training"
repo_url: "https://github.com/cmu-agents/assignment-3"
tags: [reinforcement-learning, grpo, async-rl, importance-weighting, sequence-extension, tinker-api]
---

# A3: Assignment 3 · Training

> **Source Note:** Synthesized strictly from `README.md`, `ASSIGNMENT.md`, and item metadata for CMU 11-768 Assignment 3 (`https://github.com/cmu-agents/assignment-3`, `scottyrl`, authored by Apurva Gandhi, Aditya Soni, and Demi Wang with feedback from 11-768 instructors and TAs).

## Objective & System Architecture

Assignment 3 builds **`scottyrl`**, a minimal, modular framework for training multi-turn LLM agents with reinforcement learning against any **Tinker-compatible** training backend. By targeting the Tinker API (`forward_backward`, `optim_step`, `sample`, etc.), `scottyrl` cleanly decouples high-level RL orchestration (agent harness, environments, trajectory stitching, advantage estimation, synchronous/asynchronous training loops) from distributed GPU execution and state—allowing students to self-host **SkyRL's** open-source Tinker service on **Modal** (`skyrl_tinker_modal/`, configured via `TINKER_BASE_URL`) while remaining compatible with hosted services (Thinking Machines' Tinker, Fireworks) or experimental self-hosted backends (Miles).

All training runs fine-tune **`Qwen/Qwen3.5-4B`** with **LoRA (rank 32)** using the `xml_toolcall` agent (`XMLToolCallAgent`), which keeps prompts in token space and emits one `<tool>name(args)</tool>` call per turn.

### End-to-End Pipeline Architecture

```text
Agent (XMLToolCallAgent, qwen3_5.jinja) <---> Async Env (Number Search / TextCraft-Synth)
        |  [scottyrl/rollout.py -> Trajectory (token-space LLMCalls + binary reward)]
        v
Data Pipeline (scottyrl/advantages.py + scottyrl/datagen.py)
        |  [group advantages + sequence extension stitching + loss masks -> TokenSequence]
        v
Trainers (scottyrl/train/common.py, sync.py, async_grpo.py)
        |  [Sync on-policy loop OR Async producer-consumer asyncio.Queue + staleness filter]
        v
TinkerSession.submit_update (scottyrl/tinker_adapter.py) ---> SkyRL Tinker Server on Modal
        |  [JSONL logs + trajectory transcripts + resumable checkpoints + W&B optional]
        v
Standalone vLLM Evaluation (serve_evaluation.py) & HF LoRA Export (<user>/scottyrl-a3-p5_textcraft_grpo)
```

### Environments & Compute Profile

| Environment | Tools & Termination | Reward & Budget | Dataset Splits | CoT (`enable_thinking`) | Approx. Cost / Walltime |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **Number Search** | `guess(n)` $\to$ too low / too high / correct | Binary $\{0,1\}$; exact binary-search budget $\lceil \log_2(\text{high} - \text{low} + 2) \rceil$ (no slack) | 50,000 train / 1,000 val | `false` | ~\$10 / ~40 min (debugging & ablations) |
| **TextCraft-Synth** (variant of Recursive Agent Optimization, arXiv:2605.06639) | `craft`, `get_info`, `view_inventory`, `finish` (exact DAG recipes from initial inventory) | Binary $\{0,1\}$; requires crafting all targets **and** calling `finish()` within step budget | 852 train / 213 medium val / 136 hard val | `true` (up to 512 tokens/turn) | ~\$100 / 6–8 h (single Part 5 hero run) |

Both environments set `model.preserve_thinking_history: true` by default to keep prior thinking blocks in prompt history so multi-turn episodes usually satisfy sequence extension.

---

## Core Implementation Requirements

Only **six files** contain `TODO(student)` stubs (signatures must remain unchanged because the autograder restores all other files to pristine copies and calls the stubs directly):

### Part 1: Trajectory Data Pipeline (`scottyrl/advantages.py`, `scottyrl/datagen.py`)

1. **Group Advantage Computation (`compute_group_advantages` in `scottyrl/advantages.py`):**
   - Implement **REINFORCE** ($A = r$, unbiased but high-variance under sparse binary rewards) and **GRPO** (sampling $G$ rollouts per task and subtracting the group mean reward as a baseline):

   $$
   A_i = r_i - \frac{1}{G} \sum_{k=1}^{G} r_k
   $$

   - Following Dr.GRPO (arXiv:2503.20783), do **not** divide by group reward standard deviation and do **not** add a KL penalty to a reference policy.
   - Detect **degenerate groups** where all $G$ rollouts share identical rewards (all $A_i = 0$) and skip them since they carry zero learning signal.

2. **Token-Space Sequence Extension & Loss Masking (`extension_suffix`, `stitch_trajectory`, `trajectory_to_training_sequences` in `scottyrl/datagen.py`):**
   - Convert each multi-turn `Trajectory` into `TokenSequence` objects carrying `mask`, sampling `logprobs`, and `advantages` for the episode policy gradient:

   $$
   \nabla_\theta J(\theta) = \mathbb{E}\left[ A \sum_{j : m_j = 1} \nabla_\theta \log \pi_\theta(t_{j+1} \mid t_{\le j}) \right]
   $$

   - **Sequence extension stitching:** Keep extending one contiguous token sequence while each subsequent LLM call's prompt is an exact prefix extension of the accumulated prompt plus completion; start a new `TokenSequence` whenever extension breaks (e.g., when `preserve_thinking_history: false` strips earlier `<think>` blocks, or when the model emits `<|endoftext|>` instead of `<|im_end|>`).
   - **Next-token alignment & masking:** A sequence of $n$ tokens yields $n - 1$ prediction targets where index $j$ corresponds to predicting `tokens[j + 1]`. A completion of length $c$ following a context of length $L$ occupies target indices `L - 1 : L - 1 + c` (not `L : L + c`). Assign `mask = 1` strictly to policy-sampled completion tokens (never prompt or environment observation tokens), paired with their sampling logprobs and episode advantage.

### Part 2: Synchronous REINFORCE & GRPO (`common.py`, `tinker_adapter.py`, `sync.py`)

3. **Shared Group Rollout & Batch Assembly (`collect_group`, `groups_to_batch` in `scottyrl/train/common.py`):**
   - `collect_group` runs all $G$ rollouts for one task concurrently; `groups_to_batch` computes group advantages and flattens non-degenerate groups into a training batch.

4. **Tinker Update Submission (`TinkerSession.submit_update` in `scottyrl/tinker_adapter.py`):**
   - Wire `TokenSequence` batches into Tinker's `forward_backward` / `optim_step` training primitives supporting the three framework losses over token importance ratios:

   $$
   \rho_j = \exp\left(\log \pi_\theta(t_{j+1} \mid t_{\le j}) - \log \pi_{\text{old}}(t_{j+1} \mid t_{\le j})\right)
   $$

   - `ppo` (GRPO runs): $-\sum_{j : m_j = 1} \min\left(\rho_j A_j, \operatorname{clip}(\rho_j, 1 - \epsilon, 1 + \epsilon) A_j\right)$
   - `importance_sampling` (REINFORCE run): $-\sum_{j : m_j = 1} \rho_j A_j$
   - `cross_entropy` (no-correction ablation): $-\sum_{j : m_j = 1} A_j \log \pi_\theta(t_{j+1} \mid t_{\le j})$

5. **Synchronous Trainer (`SyncTrainer` in `scottyrl/train/sync.py`):**
   - Implement `collect_batch`, `build_batch`, `update`, `evaluate_now`, and `train`, refreshing the sampling policy after every optimizer step so every batch remains strictly on-policy ($\rho \approx 1$).
   - Run `p2a_number_search_reinforce.yaml` ($G=1$, REINFORCE) and `p2b_number_search_grpo.yaml` ($G=8$, GRPO)—each 50 steps, 8 tasks/step, evaluating every 10 steps on 50 validation tasks ($k=4$) against `serve_number_search_sync.py`.

### Part 3: Asynchronous GRPO (`scottyrl/train/async_grpo.py`)

6. **Producer-Consumer Asynchronous Trainer (`AsyncGRPOTrainer`):**
   - Implement `generate_group`, `rollout_worker`, `collect_fresh_batch`, `update`, `evaluate_now`, and `train` against `serve_number_search_async.py` (separate training and sampling GPUs).
   - **Atomic version capture:** Each worker captures a single `(policy, version)` pair before generating a group so policy updates mid-episode do not corrupt the group's version tag.
   - **Bounded backpressure & learner-side staleness filtering:** Use `asyncio.Queue` backpressure (`await queue.put(...)` / `await queue.get(...)`, never polling `full()`/`empty()`); the learner checks staleness on consumption and drops groups older than `train.max_staleness` versions, logging `summary/train_steps`, `summary/groups_consumed`, and `summary/groups_dropped_stale`.
   - **Non-blocking evaluation & clean cancellation:** Launch evaluations as background tasks on captured `(policy, version)` pairs overlapping with training; on completion or failure, cancel and await all workers and propagate the original exception cleanly without hanging.
   - Run `p3_number_search_async.yaml` (8 groups of 8 rollouts/step, 50 steps, 8 rollout workers, `max_staleness: 2`) and compare wall-clock speedup and early/middle/late transcripts against `p2b`.

### Part 4: Controlled Ablations on Number Search

7. **Three Required Studies (exact shipped YAML configs):**
   - **4.1 Group Size:** Run `p41_number_search_grpo_g2.yaml` ($G=2$, GRPO) on the Part 2 server and compare with `p2a` ($G=1$, REINFORCE; degenerate fraction reported as N/A since REINFORCE has no group baseline) and `p2b` ($G=8$, GRPO) via `eval/success_rate` and `train/frac_degenerate_groups`.
   - **4.2 Synchronous vs. Asynchronous:** Compare `p2b` vs. `p3` on wall-clock step time, final `eval/success_rate`, importance-weight statistics, and `summary/groups_dropped_stale`.
   - **4.3 Importance Weighting under Higher Staleness:** Run `p43_number_search_async_stale4_iw.yaml` (`ppo`) vs. `p43_number_search_async_stale4_noiw.yaml` (`cross_entropy`, ignoring $\rho_j$) at `max_staleness: 4` on the Part 3 async server.

### Part 5: TextCraft-Synth Hero Run, Evaluation & Hugging Face Export

8. **End-to-End TextCraft-Synth Training & Release:**
   - Run `p5_textcraft_grpo.yaml` on `serve_textcraft.py` (50 steps, 16 groups of 8 rollouts/step, 32 rollout workers, `max_staleness: 4`, `enable_thinking: true`, eval every 10 steps).
   - Download the final sampler adapter (`final_sampler_path` in `runs/p5_textcraft_grpo.checkpoints.json`) from Modal volume `scottyrl-textcraft-state`, deploy standalone vLLM via `serve_evaluation.py`, and evaluate both the fine-tuned adapter (`--model a3`) and base `Qwen/Qwen3.5-4B` with `--k 4` (`success_rate` and `pass@4`) on both medium (`data/textcraft_val.jsonl` via config) and hard (`data/textcraft_val_hard.jsonl`) validation splits.
   - Export the final LoRA adapter to a public Hugging Face repo `<hf-username>/scottyrl-a3-p5_textcraft_grpo` using `scripts/export_checkpoint.py --run p5_textcraft_grpo` (which records `hf_model_id` in the checkpoints file for grading).

---

## Evaluation & Grading Criteria

### Test Suites, Diagnostics & Packaging Contract
- **Offline Unit & Contract Tests (`uv run pytest`):** 25 public tests (`test_envs.py`, `test_interfaces.py`, `test_contracts.py`, including `MockPolicy`, `ThinkStrippingPolicy`, and `test_async_*` concurrency tests) run entirely offline without a GPU; starter code passes 12/25 until student stubs are implemented. Hidden grading tests call the six student files directly after restoring all given files.
- **Required Standard Diagnostic Plots (Parts 2, 3, 4.1–4.3, and 5):** Every experimental section in `report.pdf` must plot vs. training step:
  - *Reward quality:* `train/success_rate`, `eval/success_rate`, and every logged `train/pass@*` and `eval/pass@*` (labeled with exact keys since train/eval $k$ differ).
  - *Optimization:* `train/grad_norm`.
  - *Policy drift:* `train/importance_weight_mean`, `train/importance_weight_max`, and `train/importance_weight_std` (with Part 3 also discussing min/max/std tails).
  - *Data health:* `train/frac_degenerate_groups` and `train/entropy_proxy`.
- **Timing & Sanity Diagnostics:** Given code logs `train/step_time_s`, `train/update_time_s`, `train/learner_wait_s`, `train/learner_wait_frac`, `train/rollout_time_s`, and `train/episode_time_mean_s`, and prints `[sanity]` warnings (`scottyrl/metrics.py`) on collapsed entropy, off-unit importance weights, gradient spikes, or near-total group degeneracy.
- **Submission Gatekeeper (`uv run python scripts/package_submission.py`):** Validates all **7 required runs** in `configs/required_runs.yaml` (`p2a`, `p2b`, `p3`, `p41`, `p43_*_iw`, `p43_*_noiw`, `p5`) using exact unaltered `run_name`s, checks `hf_model_id` for Part 5, requires `report.pdf` and ungraded `AI_USAGE.md` at repo root, and writes `submission.zip` (six source files, configs, JSONL logs, trajectory transcripts, checkpoint files, manifest, report, and `AI_USAGE.md`).

### 100-Point Grading Breakdown

| Part | Scope | Points |
| :---: | :--- | :---: |
| **1** | Data pipeline (`advantages.py`, `datagen.py`) | 20 |
| **2** | Synchronous REINFORCE & GRPO (`common.py`, `tinker_adapter.py`, `sync.py`, `p2a`/`p2b` runs & report) | 25 |
| **3** | Asynchronous GRPO (`async_grpo.py`, `p3` run, speedup, tail weights, transcript behavior analysis) | 25 |
| **4** | Controlled ablations on Number Search (4.1 group size, 4.2 sync vs. async, 4.3 IW under staleness 4) | 20 |
| **5** | TextCraft-Synth hero run, medium/hard `success_rate` & `pass@4` table vs. base model, HF adapter export | 10 |
| | **Total** | **100** |

---

## Reusable Patterns for a Data Science Agent

1. **Token-Space Sequence Extension with Fallback Splitting:** Keeping multi-turn agent prompts in token space allows stitching an entire episode into one training sequence when prefixes match—cutting redundant prefix compute—while gracefully splitting into separate sequences whenever history rewriting (like stripping `<think>` blocks or unexpected EOS tokens) breaks prefix continuity.
2. **Strict Next-Token Masking & On-Policy $\rho \approx 1$ Alignment Canary:** Masking loss strictly to policy-generated tokens at `L - 1 : L - 1 + c` (excluding tool/environment outputs) and checking that `train/importance_weight_mean` stays near `1.0` on synchronous runs provides an immediate automated canary for subtle token-alignment or logprob-indexing bugs before spending GPU budget.
3. **Decoupled Backend Abstraction (Tinker API) + Local Offline Contract Suite:** Isolating distributed GPU updates behind a narrow service contract (`forward_backward`, `optim_step`, `sample`) enables testing the entire trajectory pipeline, advantage math, and async concurrency locally with `MockPolicy` and synthetic rollouts before touching billable cloud GPUs.
4. **Bounded-Queue Async Producer-Consumer with Atomic Version Pinning:** Capturing `(policy, version)` atomically per rollout group, enforcing backpressure natively via `asyncio.Queue`, filtering stale groups on the learner side with `max_staleness`, and applying PPO importance-ratio clipping eliminates learner/worker idle bubbles without destabilizing policy updates.
5. **Cheap-Environment Debugging Before Hero Runs + Short-Probe Gate:** Running a 10-step throwaway probe (`--set train.num_steps=10 --set train.run_name=probe_*`) and full ablations on a fast, cheap environment (Number Search, ~\$10) to verify transcripts, step-0 baselines, `[sanity]` warnings, and importance-weight tails before launching an expensive long-horizon CoT run (TextCraft-Synth, ~\$100) avoids burning budget on silent wiring errors.
6. **Crash-Safe Atomic Resumability & Run-Name Protection:** Refusing to overwrite existing `run_name` outputs, checkpointing weights + optimizer state every `resume_save_every` steps, truncating post-checkpoint log/transcript tail entries upon `--set train.resume=true`, and suffixing snapshot names (`_r1`, `_r2`) guarantees duplicate-free logs and seamless recovery across multi-hour cloud jobs.
7. **Always-On Telemetry Beyond Scalar Reward:** Pairing reward curves (`success_rate`, `pass@k`) with degenerate-group fraction, entropy proxy, gradient norm, full importance-weight distribution (mean/min/max/std), and learner wait-time breakdowns exposes silent RL failure modes (advantage collapse, heavy-tailed off-policy drift, sampling bottlenecks) long before final evaluation completes.

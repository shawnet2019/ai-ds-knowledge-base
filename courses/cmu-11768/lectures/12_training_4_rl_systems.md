---
course_id: "cmu-11768"
item_id: "L12"
title: "Training 4: RL Systems"
date: "Thu, Oct 1"
video_url: "https://www.youtube.com/watch?v=dwR6NP9nI-8&list=PLSN0qpDfUvTM&index=12"
slides_url: "https://www.cmu-agents.com/slides/lecture-12-rl-systems.pdf"
tags: [rl-systems, distributed-training, inference-optimization, async-rl, token-in-token-out, multi-lora]
---

# L12: Training 4: RL Systems

## Executive Summary
While policy-gradient updates look deceptively simple in vanilla PyTorch, production LLM RL frameworks split execution into two specialized, decoupled engines—an **inference engine** (sequential, decode-heavy, KV-cache bound, no autograd) and a **trainer engine** (parallel prefill-style, activation-heavy, autograd enabled)—bridged by weight synchronization and trajectory transport. Scaling agentic RL introduces systems pitfalls that never appear in single-turn reasoning RL: breaking prefix continuity via context compaction or reasoning-stripping chat templates, silent off-policy drift from string re-tokenization or MoE router mismatches, straggler-induced GPU bubbles, and multi-terabyte weight broadcasts. Modern RL stacks solve these with Token-In-Token-Out (TITO) transport, Rollout Routing Replay (R3), delta weight sync, prefix-tree training, asynchronous in-flight weight updates, harness-agnostic proxy layers, and microservice/multi-LoRA training architectures.

## Core Concepts, Diagrams & Architecture

### 1. Core Primitives & Why RL Splits Into Two Engines
An agentic LLM RL framework implements the policy-gradient update across both model compute and live environment interaction [00:41](https://youtu.be/dwR6NP9nI-8?t=41), [02:18](https://youtu.be/dwR6NP9nI-8?t=138) [Slides 3, 5]:

$$
\theta \leftarrow \theta + \sum_{t} \bigl(R(\tau) - b(h_t)\bigr)\, \nabla_\theta \log \pi_\theta(a_t \mid h_t)
$$

* **Environment & Harness Operations:** `env.state / env.step + agent harness` drive multi-turn action execution and observation collection ($h_t, a_t$), while `env.verify` produces rollout rewards $R(\tau)$ [02:20](https://youtu.be/dwR6NP9nI-8?t=140) [Slide 3].
* **Why Not Vanilla PyTorch?** Although the math maps superficially to `model.forward()`, `model.backward()`, and `optimizer.step()` [03:11](https://youtu.be/dwR6NP9nI-8?t=191) [Slide 4], RL frameworks deliberately perform the forward pass **twice** across two separate engines because rollout generation (`sample`) and gradient computation (`forward_backward`) have opposite hardware profiles [04:43](https://youtu.be/dwR6NP9nI-8?t=283) [Slides 5–6]:

| Dimension | Inference Engine (`sample`) | Trainer Engine (`forward_backward`, `optim_step`) |
| :--- | :--- | :--- |
| **Representative Engines** | vLLM, SGLang [05:14](https://youtu.be/dwR6NP9nI-8?t=314) | Megatron *(larger scale)*, FSDP2 [05:24](https://youtu.be/dwR6NP9nI-8?t=324), [35:58](https://youtu.be/dwR6NP9nI-8?t=2158) |
| **Compute Pattern** | Decode-heavy, sequential token-by-token [05:45](https://youtu.be/dwR6NP9nI-8?t=345) | Prefill-style, parallel over entire trajectory [05:58](https://youtu.be/dwR6NP9nI-8?t=358) |
| **Autograd / Memory Focus** | **No grad**; frees VRAM for large KV caches [06:22](https://youtu.be/dwR6NP9nI-8?t=382) | **Autograd**; retains activations and compute graph [06:41](https://youtu.be/dwR6NP9nI-8?t=401) |
| **Core Optimizations** | KV caching, Radix/Prefix caching, continuous batching, speculative decoding/MTP, sharding (PP, CP, TP, EP) [Slide 6] | Activation checkpointing, prefix sharing, batch sample packing, sharding (PP, CP, EP, etc.) [Slide 6] |

#### Five-Stage RL Training Step [08:47](https://youtu.be/dwR6NP9nI-8?t=527) [Slides 7–8]

```
+-----------------------+    +---------------------+    +----------------------+
| 1. sample             |    | 2. verify           |    | 3. forward           |
| Inference + Env       |--->| Environment         |--->| Trainer              |
| Rollout trajectories  |    | Rewards from tests, |    | Recompute logprobs   |
| while executing tools |    | verifiers, outcomes |    | in parallel w/ grad  |
+-----------------------+    +---------------------+    +----------------------+
            ^                                                       |
            | Repeat with updated weights                           v
+-----------------------+                               +----------------------+
| 5. optim_step + sync  |                               | 4. backward          |
| Update weights, send  |<------------------------------| Trainer              |
| to inference, reshard |                               | Compute gradients    |
+-----------------------+                               +----------------------+
```

* **Numerical Off-Policy Drift:** Because inference and trainer engines use different kernels and parallel layouts, their forward passes produce slightly different log-probabilities even for identical weights—effectively placing updates slightly **off-policy** and requiring importance-sampling corrections [08:01](https://youtu.be/dwR6NP9nI-8?t=481). Higher-level RL frameworks (e.g., veRL, PrimeRL, Slime, Miles, SkyRL) compose these backend engines and expose model-specific training recipes [36:11](https://youtu.be/dwR6NP9nI-8?t=2171), [37:12](https://youtu.be/dwR6NP9nI-8?t=2232).

### 2. Inference Engine Optimizations
1. **KV Caching & Memory Budget:** At decode step $t_7$, the model computes $q, k, v$ only for the new token, attends over cached $k, v$ for $t_1 \dots t_6$, and appends its entry—trading recomputation for substantial VRAM [10:34](https://youtu.be/dwR6NP9nI-8?t=634) [Slide 9]:
   * **Llama-3-8B (bf16) Footprint:** **$128\text{ KB}$ per token**; a single $32\text{k}$-token trace consumes **$\approx 4\text{ GB}$**, and **64 concurrent $32\text{k}$ traces consume $\approx 256\text{ GB}$** [11:12](https://youtu.be/dwR6NP9nI-8?t=672) [Slide 9]. Keeping trainer activations in the same process would severely starve KV-cache capacity [11:43](https://youtu.be/dwR6NP9nI-8?t=703).
2. **Radix / Prefix Caching Across Requests:** Agentic RL creates massive cross-request prefix overlap because every turn is a separate LLM call and GRPO groups share identical prompts (`System prompt + tools -> Task Prompt A -> {rollout 1, rollout 2, rollout 3}`, and multi-turn histories `Task Prompt B -> rollout 1 step 1 -> step 2`) [12:13](https://youtu.be/dwR6NP9nI-8?t=733) [Slide 10]. Implemented via **SGLang RadixAttention** and **vLLM Automatic Prefix Caching** [13:31](https://youtu.be/dwR6NP9nI-8?t=811) [Slide 10].
3. **Continuous Batching, Chunked Prefill & Disaggregated Inference:** Static batching leaves GPU slots idle waiting for the longest request (`B`) [14:01](https://youtu.be/dwR6NP9nI-8?t=841) [Slide 11]. **Continuous batching** (Orca iteration-level scheduling; Yu et al., 2022) schedules at 1-decode-step granularity so finished slots are refilled immediately [14:30](https://youtu.be/dwR6NP9nI-8?t=870) [Slide 11]:

```
STATIC BATCHING (wait for B)        CONTINUOUS BATCHING (refill per step)
Slot 1: [  A  ][...... idle ......] Slot 1: [  A  ][    E    ][   H   ]
Slot 2: [           B             ] Slot 2: [            B            ]
Slot 3: [     C     ][... idle ...] Slot 3: [     C     ][     F      ]
Slot 4: [ D ][....... idle .......] Slot 4: [ D ][     G     ][   I   ]
```

   * **Chunked Prefill:** Breaks long prompts into chunks interleaved with decode steps so prefill does not cause decode latency spikes [15:51](https://youtu.be/dwR6NP9nI-8?t=951) [Slide 11].
   * **Disaggregated Prefill / Decode:** Assigns dedicated GPU pools to prefill vs. decode (communicating KV caches between pools [20:37](https://youtu.be/dwR6NP9nI-8?t=1237)), especially valuable on **heterogeneous hardware**—e.g., high-throughput prefill GPUs (Blackwell/Rubin) paired with decode-optimized accelerators (Groq LPUs) [19:44](https://youtu.be/dwR6NP9nI-8?t=1184) [Slide 11].
4. **Speculative Decoding (Leviathan et al., 2023):** A cheap drafter (MTP head or small draft model) proposes $k$ tokens (e.g., $k = 4$: $t_1, t_2, t_3, t_4$); the target policy verifies all $k$ in **one parallel pass**, using rejection sampling to preserve the exact policy distribution (accepting $t_1, t_2$, resampling $t_3'$) [17:20](https://youtu.be/dwR6NP9nI-8?t=1040) [Slide 12].
   * **RL-Specific Catch:** Because policy weights shift every step, a frozen drafter's acceptance rate decays; train the drafter **online** using an auxiliary SFT or distillation loss [18:36](https://youtu.be/dwR6NP9nI-8?t=1116) [Slide 12].

### 3. Trainer Optimizations, Parallelism & Train–Inference Interactions
* **Activation Checkpointing:** Stores only each layer's input during the forward pass and recomputes internals one layer at a time during backward (`recompute -> use -> free`) [21:52](https://youtu.be/dwR6NP9nI-8?t=1312) [Slide 13]. Reduces activation memory from all layers to one input per layer plus one active layer, adding **$\approx +33\%$ compute** ($\sim 1$ extra forward pass) for full recomputation (Chen et al., 2016) or far less for **selective recomputation** (e.g., attention only; Korthikanti et al., 2022) [22:13](https://youtu.be/dwR6NP9nI-8?t=1333) [Slide 13].
* **Trainer Prefix Sharing:** The training-side counterpart to inference prefix caching—computes shared prompts/histories once forward and backward using a **tree attention mask** (blocking cross-branch attention), preserving standalone position IDs and accumulating branch gradients into the shared prefix `P` [22:43](https://youtu.be/dwR6NP9nI-8?t=1363) [Slide 14]:

| System / Method | Mechanism | Measured Compression & Speedup [Slide 14] |
| :--- | :--- | :--- |
| **Snowflake ZoRRo** *(Arctic RL, 2026)* | Deduplicates repeated prompt tokens across GRPO groups [23:17](https://youtu.be/dwR6NP9nI-8?t=1397) | **$80\%$–$95\%$** of long-prompt GRPO tokens are duplicates; up to **$6\times$ faster actor updates** |
| **AReaL-DTA** *(Dynamic Tree Attention, Zhang et al., ICML 2026)* | Builds a prefix tree and runs **DFS** (forward + backward down one root-to-leaf path, popping activations before sibling branches) so peak memory stays bounded to one path [23:36](https://youtu.be/dwR6NP9nI-8?t=1416) | Multi-turn $\tau^2$-bench rollouts compress **$9.43\times$**; up to **$8.31\times$ speedup** vs. dense training |

* **Parallelism & Sharding Axes (Both Training & Inference) [24:55](https://youtu.be/dwR6NP9nI-8?t=1495), [29:08](https://youtu.be/dwR6NP9nI-8?t=1748) [Slide 15]:**

| Parallelism Type | Partitioning Unit | Communication Pattern & Practical Rule |
| :--- | :--- | :--- |
| **Data Parallelism (DP)** | Splits global batch into VRAM-budgeted microbatches (e.g., 40k-token bins) across full model replicas [25:21](https://youtu.be/dwR6NP9nI-8?t=1521) | Gradient sync across replicas; **rule of thumb: maximize DP** once the model fits [28:40](https://youtu.be/dwR6NP9nI-8?t=1720) |
| **Pipeline Parallelism (PP)** | Splits consecutive model layers (e.g., layers 0–8, 9–17) into stages across ranks [26:21](https://youtu.be/dwR6NP9nI-8?t=1581) | Point-to-point activation/gradient handoffs across microbatch stages |
| **Expert Parallelism (EP)** | Places different MoE experts onto separate GPU ranks [26:56](https://youtu.be/dwR6NP9nI-8?t=1616) | Router dispatches tokens to expert-hosting GPUs |
| **Tensor Parallelism (TP)** | Splits intra-layer dense weights ($W = [W_1, \dots, W_4]$ and $V$) across GPUs [27:30](https://youtu.be/dwR6NP9nI-8?t=1650) | Heavy AllReduce sync; keep **within a single node** with fast interconnects [27:47](https://youtu.be/dwR6NP9nI-8?t=1667) |
| **Context Parallelism (CP)** | Splits long sequence across GPUs; each GPU keeps its own $Q$ [27:56](https://youtu.be/dwR6NP9nI-8?t=1676) | **KV blocks rotate** around GPU ring (`GPU 0 -> 1 -> 2 -> 3 -> 0`) [28:19](https://youtu.be/dwR6NP9nI-8?t=1699) [Slide 15] |

* **Delta Weight Sync (PULSE; Mihai & Belilovsky, 2026):** Broadcasting full weights of a **$1\text{T}$-parameter** bf16 model transfers **$\sim 2\text{ TB}$** per step [29:31](https://youtu.be/dwR6NP9nI-8?t=1771) [Slide 16]. Because outcome-reward RL updates are sparse and bf16 has only a 7-bit mantissa, **$\sim 99\%$ of parameters are bit-for-bit unchanged** between consecutive steps [29:57](https://youtu.be/dwR6NP9nI-8?t=1797), [31:00](https://youtu.be/dwR6NP9nI-8?t=1860) [Slide 16]. Syncing only the delta reduces transfer to **$\sim 20\text{–}30\text{ GB}$**, making cross-cluster sync via object storage (e.g., S3) viable [30:18](https://youtu.be/dwR6NP9nI-8?t=1818). Parameters must still be **re-sharded** to match the inference engine's parallelism layout [30:45](https://youtu.be/dwR6NP9nI-8?t=1845) [Slide 16].
* **MoE Rollout Routing Replay (R3; Ma et al., 2025):** Tiny numerical differences or router ties between inference and training engines can route the same token to **different MoE experts**, silently pushing updates off-policy [33:06](https://youtu.be/dwR6NP9nI-8?t=1986) [Slide 17]. **R3** records expert selections (e.g., `select(1, 4)`) during inference rollouts and passes them to the trainer, which overrides its own router and replays those exact selections during old-policy and update-policy forward passes—dramatically improving MoE RL stability [33:49](https://youtu.be/dwR6NP9nI-8?t=2029) [Slide 17].

### 4. Agentic RL: "The Sharp Bits"
Real multi-turn agent training introduces subtle systems invariants absent from single-turn RL:

#### Sequence Extension & Context Compaction [38:01](https://youtu.be/dwR6NP9nI-8?t=2281) [Slides 19–20]
Compare **Harness A** (append every turn to existing history) vs. **Harness B** (compact every two observations, replacing $A_1 O_1 A_2 O_2$ with summary $S$):

| Harness | Training Batch Structure (`T` = Task, `A_i` = Action, `O_i` = Observation, `S` = Summary) | Efficiency Impact [Slide 20] |
| :--- | :--- | :--- |
| **Harness A** *(Append-only)* | **1 concatenated datapoint:** `T A1 O1 A2 O2 A3 O3 A4 O4` (loss mask `0, 1, 0, 1, 0, 1, 0, 1, 0`; trajectory advantage $\hat{A}$ broadcast to every action token) | **Higher training efficiency:** `Task` and all prior turns are computed once [39:48](https://youtu.be/dwR6NP9nI-8?t=2388) |
| **Harness B** *(Periodic compaction)* | **2 separate datapoints:** `[T A1 O1 A2 O2]` and `[T S A3 O3 A4 O4]` (compaction breaks prefix contiguity) | **Redundant compute:** `Task` (mask `0`, zero direct loss) must be prefilled twice unless rescued by prefix-tree training (AReaL-DTA) [40:19](https://youtu.be/dwR6NP9nI-8?t=2419) |

* **Rule of Thumb:** *"Preserve exact prefixes and concatenate for as long as practical."* [Slide 20]. Only compact when sequence lengths exceed memory/context limits [39:37](https://youtu.be/dwR6NP9nI-8?t=2377).
* **Chat Template Quirks & Renderers:** Default chat templates on models like **Qwen 3 / Qwen 3.5** strip past `<think>` reasoning tokens whenever a new user or harness turn arrives—breaking sequence extension between Turn 1 (`task -> turn 1 thinking + turn 1 tool call`) and Turn 2 (`task + turn 1 tool call + harness output -> ...`) [41:14](https://youtu.be/dwR6NP9nI-8?t=2474) [Slide 21]. RL frameworks such as **Tinker** and **PrimeRL** ship custom chat templates (**"renderers"**) with flags to preserve reasoning across turns [42:32](https://youtu.be/dwR6NP9nI-8?t=2552) [Slide 22].
* **Token-In, Token-Out (TITO):** Always store and transport rollouts from inference to trainer as **exact token IDs**, never as strings [44:55](https://youtu.be/dwR6NP9nI-8?t=2695) [Slides 23–24]:
  1. Small string-space formatting shifts (e.g., chat-template whitespace) yield different tokenizations between inference and training [45:17](https://youtu.be/dwR6NP9nI-8?t=2717) [Slide 24].
  2. **Tokenization is one-to-one, but detokenization is many-to-one:** `"Hello"` tokenizes canonically to `Hello (4)`, yet rollout sampling can emit `[H (1), ello (5)]`, `[He (2), llo (6)]`, or `[Hel (3), lo (7)]`. Passing strings and re-tokenizing silently swaps `[1, 5]` for `[4]`, causing off-policy loss spikes [45:53](https://youtu.be/dwR6NP9nI-8?t=2753) [Slide 24].
* **Async RL GPU Splitting & In-Flight Weight Updates (Pipeline RL, AReaL):** Synchronous RL co-locates trainer and inference on the same GPUs (sleeping one while running the other), idling heavily on long stragglers [48:51](https://youtu.be/dwR6NP9nI-8?t=2931) [Slide 25]. Async RL splits GPUs between always-active trainer and inference pools—typically allocating more GPUs to rollout-bound inference (e.g., a **3:1 ratio**, such as 6 inference nodes to 2 trainer nodes) [49:16](https://youtu.be/dwR6NP9nI-8?t=2956) [Slide 25].
  * Supporting mid-rollout weight updates requires continuous batching plus inference-engine pause primitives—e.g., **SGLang**'s `POST /pause_generation` and `POST /continue_generation` with three modes [50:19](https://youtu.be/dwR6NP9nI-8?t=3019) [Slide 26]:
    * `abort` *(default)*: Immediately returns waiting and running requests to the caller.
    * `retract`: Pauses the engine, moves running requests back to the waiting queue, and **flushes stale KV caches** so prefixes are recomputed cleanly under the newly loaded weights [50:55](https://youtu.be/dwR6NP9nI-8?t=3055).
    * `in_place`: Pauses without changing request states; relies on existing KV caches (`flush_cache` fails).
* **Complex Harnesses (Sub-Agents & Recursion):** Harnesses using recursive sub-agent delegation (e.g., **Recursive Agent Optimization (RAO, 2026)**; **Recursive Language Models (RLM, 2025)**) and compaction complicate batching—requiring a choice between treating the full delegation tree as one rollout vs. splitting sub-agent traces into separate batch datapoints [51:29](https://youtu.be/dwR6NP9nI-8?t=3089) [Slide 27].

### 5. System Design Choices: Proxies, Microservices, Online RL & Multi-LoRA
* **Harness-Agnostic Proxy Pattern (Agent Lightning):** Writing custom rollout glue for every harness (Codex, Claude Code, OpenHands, Pi, Hermes, Prime Agent) is an anti-pattern [53:14](https://youtu.be/dwR6NP9nI-8?t=3194) [Slide 29]. Instead, embed a **Middleman / Proxy** inside the Inference Service that emulates standard endpoints (`Chat Completions API`, `Responses API`, `Anthropic API`), forwards to the Inference Engine, and transparently logs tokens, logprobs, and R3 routing traces into a **Rollout Store** for the Trainer—enabling **0 code changes** per new harness [53:43](https://youtu.be/dwR6NP9nI-8?t=3223) [Slide 29]:

```
+-----------+  Responses API      +-------------------------------------------+
|    Pi     |-------------------->|             Inference Service             |
+-----------+                     |  +-----------+       +-----------------+  |     +---------+
                                  |  | Middleman |<----->| Inference Engine|  |     | Trainer |
+-----------+  Chat Completions   |  +-----+-----+       +-----------------+  |     +---------+
| OpenHands |-------------------->|        |                                  |          ^
+-----------+                     |        v                                  |          |
                                  |  +-----------------------------+          |          |
                                  |  | Rollout Store (logprobs, R3)|----------+----------+
                                  |  +-----------------------------+          |
                                  +-------------------------------------------+
```

* **SPMD vs. Everything-as-a-Service w/ Single Controller [55:19](https://youtu.be/dwR6NP9nI-8?t=3319)–[61:57](https://youtu.be/dwR6NP9nI-8?t=3717) [Slides 30–38]:**
  * **SPMD (e.g., AReaL `< 1.0`):** Every GPU runs the same Python program and branches by `dist.get_rank()` (`if rank < 4:` FSDP training group vs. `else:` TP/CP inference group) [55:21](https://youtu.be/dwR6NP9nI-8?t=3321) [Slide 30]. Simple direct control, but rigid for scaling and multi-team maintenance [56:30](https://youtu.be/dwR6NP9nI-8?t=3390).
  * **Everything-as-a-Service w/ Single Controller:** A lightweight **CPU Orchestrator** coordinates decoupled microservices via standard protocols (`MCP` between Agent & Env/Reward, `ACP` for Agent Service, `Open Reward Standard (ORS)` for hosted/self-hosted Env/Reward, `Tinker training API` for Trainer Service, `Chat Completions / Responses API` for Inference Service, and `SGLang / vLLM API` for Weight Sync Service) [56:58](https://youtu.be/dwR6NP9nI-8?t=3418) [Slides 31–33]:
    * *Separation of Concerns & Modularity:* Teams update specialized engines independently; researchers prototype algorithms in a dependency-light CPU loop and swap backends (e.g., Tinker, Miles, SkyRL all implementing the Tinker API; vLLM vs. SGLang) seamlessly [57:55](https://youtu.be/dwR6NP9nI-8?t=3475), [58:58](https://youtu.be/dwR6NP9nI-8?t=3538) [Slides 32–33].
    * *Elastic & Heterogeneous Multi-Cluster Scaling:* An Inference Service Controller dynamically pools heterogeneous clusters—e.g., **`8xH100` (NVIDIA)** alongside **`4xMI350` (AMD)**—as demonstrated in CMU's **AstraFlow** (*Rollout-as-a-Service*: elastic, heterogeneous, cross-region rollout workers feeding Data Acquisition, Trainer Pool, and Weight Manager) [59:32](https://youtu.be/dwR6NP9nI-8?t=3572), [60:24](https://youtu.be/dwR6NP9nI-8?t=3624) [Slides 34–37].
    * *Multi-Policy Training:* Easily trains heterogeneous multi-agent models simultaneously by routing different policies to separate trainer/inference services [61:12](https://youtu.be/dwR6NP9nI-8?t=3672) [Slide 38].
* **Online RL After Deployment:** Service decoupling lets deployed agents stream real user trajectories continuously into RL training—e.g., **AReaL 2.0 Online RL** (Agent Service calling `Inference Gateway -> Router -> Data Proxies -> Inf. Workers -> Trajectory Storage -> Training Controller -> Train Workers -> weight sync`) and production systems at **Cursor** (**Cursor Tab** and **Composer**, shipping a fresh user-trained checkpoint **every 5 hours**) [62:02](https://youtu.be/dwR6NP9nI-8?t=3722), [62:56](https://youtu.be/dwR6NP9nI-8?t=3776) [Slide 39].
* **Multi-Tenant, Multi-LoRA Training & Tinker API:** Hosted RL services multiplex many concurrent user runs onto shared GPUs by assigning each run its own LoRA adapter and running **Grouped-GEMM / SGMV** kernels (Punica, 2023; SkyRL + Trajectory Labs, 2026) [63:43](https://youtu.be/dwR6NP9nI-8?t=3823) [Slide 40].
  * *Throughput vs. Latency Trade-off (`8x GSM8K, Qwen3-4B` [Slide 40]):* **8 concurrent Multi-LoRA runs** complete in $\approx 90\text{ min}$ total vs. $\approx 250\text{ min}$ projected for 8 serial runs—greatly increasing aggregate **throughput**, though each individual run has higher end-to-end wall-clock latency ($\approx 60\text{–}90\text{ min}$ vs. $\approx 30\text{ min}$ serial) [64:10](https://youtu.be/dwR6NP9nI-8?t=3850) [Slide 40].
  * **Tinker API (Thinking Machines):** Exposes a *Training client* per run and *Sampling client* per LoRA checkpoint over four minimal primitives (`forward_backward`, `optim_step`, `sample`, `save_state`), now supported by both hosted Tinker and open-source self-hosted stacks (SkyRL, Miles) [64:48](https://youtu.be/dwR6NP9nI-8?t=3888), [66:00](https://youtu.be/dwR6NP9nI-8?t=3960) [Slide 41].

### 6. RL Systems Observability & Debugging Metrics [Slide 43]

| Metric | What It Tells You | Warning Sign |
| :--- | :--- | :--- |
| **`Reward / pass@1`** | Whether the policy is improving on training tasks | Flat for many steps, or rising while held-out evals fall (reward hacking) |
| **`pass@k`** | Coverage: can any of $k$ samples solve the task? | Falls while `pass@1` rises (policy diversity collapsing) |
| **`Entropy`** | How much the policy still explores | Sudden collapse toward $0$, or a sharp jump (degenerate text) |
| **`importance_weight_max`** | Worst token ratio ($\pi_{\text{train}} / \pi_{\text{rollout}}$) | Spikes signal engine/tokenization mismatch or stale data; a few tokens dominate the update |
| **`Grad norm`** | Size of each update before clipping | Spikes ahead of divergence; steady upward drift |
| **`Average staleness`** | How many weight versions old rollout data is | Creeping up means inference rollouts cannot keep pace with training |
| **`Trainer MFU`** | How efficiently trainer GPUs are utilized | Drops from padding, load imbalance, or tiny microbatches |
| **`Timing: rollout, update, stall, total`** | Where wall-clock step time is spent | $\text{Stall} \gt 0$ indicates trainer GPUs are idling waiting for rollouts |

## Data Science & Engineering Takeaways
* **When to use these RL systems patterns:**
  * Always decouple **inference (vLLM/SGLang)** from **training (Megatron/FSDP2)** for LLM RL, with **Radix/Prefix caching** and **continuous batching + chunked prefill** enabled on inference and **activation checkpointing + prefix sharing (ZoRRo / AReaL-DTA)** enabled on training [05:14](https://youtu.be/dwR6NP9nI-8?t=314), [13:20](https://youtu.be/dwR6NP9nI-8?t=800), [23:13](https://youtu.be/dwR6NP9nI-8?t=1393) [Slides 6, 10–14].
  * Use **Async RL** with dedicated inference-heavy GPU ratios (e.g., **3:1** inference-to-trainer) and `retract`-mode in-flight weight updates when multi-turn rollouts exhibit high length variance [49:36](https://youtu.be/dwR6NP9nI-8?t=2976), [50:55](https://youtu.be/dwR6NP9nI-8?t=3055) [Slides 25–26].
  * Enable **Rollout Routing Replay (R3)** for every MoE RL run [34:21](https://youtu.be/dwR6NP9nI-8?t=2061) [Slide 17], **Delta Weight Sync** for very large models or cross-cluster setups [30:18](https://youtu.be/dwR6NP9nI-8?t=1818) [Slide 16], and **TITO** token-ID transport unconditionally [46:56](https://youtu.be/dwR6NP9nI-8?t=2816) [Slide 24].
  * Target a **harness-agnostic proxy** and **Everything-as-a-Service / Tinker API** architecture when supporting multiple harnesses, heterogeneous clusters (NVIDIA + AMD), multi-policy RL, or hosted-to-self-hosted portability [53:43](https://youtu.be/dwR6NP9nI-8?t=3223), [59:01](https://youtu.be/dwR6NP9nI-8?t=3541) [Slides 29, 31–36, 41].
* **When NOT to use a technique:**
  * Do **not** use **SPMD** once you need elastic scaling, heterogeneous hardware, or independent service upgrades [56:30](https://youtu.be/dwR6NP9nI-8?t=3390) [Slide 30].
  * Do **not** trigger aggressive **context compaction** during RL unless sequence length forces it—breaking prefix continuity multiplies redundant prompt computation [39:37](https://youtu.be/dwR6NP9nI-8?t=2377) [Slides 19–20].
  * Do **not** deploy **speculative decoding** with a frozen drafter in RL—acceptance rates collapse as the policy drifts unless the drafter is trained online [18:36](https://youtu.be/dwR6NP9nI-8?t=1116) [Slide 12].
  * Do **not** run **Tensor Parallelism** across slow inter-node networks when Data/Pipeline/Expert Parallelism suffices [27:47](https://youtu.be/dwR6NP9nI-8?t=1667) [Slide 15], and do not expect **Multi-LoRA concurrency** to lower *single-run* latency (it trades higher per-run wall-clock time for much higher multi-run throughput) [64:28](https://youtu.be/dwR6NP9nI-8?t=3868) [Slide 40].
* **Critical Failure Modes & Gotchas:**
  * *String re-tokenization drift:* Detokenization is many-to-one; passing strings instead of token IDs silently alters tokens and causes loss spikes [45:53](https://youtu.be/dwR6NP9nI-8?t=2753) [Slide 24].
  * *Reasoning-stripping chat templates:* Default templates (e.g., Qwen 3/3.5) drop prior chain-of-thought on new turns, breaking sequence extension and KV/prefix reuse [41:22](https://youtu.be/dwR6NP9nI-8?t=2482) [Slide 21].
  * *Unreplayed MoE routing:* If an MoE RL run stalls with flat rewards, check immediately whether R3 is enabled [34:26](https://youtu.be/dwR6NP9nI-8?t=2066) [Slide 17].
  * *Stale KV caches on in-flight updates:* Using `in_place` instead of `retract` leaves pre-update KV entries active under new weights [50:55](https://youtu.be/dwR6NP9nI-8?t=3055) [Slide 26].
* **Evaluation Criteria:** Monitor all eight diagnostic signals from `[Slide 43]`—specifically verifying `Stall == 0` (no rollout starvation), stable `Average staleness`, bounded `importance_weight_max` (no token/engine mismatch), high `Trainer MFU`, healthy `Entropy`, and aligned `Reward / pass@1` vs. `pass@k` and held-out evals.

## Key Readings & References
* [Apurva Gandhi](https://apga.github.io/) — Guest lecturer (CMU LTI) presenting L12 on RL systems, recursive multi-agent training (RAO), and production RL framework design [00:00](https://youtu.be/dwR6NP9nI-8?t=0), [51:41](https://youtu.be/dwR6NP9nI-8?t=3101) [Slides 1, 27].
* *SGLang RadixAttention, vLLM Automatic Prefix Caching, & SGLang Pause/Continue API* — Inference-engine prefix reuse across GRPO/multi-turn requests and `retract`/`in_place`/`abort` in-flight weight update primitives [13:31](https://youtu.be/dwR6NP9nI-8?t=811), [50:41](https://youtu.be/dwR6NP9nI-8?t=3041) [Slides 10, 26].
* *Orca (Yu et al., 2022) & Speculative Decoding (Leviathan et al., 2023)* — Iteration-level continuous batching and draft-and-verify decoding (with online drafter training for RL) [14:30](https://youtu.be/dwR6NP9nI-8?t=870), [17:20](https://youtu.be/dwR6NP9nI-8?t=1040) [Slides 11–12].
* *Activation Checkpointing (Chen et al., 2016; Korthikanti et al., 2022), ZoRRo (Snowflake Arctic RL, 2026), & AReaL-DTA (Zhang et al., ICML 2026)* — Trainer memory/compute optimizations delivering up to $6\times$ (ZoRRo) and $8.31\times$ (AReaL-DTA) training speedups [22:13](https://youtu.be/dwR6NP9nI-8?t=1333), [23:17](https://youtu.be/dwR6NP9nI-8?t=1397) [Slides 13–14].
* *PULSE Delta Weight Sync (Mihai & Belilovsky, 2026) & Rollout Routing Replay R3 (Ma et al., 2025)* — Compressing $1\text{T}$ bf16 weight syncs via $\sim 99\%$ sparsity and stabilizing MoE RL by replaying rollout routing choices [29:57](https://youtu.be/dwR6NP9nI-8?t=1797), [33:49](https://youtu.be/dwR6NP9nI-8?t=2029) [Slides 16–17].
* *Tinker (Thinking Machines), Miles (No Token Left Behind / TITO), Pipeline RL, AReaL / AReaL 2.0, Agent Lightning, AstraFlow (Zheng et al., 2026), Punica (2023), & SkyRL + Trajectory Labs (2026)* — Core systems references for sequence extension, TITO, harness-agnostic proxies, microservice/heterogeneous RL, online post-deployment RL (Cursor Tab & Composer), and Multi-LoRA multi-tenant training [42:46](https://youtu.be/dwR6NP9nI-8?t=2566), [53:43](https://youtu.be/dwR6NP9nI-8?t=3223), [60:24](https://youtu.be/dwR6NP9nI-8?t=3624), [64:41](https://youtu.be/dwR6NP9nI-8?t=3881) [Slides 19–25, 29–41].

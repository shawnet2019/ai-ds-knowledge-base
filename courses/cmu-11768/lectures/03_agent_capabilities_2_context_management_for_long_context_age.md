---
course_id: "cmu-11768"
item_id: "L03"
title: "Agent Capabilities 2: Context Management for Long-Context Agents"
date: "Tue, Sep 1"
video_url: "https://www.youtube.com/watch?v=AiwCCvFW1uE&list=PLSN0qpDfUvTM&index=3"
slides_url: "https://www.cmu-agents.com/slides/lecture-03-long-context.pdf"
primary_paper_url: "https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Ultra-Technical-Report.pdf"
tags: [long-context, kv-caching, context-compaction, linear-attention, sparse-attention, positional-encoding]
---

# L03: Agent Capabilities 2: Context Management for Long-Context Agents

## Executive Summary
Multi-turn AI agents suffer from linear history growth per step, which causes total token accesses across a trajectory to scale quadratically and rapidly exhausts both model accuracy and serving budgets. Solving this requires coordinating four layers of the stack: sub-quadratic hybrid model architectures (linear attention, Mamba, sparse attention, and KV compression), coherent long-context training with position extension and context parallelism, prefix-preserving KV caching at inference time, and harness-level context compaction. Together, these techniques enable agents to operate coherently over hundreds of thousands to millions of tokens while keeping latency, memory footprint, and API costs bounded.

## Core Concepts, Diagrams & Architecture

### 1. Why Agent Contexts Grow So Fast & Core Challenges
In an agent loop, every turn appends reasoning, tool calls, and tool observations to the prompt; re-processing a linearly growing history across $T$ turns results in $O(T^2)$ total token accesses [01:17](https://youtu.be/AiwCCvFW1uE?t=77). An empirical analysis of 1,500 short, single-task sessions in **OpenHands** found an average of **78,000 tokens per session**, broken down as [02:47](https://youtu.be/AiwCCvFW1uE?t=167), [03:06](https://youtu.be/AiwCCvFW1uE?t=186):
* **37%** Tool results (e.g., reading files) [04:16](https://youtu.be/AiwCCvFW1uE?t=256)
* **23%** System prompt and tool descriptions (~15,000–18,000 tokens for OpenHands; typically 8,000–20,000 tokens for coding agents) [03:10](https://youtu.be/AiwCCvFW1uE?t=190), [03:27](https://youtu.be/AiwCCvFW1uE?t=207)
* **20%** Tool calls [04:07](https://youtu.be/AiwCCvFW1uE?t=247)
* **9%** User messages [03:38](https://youtu.be/AiwCCvFW1uE?t=218)
* **9%** Reasoning traces [03:48](https://youtu.be/AiwCCvFW1uE?t=228)
* **2%** Direct model replies to the user [03:53](https://youtu.be/AiwCCvFW1uE?t=233)

Long-context agents face two fundamental challenges [04:36](https://youtu.be/AiwCCvFW1uE?t=276):
1. **Capacity (Effectiveness):** Whether the model can actually attend to and reason over all evidence in a 256K–1M token window without degrading or forgetting mid-conversation instructions (measured via Needle-in-a-Haystack, **RULER**, and **HELMET**) [12:21](https://youtu.be/AiwCCvFW1uE?t=741), [13:10](https://youtu.be/AiwCCvFW1uE?t=790), [14:06](https://youtu.be/AiwCCvFW1uE?t=846).
2. **Efficiency:** Whether the serving system can afford the compute, memory, and latency—characterized by **Time to First Token (TTFT)** (prefill-bound), **Time Per Output Token (TPOT)** (decode-bound), **Throughput** (completed tokens/requests per wall-clock second), and **Cost** [05:05](https://youtu.be/AiwCCvFW1uE?t=305), [07:11](https://youtu.be/AiwCCvFW1uE?t=431), [08:01](https://youtu.be/AiwCCvFW1uE?t=481), [10:48](https://youtu.be/AiwCCvFW1uE?t=648). Interactive coding CLIs prioritize low TTFT and TPOT, whereas overnight background agents prioritize throughput and cost [09:54](https://youtu.be/AiwCCvFW1uE?t=594).

### 2. Sub-Quadratic & Hybrid Model Architectures
Standard causal self-attention computes pairwise comparisons across all tokens:
$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}} + M\right)V$$
At $n = 10^6$ tokens, this requires $10^{12}$ pairwise comparisons [11:14](https://youtu.be/AiwCCvFW1uE?t=674), [15:29](https://youtu.be/AiwCCvFW1uE?t=929). Modern state-of-the-art open models reduce $O(n^2)$ to $O(nW)$ or $O(n)$ by interleaving **many local/recurrent layers** with **periodic global attention layers** (hybrid architectures) [16:19](https://youtu.be/AiwCCvFW1uE?t=979), [17:14](https://youtu.be/AiwCCvFW1uE?t=1034):

| Model Family | Local / Recurrent Mechanism | Global Mechanism | Local : Global Ratio |
| :--- | :--- | :--- | :--- |
| **Qwen (latest)** | Gated DeltaNet | Sparse retrieval | 3 : 1 [17:31](https://youtu.be/AiwCCvFW1uE?t=1051) |
| **GLM 5.3** | Delta variant (per-element decay) | Sparse attention | 3 : 1 [17:46](https://youtu.be/AiwCCvFW1uE?t=1066), [29:56](https://youtu.be/AiwCCvFW1uE?t=1796) |
| **Kimi K3** | Delta variant (per-element decay) | Dense attention | 3 : 1 [17:58](https://youtu.be/AiwCCvFW1uE?t=1078), [29:56](https://youtu.be/AiwCCvFW1uE?t=1796) |
| **Nemotron (3 Ultra)** | Mamba-2 SSM | Dense attention | 4 : 1 [18:08](https://youtu.be/AiwCCvFW1uE?t=1088) |
| **Sliding-Window Hybrid** | Sliding window attention | Dense attention | 5 : 1 [18:19](https://youtu.be/AiwCCvFW1uE?t=1099) |
| **DeepSeek** | Windowed attention | Content-dependent top-$k$ sparse | Interleaved branches [18:26](https://youtu.be/AiwCCvFW1uE?t=1106), [32:42](https://youtu.be/AiwCCvFW1uE?t=1962) |

* **Sliding Window Attention:** Restricts each chunk (e.g., 512 tokens) to attend only to itself and a fixed number of preceding chunks; stacking layers expands the effective receptive field gradually [19:00](https://youtu.be/AiwCCvFW1uE?t=1140), [19:46](https://youtu.be/AiwCCvFW1uE?t=1186).
* **Linear Attention, DeltaNet & Gated DeltaNet:** Dropping the $\text{softmax}$ allows matrix-multiplication associativity to fold past key-value pairs into a single fixed-size recurrent state matrix $S_t$ updated in $O(1)$ per token ($O(n)$ total), trading away softmax's sharp relative comparisons [20:14](https://youtu.be/AiwCCvFW1uE?t=1214), [22:33](https://youtu.be/AiwCCvFW1uE?t=1353), [23:52](https://youtu.be/AiwCCvFW1uE?t=1432).
  * **DeltaNet** treats $S_{t-1}$ as a key-to-value associative memory, computes the prediction error against $v_t$, and nudges $S$ with a step size $\beta_t$ [25:07](https://youtu.be/AiwCCvFW1uE?t=1507), [26:57](https://youtu.be/AiwCCvFW1uE?t=1617), [27:25](https://youtu.be/AiwCCvFW1uE?t=1645).
  * **Gated DeltaNet** adds a decay factor $\alpha_t$ to forget stale context (generalized to per-element decay in GLM and Kimi so different state components retain short- vs. long-range context) [29:01](https://youtu.be/AiwCCvFW1uE?t=1741), [30:02](https://youtu.be/AiwCCvFW1uE?t=1802).
* **Sparse Attention:** Either attends at fixed strides (e.g., every 512 tokens, cutting quadratic cost by $512\times$ in a single kernel) or performs a two-pass content-dependent lookup—down-projecting queries/keys, selecting the top-$k$ via dot product, and running full attention on those $k$ tokens (DeepSeek) [31:37](https://youtu.be/AiwCCvFW1uE?t=1897), [32:14](https://youtu.be/AiwCCvFW1uE?t=1934), [33:17](https://youtu.be/AiwCCvFW1uE?t=1997).
* **KV Cache Compression:** Reduces per-token GPU memory via **Grouped-Query Attention (GQA)** (sharing fewer KV heads across $H$ query heads, e.g., $4\times$ or $8\times$ reduction), **Multi-Query Attention (MQA)** (1 KV head), or **Multi-Head Latent Attention (MLA)** (down-projecting key/value head dimensions) [34:23](https://youtu.be/AiwCCvFW1uE?t=2063), [35:17](https://youtu.be/AiwCCvFW1uE?t=2117), [35:26](https://youtu.be/AiwCCvFW1uE?t=2126).
* **Hybrid Mamba-Attention Cache Trade-off (from Technical Report):** While KV cache grows linearly with sequence length, a Mamba SSM cache has a **constant** per-sequence footprint [Figure 14, §4.5]. In Nemotron 3 Ultra, the 32-bit Mamba cache (384 MB at batch size 1) is *larger* than an FP8 KV cache up to 64K tokens (16K for 8-bit, 32K for 16-bit), making SSM cache quantization (FP16 with stochastic rounding) critical to avoid DRAM-bandwidth bottlenecks [Figure 14, §4.5].

### 3. Training Long-Context Models & Positional Encodings
* **Positional Encodings (RoPE vs. NoPE & YaRN):**
  * **RoPE** encodes relative token distances via rotations, but fails when extrapolating beyond the pretraining length $L$ because relative distances $>L$ were never seen [38:42](https://youtu.be/AiwCCvFW1uE?t=2322), [43:58](https://youtu.be/AiwCCvFW1uE?t=2638). **Position Interpolation** divides RoPE's base $\theta$ by the extension multiplier $s$, while **YaRN** interpolates different frequencies at different rates to preserve both local precision and long-range attention [44:45](https://youtu.be/AiwCCvFW1uE?t=2685), [45:30](https://youtu.be/AiwCCvFW1uE?t=2730).
  * **NoPE (No Positional Encodings):** In **causal (autoregressive)** transformers, the causal mask itself breaks permutation symmetry starting at layer 1 (token 2 attends to 1 prior token; token 5 attends to 4), and local-decay models like Gated DeltaNet/Mamba already encode order implicitly [40:00](https://youtu.be/AiwCCvFW1uE?t=2400), [41:11](https://youtu.be/AiwCCvFW1uE?t=2471), [42:21](https://youtu.be/AiwCCvFW1uE?t=2541).
* **Curriculum & Data Mixtures:** Coherent 128K+ token documents are scarce on the web [36:32](https://youtu.be/AiwCCvFW1uE?t=2192). Packing unrelated short documents fills the context window for throughput, but does not teach global cross-document coherence [37:10](https://youtu.be/AiwCCvFW1uE?t=2230), [46:39](https://youtu.be/AiwCCvFW1uE?t=2799). Models therefore use multi-stage length scaling (e.g., 8K $\rightarrow$ 64K $\rightarrow$ 256K $\rightarrow$ 1M) on coherent long data: books, full codebases/PRs/issues, linked patents, long agent trajectories, and synthetic long-context QA [47:01](https://youtu.be/AiwCCvFW1uE?t=2821), [48:42](https://youtu.be/AiwCCvFW1uE?t=2922), [49:00](https://youtu.be/AiwCCvFW1uE?t=2940). For example, Nemotron 3 Ultra's 33B-token long-context phase mixes 92% 1M-length iterations with 8% 4K-length iterations (math/code) to preserve short-context accuracy [§2.5].
* **Context Parallelism (CP):** Required above ~32K tokens to shard sequence KV chunks across GPUs [49:27](https://youtu.be/AiwCCvFW1uE?t=2967), [50:44](https://youtu.be/AiwCCvFW1uE?t=3044). Standard/sliding-window attention has mature CP kernels, whereas custom architectures (e.g., Gated DeltaNet) often lack off-the-shelf CP kernels [51:00](https://youtu.be/AiwCCvFW1uE?t=3060), [51:51](https://youtu.be/AiwCCvFW1uE?t=3111).

### 4. Prompt & KV Caching in Serving Systems
```
Turn 1: [System + Tools + User + Output_1] ──▶ Compute & Store in KV Cache
Turn 2: [Cached Prefix (Hit)] + [Tool_Result_1 + Output_2] ──▶ Compute KV only for new suffix
```
Reusing the KV cache across turns avoids re-running expensive prefill and FFN layers over the entire history, turning quadratic multi-turn compute into near-linear cost [52:37](https://youtu.be/AiwCCvFW1uE?t=3157), [54:40](https://youtu.be/AiwCCvFW1uE?t=3280), [56:49](https://youtu.be/AiwCCvFW1uE?t=3409). Cached input tokens are typically **10$\times$ cheaper** than uncached input tokens (and **50$\times$ cheaper** than output tokens), making a **90–95%+ cache hit rate** essential for agent economics [55:05](https://youtu.be/AiwCCvFW1uE?t=3305), [55:53](https://youtu.be/AiwCCvFW1uE?t=3353), [56:14](https://youtu.be/AiwCCvFW1uE?t=3374).

* **Serving Engine Mechanics:**
  * **PagedAttention (vLLM):** Virtualizes KV memory into non-contiguous physical GPU blocks for high-concurrency batching and clean eviction [57:36](https://youtu.be/AiwCCvFW1uE?t=3456).
  * **RadixAttention (SGLang):** Organizes cached prefixes in a radix tree for fast multi-turn and cross-request prefix reuse [58:50](https://youtu.be/AiwCCvFW1uE?t=3530).
  * **Multi-Node & Eviction:** Multi-machine clusters require **cache-aware routing** to send requests to the worker holding the matching KV prefix; providers also evict idle caches after 5 minutes to 1 hour (or offload to CPU/disk), which directly impacts user-observed hit rates [59:52](https://youtu.be/AiwCCvFW1uE?t=3592), [61:28](https://youtu.be/AiwCCvFW1uE?t=3688), [61:53](https://youtu.be/AiwCCvFW1uE?t=3713), [63:54](https://youtu.be/AiwCCvFW1uE?t=3834).
  * **Hybrid Models:** Pure attention gets prefix caching and speculative-decoding rollback via per-token KV truncation; Mamba requires **periodic SSM state snapshotting** to support prefix reuse and draft-token rollback, and **prefill-decode disaggregation** must transfer both KV cache and SSM state [§5.1, §5.2].

### 5. Context Compaction & Harness-Level Management
When trajectories exceed the effective context window or cost budget, **context compaction** compresses prior history into a bounded working state designed to preserve future action quality [66:26](https://youtu.be/AiwCCvFW1uE?t=3986), [67:36](https://youtu.be/AiwCCvFW1uE?t=4056):
* **Triggers:** Crossing a configured token threshold (e.g., 200K), hitting a provider hard limit, or manual user invocation (`/compact`) [70:19](https://youtu.be/AiwCCvFW1uE?t=4219).
* **Retention & Structure:** Well-designed harnesses protect **anchors** (initial system/user instructions) and the **recent tail** of actions, while summarizing the middle region via free-text, structured schema tool calls, or opaque/encrypted summaries [68:28](https://youtu.be/AiwCCvFW1uE?t=4108), [71:08](https://youtu.be/AiwCCvFW1uE?t=4268), [71:34](https://youtu.be/AiwCCvFW1uE?t=4294).
* **Externalized Evidence Stores:** Persisting full logs or retrieved web pages to disk lets the agent surgically inspect prior state (`grep`, `head`, `sed`) after compaction or discard-all resets [69:37](https://youtu.be/AiwCCvFW1uE?t=4177), [§3.3.2, Appendix A.1].

## Data Science & Engineering Takeaways
* **When to use each technique:**
  * Use **KV prefix caching** unconditionally for all multi-turn agents to achieve 90–95%+ hit rates and 10$\times$ input cost savings [55:05](https://youtu.be/AiwCCvFW1uE?t=3305), [55:53](https://youtu.be/AiwCCvFW1uE?t=3353).
  * Use **disk/workspace offloading** (saving large search/tool outputs to files and exposing snippets + `grep`/`head`) before resorting to lossy summarization [69:45](https://youtu.be/AiwCCvFW1uE?t=4185), [Appendix A.1].
  * Use **context compaction** only once context approaches model degradation limits or token budgets, protecting initial anchors and recent tail steps [68:28](https://youtu.be/AiwCCvFW1uE?t=4108), [71:08](https://youtu.be/AiwCCvFW1uE?t=4268).
* **When NOT to use / Anti-patterns:**
  * **Never mutate the system prompt or tool definitions mid-session** (e.g., injecting a live timestamp at the top of the prompt)—this invalidates the entire KV prefix cache on every turn; append dynamic metadata to the latest user/tool message instead [64:48](https://youtu.be/AiwCCvFW1uE?t=3888), [65:20](https://youtu.be/AiwCCvFW1uE?t=3920).
  * **Avoid frequent per-step model switching** (e.g., alternating strong and cheap models every turn), because each switch forces a cold, uncached prefill on the target model [65:41](https://youtu.be/AiwCCvFW1uE?t=3941).
  * **Do not rely on naive sequence packing** of unrelated documents to train long-context reasoning; it fails to teach global coherence [37:10](https://youtu.be/AiwCCvFW1uE?t=2230), [46:39](https://youtu.be/AiwCCvFW1uE?t=2799).
* **Critical Failure Modes:**
  * *Compaction amnesia & repeated actions:* Repeated compaction causes progressive information drift; in OpenHands production testing, an agent that passed single-turn SWE-bench evaluations forgot it had already opened a GitHub PR and submitted 5 duplicate PRs, or dropped mid-conversation user constraints [72:03](https://youtu.be/AiwCCvFW1uE?t=4323), [73:12](https://youtu.be/AiwCCvFW1uE?t=4392).
  * *Safety constraint loss:* Dropping mid-session negative constraints (e.g., "do not delete this") during compaction or long-context attention decay leads to destructive actions [14:06](https://youtu.be/AiwCCvFW1uE?t=846).
  * *Kernel/infra gaps:* Custom linear-attention variants (e.g., Gated DeltaNet) may lack distributed context-parallel training kernels [51:20](https://youtu.be/AiwCCvFW1uE?t=3080).
* **Evaluation Criteria:** Do not rely solely on single-turn or synthetic long-context benchmarks (RULER, HELMET, or standard SWE-bench); evaluate compaction and long-context policies on **multi-turn trajectories with mid-session user instructions** and in-the-wild production traces [73:38](https://youtu.be/AiwCCvFW1uE?t=4418), [73:53](https://youtu.be/AiwCCvFW1uE?t=4433). Track TTFT, TPOT, throughput, cache hit rate ($\ge 90\%$), and task completion after compaction [08:01](https://youtu.be/AiwCCvFW1uE?t=481), [55:53](https://youtu.be/AiwCCvFW1uE?t=3353).

## Key Readings & References
* [NVIDIA Nemotron 3 Ultra Technical Report](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Ultra-Technical-Report.pdf) — Companion technical report detailing hybrid Mamba-Attention MoE architecture, 1M-token long-context extension, SSM/KV cache quantization, workspace-based search context management, and inference disaggregation.
* *(No additional reference links were specified in the item metadata.)*

---
course_id: "cmu-11768"
item_id: "L10"
title: "Domains 3: Deep Research Agents"
date: "Thu, Sep 24"
video_url: "https://www.youtube.com/watch?v=nKUBrXFQBUM&list=PLSN0qpDfUvTM&index=10"
slides_url: "https://www.cmu-agents.com/slides/lecture-10-deep-research-agents.pdf"
tags: [deep-research-agents, rubric-evaluation, reinforcement-learning, evolving-rubrics, reasoning-aware-retrieval, citation-verification]
---

# L10: Domains 3: Deep Research Agents

## Executive Summary
Single-shot Retrieval-Augmented Generation (RAG) suffices when one query and one document settle a factual lookup, but real-world research questions require multi-step planning, iterative search across dozens of sources, cross-checking, and long-form synthesis with verifiable citations. Deep research agents address these complex information needs across three tightly coupled pillars: **evaluation** (moving beyond short-form Wikipedia QA to multi-constraint search, domain-expert tasks, audited weighted rubrics, and claim-level citation verification), **modeling** (combining knowledge-graph synthetic data, agentic mid-training, filtered SFT, GRPO/RLVR, and Reinforcement Learning with Evolving Rubrics), and **retrieval** (training reasoning-aware dense retrievers such as AgentIR on turn-level labels). Together, these methods enable compact open agents (e.g., DR Tulu-8B) and specialized retrievers (e.g., AgentIR-4B) to rival frontier proprietary systems at a fraction of the inference cost while revealing evaluation and context management as the primary remaining bottlenecks.

## Core Concepts, Diagrams & Architecture

### 1. What Are Deep Research Agents? From Single-Shot RAG to Iterative Synthesis
A simple factual lookup such as *"What is Akari Asai's office number at CMU?"* (`GHC 5507`) is solved by a single search, a single faculty web page, and one extraction pass through an LM [00:37](https://youtu.be/nKUBrXFQBUM?t=37), [01:12](https://youtu.be/nKUBrXFQBUM?t=72) [Slide 3]. In contrast, an open-ended research question like *"Can AI agents synthesize scientific literature as well as human experts?"* has no single settling document: benchmark papers measure agent-vs-agent performance while expert evaluations compare agent answers against human-written responses [01:26](https://youtu.be/nKUBrXFQBUM?t=86), [02:01](https://youtu.be/nKUBrXFQBUM?t=121) [Slide 4].

Deep research agents solve such tasks by interleaving explicit reasoning, external search calls, reflection on gaps, and citation-backed synthesis inside a multi-turn token loop [02:10](https://youtu.be/nKUBrXFQBUM?t=130), [24:19](https://youtu.be/nKUBrXFQBUM?t=1459) [Slides 4, 28]:

```
[User Question] ──▶ LM Agent ──▶ <think> Plan sub-goals & missing evidence </think>
                       ▲                                    │
                       │                                    ▼
             Append to Context               <tool> search("query") </tool>
                       │                                    │
                       │                                    ▼
              [Tool Output: Docs] ◀────────────── External Search / Browse
                       │
                       └── (Repeat reflect -> refine query -> search) ──▶ <answer> Synthesis [1,2] </answer>
```

At inference time, model-generated spans (`<think>`, `<tool>`, `<answer>`) alternate with appended external tool outputs (web search, page browsing, scholarly paper search, or Python execution) in the growing context window [24:49](https://youtu.be/nKUBrXFQBUM?t=1489), [25:10](https://youtu.be/nKUBrXFQBUM?t=1510) [Slides 28, 47].

### 2. Benchmarks & Evaluation: Four Axes Beyond Classical QA
Classical open-domain QA benchmarks like **Natural Questions** (e.g., *"who wrote the score for the force awakens"* $\rightarrow$ *"John Williams"* from a single 2018 Wikipedia page) fail to test real deep research workflows across four dimensions [04:25](https://youtu.be/nKUBrXFQBUM?t=265), [05:04](https://youtu.be/nKUBrXFQBUM?t=304) [Slides 7–8, 26]:

| Evaluation Axis | Classical QA Limitation | Deep Research Benchmarks | Core Mechanism |
| :--- | :--- | :--- | :--- |
| **1. Search Complexity** | Single lookup or parametric recall | **BrowseComp**, **BrowseComp-Plus** | Multi-clue hidden-entity queries; fixed 100K-doc corpus for reproducibility [06:35](https://youtu.be/nKUBrXFQBUM?t=395), [10:36](https://youtu.be/nKUBrXFQBUM?t=636) [Slides 9–13] |
| **2. Domain Expertise** | General web / entertainment trivia | **FinSearchComp**, **MedBrowseComp**, **ScholarSearch**, **AutoResearchBench** | Expert-authored domain queries (finance, medicine, literature discovery) requiring specialized tools/verification [12:19](https://youtu.be/nKUBrXFQBUM?t=739), [13:17](https://youtu.be/nKUBrXFQBUM?t=797) [Slides 15–16] |
| **3. Answer Quality** | Short entity matching | **ScholarQABench**, **ResearchQA**, **DeepResearch Bench II** | Multi-dimensional rubric scoring over long-form open-ended synthesis [16:44](https://youtu.be/nKUBrXFQBUM?t=1004), [18:49](https://youtu.be/nKUBrXFQBUM?t=1129) [Slides 20–23] |
| **4. Evidence Support** | Correct answer $\neq$ grounded evidence | **DeepResearch Bench (FACT)** | Extracts `(claim, URL)` pairs, fetches cited pages, and judges claim support [20:46](https://youtu.be/nKUBrXFQBUM?t=1246) [Slide 25] |

#### Search Complexity & Controlled Corpora: BrowseComp & BrowseComp-Plus
* **BrowseComp (OpenAI, 2025):** Contains **1,266 human-written questions** constructed *backward* from a known target entity (person, event, or artifact) by hiding its name and combining multiple factual constraints (e.g., 5 clues across behavior, backstory, personality, TV era, and episode count uniquely identifying *Plastic Man*) [06:41](https://youtu.be/nKUBrXFQBUM?t=401), [07:31](https://youtu.be/nKUBrXFQBUM?t=451) [Slides 9–10]. Difficulty is validated so frontier models fail, 5 Google searches do not suffice, and humans cannot solve a checked subset within 10 minutes [07:07](https://youtu.be/nKUBrXFQBUM?t=427) [Slide 9].
  * *Accuracy / Reference Match:* GPT-4o (**0.6%**), GPT-4.5 (**0.9%**), GPT-4o + browsing (**1.9%**), OpenAI o1 medium (**9.9%**), Human reference match (**25.3%** across 1,255/1,266 attempted), and OpenAI Deep Research trained for BrowseComp-style tasks (**51.5%**) [08:05](https://youtu.be/nKUBrXFQBUM?t=485) [Slide 11].
  * *Interaction & Context Scaling (Tongyi DeepResearch):* Performance scales steeply with environment interaction budget—nearly **0%** at an 8K context limit, rising monotonically across 16K, 32K, and 64K to **>40%** at 128K context with an evaluation cap of **128 tool calls per task** (over 20% of Tongyi SFT trajectories exceed 32K tokens and $>10$ tool calls) [09:15](https://youtu.be/nKUBrXFQBUM?t=555) [Slide 12].
* **BrowseComp-Plus (ACL 2026):** Live web search APIs are slow, expensive across hundreds of tool calls, and non-reproducible because search indexes change daily [09:59](https://youtu.be/nKUBrXFQBUM?t=599). BrowseComp-Plus freezes the retrieval environment: starting from offline BrowseComp `(question, answer)` pairs, `o3` gathers candidate evidence pages, human annotators verify every clue and mark supporting spans/answer documents, and related **hard-negative** pages (missing a clue) are mixed in—producing a fixed benchmark of **830 questions** over **100,195 documents** that disentangles agent modeling from retrieval quality [10:36](https://youtu.be/nKUBrXFQBUM?t=636) [Slide 13].

#### Domain Expertise Benchmarks
* **FinSearchComp (ICLR 2026):** Finance professionals (e.g., MBAs / practitioners) draft historical investigative questions from verified financial tables (e.g., year-over-year changes in Johnson & Johnson's international revenue share during 2022–2024), compute answers with calculators, and submit them to independent expert review to resolve disagreements [12:19](https://youtu.be/nKUBrXFQBUM?t=739) [Slide 15].
* **MedBrowseComp** (NeurIPS 2025 GenAI4Health Workshop) links clinical trials, drugs, and regulatory facts; **ScholarSearch** and **AutoResearchBench** evaluate scientific literature discovery (retrieving one exact paper or all matching papers) [13:17](https://youtu.be/nKUBrXFQBUM?t=797) [Slide 16].

#### Long-Form Answer Quality: Why Similarity Metrics Fail & Rubric-Based Evaluation
Reference-based similarity metrics break down on open-ended research synthesis for two reasons: (1) many distinct valid summaries exist, and (2) high lexical overlap hides consequential factual flips (e.g., *"Parity across domains is proven"* vs. *"unproven"*) [14:59](https://youtu.be/nKUBrXFQBUM?t=899), [15:18](https://youtu.be/nKUBrXFQBUM?t=918) [Slide 18]. Across 109 expert comparisons in *A Critical Evaluation of Evaluations for Long-form QA* (ACL 2023), preference accuracy barely exceeds 50% random chance: **58%** (ROUGE), **57%** (BERTScore), and **62%** (BLEURT) [15:37](https://youtu.be/nKUBrXFQBUM?t=937) [Slide 19].

* **Weighted Expert Rubrics (ScholarQABench / OpenScholar; Nature 2026):** Experts specify concrete criteria with importance weights $w_i$, and an LM judge assigns binary satisfaction $b_i \in \{0, 1\}$ per criterion to compute the normalized rubric score [16:44](https://youtu.be/nKUBrXFQBUM?t=1004) [Slide 20]:

$$S_c = \frac{\sum_i w_i b_i}{\sum_i w_i}$$

  On ScholarQABench (12 questions, 2 systems, 2 expert raters per answer), **Expert–LM agreement reaches 79%**, virtually matching **Expert–expert agreement (80%)** [17:37](https://youtu.be/nKUBrXFQBUM?t=1057) [Slide 21]. However, manual rubric creation takes roughly **1 hour per question** for a PhD expert [18:16](https://youtu.be/nKUBrXFQBUM?t=1096).
* **Scaling & Auditing Generated Rubrics (ResearchQA, TACL 2026; DeepResearch Bench II):** To scale beyond manual annotation, **ResearchQA** prompts LMs on academic survey sections to mine **21K questions across 75 fields and 160K rubric items** [18:49](https://youtu.be/nKUBrXFQBUM?t=1129) [Slide 22]. Crucially, ResearchQA's expert audit found that **15% of parametric LM-generated rubric items** were vacuous, erroneous, or unclear—citing nonexistent papers, merely restating the prompt, or writing vague criteria that let plausible errors pass [19:18](https://youtu.be/nKUBrXFQBUM?t=1158) [Slide 23]. Rubrics themselves must be grounded in source documents and audited (e.g., **DeepResearch Bench II** combines expert reports, manual revision, and expert review) [19:50](https://youtu.be/nKUBrXFQBUM?t=1190) [Slide 23].

#### Citation Verification (DeepResearch Bench — FACT; ICLR 2026)
To verify attribution in long reports, DeepResearch Bench's **FACT** pipeline runs three stages: (1) extract every `(claim, cited URL)` pair, (2) fetch and read the cited source page, and (3) judge whether the source supports the claim [20:46](https://youtu.be/nKUBrXFQBUM?t=1246) [Slide 25]. It reports **Citation Accuracy** (fraction of supported claim–URL pairs; e.g., $1/2 = 50\%$) and **Effective Citations** (total supported pairs) [21:06](https://youtu.be/nKUBrXFQBUM?t=1266) [Slide 25]. A remaining gap is that FACT checks claim-to-URL entailment but not the underlying credibility or evidence quality of the cited source itself [21:32](https://youtu.be/nKUBrXFQBUM?t=1292).

### 3. Agent Modeling: Data Synthesis, Mid-Training, SFT & RL
Modern open deep research agents (exemplified by **Tongyi DeepResearch** and **DR Tulu**) follow a progressive three-stage training recipe [25:28](https://youtu.be/nKUBrXFQBUM?t=1528) [Slide 29]:

```
[1. Agentic Mid-Training] ──▶ [2. Supervised Fine-Tuning] ──▶ [3. Reinforcement Learning]
 Continual pretraining on      Imitate filtered, coherent      Learn from feedback on the
 agent trajectories + general  teacher trajectories            policy's own rollouts
 pretraining data              (correct answer & valid format) (RLVR / GRPO or RLER)
```

#### Knowledge-Graph Question Synthesis & Filtered Teacher Trajectories
* **Subgraph-Sampled QA (WebSailor-V2; ICLR 2026):** Constructs or leverages a large knowledge graph (e.g., Wikidata or web-extracted facts) where entities are nodes and relations are directed labeled edges (e.g., `Allen Newell --faculty--> Carnegie Mellon`, `Allen Newell --received--> 1975 Turing Award --co-recipient--> Herbert Simon --received--> 1978 economics Nobel Prize`, both `--coauthored--> Human Problem Solving (1972)`) [26:45](https://youtu.be/nKUBrXFQBUM?t=1605) [Slide 30]. Sampling a connected subgraph via random walks, hiding the target entity name, and converting the edges into multi-hop clues scales up verifiable BrowseComp-style training pairs—effectively reverse-engineering the benchmark structure [27:24](https://youtu.be/nKUBrXFQBUM?t=1644), [28:28](https://youtu.be/nKUBrXFQBUM?t=1708) [Slides 31–32].
* **Filtered SFT (WebDancer, NeurIPS 2025; Tongyi DeepResearch):** A stronger teacher model generates candidate trajectories on `(question, known answer)` pairs; trajectories are filtered for answer correctness, valid tool-call formatting, and coherence before SFT [29:13](https://youtu.be/nKUBrXFQBUM?t=1753) [Slide 33].
* **Agentic Mid-Training (Scaling Agents via Continual Pre-training; ICLR 2026):** Continual pretraining (next-token prediction) on a mixture of large-scale agent trajectories and general pretraining data produces an agent-ready base model (**AgentFounder**) prior to SFT [29:57](https://youtu.be/nKUBrXFQBUM?t=1797) [Slide 34]. Controlling for identical downstream SFT data, mid-training dramatically raises Pass@1 [30:39](https://youtu.be/nKUBrXFQBUM?t=1839) [Slide 35]:

| Benchmark | Qwen3 Base + SFT | AgentFounder Base + SFT | Gain |
| :--- | :---: | :---: | :---: |
| **BrowseComp-en** | 28.6% | **39.9%** | +11.3 pp |
| **BrowseComp-zh** | 35.6% | **43.3%** | +7.7 pp |
| **GAIA** | 71.8% | **72.8%** | +1.0 pp |

#### RLVR, GRPO & Asynchronous Rollout Systems (Short-Form Research)
For verifiable short-form tasks, **Search-R1** (COLM 2025) and **Tongyi DeepResearch** apply **RLVR** with **GRPO** [31:29](https://youtu.be/nKUBrXFQBUM?t=1889), [32:34](https://youtu.be/nKUBrXFQBUM?t=1954) [Slides 36–37]. Given question $x$, the policy $\pi_\theta$ samples a group of $G$ search trajectories $y_1, \dots, y_G$, scores each final answer via exact match $r_i = \operatorname{EM}(a_i, a_{\text{gold}})$ (or an LM judge), computes group-relative advantage $\widehat{A}$, and optimizes over **model-generated tokens only** (masking out user prompts and tool outputs):

$$\mathcal{J}(\theta) = \mathbb{E}\left[\left\langle \min\left(\rho \widehat{A},\, \operatorname{clip}(\rho, 1 - \epsilon, 1 + \epsilon)\widehat{A}\right) - \beta D_{\mathrm{KL}} \right\rangle_{\text{model tokens}}\right]$$

* **Systems Efficiency for Multi-Turn RL:** Because trajectories involve dozens to hundreds of variable-latency external tool calls, synchronous rollouts stall GPUs [34:02](https://youtu.be/nKUBrXFQBUM?t=2042). Both Tongyi DeepResearch and DR Tulu execute rollouts **asynchronously**—other trajectories continue generating while one awaits tool I/O, and completed trajectories are scored and assembled into policy-update batches—augmented by **tool-result caching**, robust API retry handling, background task curation, and fast local/simulated environments (e.g., Tongyi's simulated Wiki "wind tunnel") [34:31](https://youtu.be/nKUBrXFQBUM?t=2071), [34:54](https://youtu.be/nKUBrXFQBUM?t=2094) [Slides 12, 38]. In Tongyi's RL curves, reward climbs steadily (~0.50 to ~0.60 over 500 steps) while policy entropy stays relatively stable [35:24](https://youtu.be/nKUBrXFQBUM?t=2124) [Slide 39].

#### RLER: Reinforcement Learning with Evolving Rubrics (DR Tulu; ICML 2026)
Binary exact-match rewards cannot train agents for open-ended research reports requiring coverage, relevance, factuality, and supported citations [35:46](https://youtu.be/nKUBrXFQBUM?t=2146) [Slide 40]. **DR Tulu** introduces **RLER**, where evaluation rubrics co-evolve alongside the policy during online RL [36:16](https://youtu.be/nKUBrXFQBUM?t=2176) [Slides 41–42]:

1. **Search-Grounded Initial (Persistent) Rubrics:** Before RL, generate initial query-specific rubric items grounded in external search results (outperforming closed-book parametric rubrics) [37:08](https://youtu.be/nKUBrXFQBUM?t=2228), [42:52](https://youtu.be/nKUBrXFQBUM?t=2572) [Slide 42].
2. **Group Rollouts:** At step $t$, policy $\pi_{\theta_t}$ samples multiple trajectories per query (8 rollouts in DR Tulu) using Web Browsing, Scholar Search, and Google Search [37:15](https://youtu.be/nKUBrXFQBUM?t=2235), [38:38](https://youtu.be/nKUBrXFQBUM?t=2318) [Slide 42].
3. **Contrastive Rubric Evolution:** An LM compares the sampled rollouts and retrieved evidence against the existing rubric buffer to generate new **positive rubrics** (capturing newly discovered high-value facts, e.g., *STAT3 activation* or *no systemic IL-6 increase*) and **negative rubrics** (penalizing specific factual hallucinations found in rollouts), adding them to the rubric buffer [37:23](https://youtu.be/nKUBrXFQBUM?t=2243) [Slide 42].
4. **Rubric-Based Policy Update:** Each rollout $y_i$ is scored against the active criteria $c_k$ and used to update $\pi_{\theta_t} \rightarrow \pi_{\theta_{t+1}}$ [37:46](https://youtu.be/nKUBrXFQBUM?t=2266) [Slides 41–42]:

$$r_i = \frac{\sum_k w_k\,\operatorname{Judge}(c_k, y_i)}{\sum_k w_k}$$

* **Key Empirical Findings (DR Tulu-8B):**
  * *Pareto Cost–Quality Frontier:* Across four long-form benchmarks (ScholarQA-CSv2, HealthBench, ResearchQA, DeepResearch Bench), **DR Tulu-8B** outperforms existing open DR agents (+15.6% over Tongyi DR-30B-A3B on average) and matches/exceeds proprietary OpenAI DR (+0.7%) while costing **~1000× less per query** [40:02](https://youtu.be/nKUBrXFQBUM?t=2402) [Slides 4, 43].
  * *SFT Warm-Start Matters:* Starting RL directly from the base model (`No SFT`) reaches only ~39% at 600 steps; using just **5% SFT data** (`Undertrained SFT`) jumps performance by >10 pp (~50.5%), and the full SFT mixture yields the strongest curve, exceeding **62%** after 4,000 RL steps [40:59](https://youtu.be/nKUBrXFQBUM?t=2459) [Slide 44].
  * *Evolving vs. Static vs. Random Rewards:* Averaged over HealthBench, ScholarQABench v2, and DeepResearch Bench across 2,500 RL steps, `Random rewards` stays near the 50% `No RL` baseline, `Initial rubrics only` climbs to ~59.5%, and **`Evolving rubrics`** widens the margin to **~61.3%** (~+2 pp over static rubrics) as training progresses [42:18](https://youtu.be/nKUBrXFQBUM?t=2538), [44:37](https://youtu.be/nKUBrXFQBUM?t=2677) [Slide 45].
  * *Judge Model Dependence:* Final DR Tulu uses GPT-4.1 for rubric generation; replacing GPT-4.1/GPT-4.1-mini with Qwen3-8B as both rubric generator and judge still delivers substantial RL gains (+4.4 vs. +5.7 points at 1,000 steps per paper ablation, with a ~10% final-score gap noted in lecture when optimizing peak performance) [43:26](https://youtu.be/nKUBrXFQBUM?t=2606) [Slide 44].

### 4. Retrieval Foundations for Deep Research: Dense Retrieval & AgentIR
Even a strong agent cannot succeed without effective search tools [45:34](https://youtu.be/nKUBrXFQBUM?t=2734). Deep research systems combine **local search** (lexical `BM25` or dense embedding models over a fixed corpus such as 2018 Wikipedia, BrowseComp-Plus, or private financial stores) and **black-box APIs** (`web_search` e.g., Serper, `browse`, scholarly APIs like Semantic Scholar / Google Scholar, and Python execution) [45:47](https://youtu.be/nKUBrXFQBUM?t=2747), [46:49](https://youtu.be/nKUBrXFQBUM?t=2809) [Slide 47].

#### Dual-Encoder Dense Retrieval (DPR; EMNLP 2020)
Documents are encoded offline by $E_d(d)$ into a vector index; at query time, $E_q(q)$ encodes the query and retrieves the top-$k$ nearest neighbors by similarity $s(q, d) = E_q(q)^\top E_d(d)$ [47:38](https://youtu.be/nKUBrXFQBUM?t=2858) [Slide 48]. Encoders are trained contrastively with positive passage $d^+$ and negative passages $d^-$ (in-batch negatives plus BM25-mined hard negatives) [48:46](https://youtu.be/nKUBrXFQBUM?t=2926), [49:22](https://youtu.be/nKUBrXFQBUM?t=2962) [Slide 49]:

$$\mathcal{L} = -\log \frac{\exp s(q, d^+)}{\exp s(q, d^+) + \sum_{d^-} \exp s(q, d^-)}$$

#### Reasoning-Aware Retrieval: AgentIR & DR-Synth (COLM 2026)
Standard retrievers receive only the latest short query $q_t$, throwing away the agent's current reasoning trace $\tau_t$ that encodes the overarching goal, prior findings, and exact missing clue [49:58](https://youtu.be/nKUBrXFQBUM?t=2998) [Slide 50].

* **AgentIR Architecture:** Passes **current reasoning $\tau_t$ + latest query $q_t$** jointly into a fine-tuned **4B dense embedding model (`AgentIR-4B`)** trained specifically to retrieve documents helpful for that intermediate reasoning step [50:41](https://youtu.be/nKUBrXFQBUM?t=3041), [52:24](https://youtu.be/nKUBrXFQBUM?t=3144) [Slide 51].
* **DR-Synth (Synthesizing Turn-Level Relevance Labels):** Multi-turn trajectories lack ground-truth relevance labels for intermediate queries $q_t$ [Slide 52]. **DR-Synth** generates local labels via: `Query q_t -> Top-50 results O_t -> Inject global gold evidence docs P -> Listwise rerank conditioned on (Global Query Q, Global Answer A) -> Top-ranked doc(s) = Positive, bottom-ranked (ranks 49–50) = Hard Negatives` [Slide 53].
* **Accuracy vs. Search Efficiency (BrowseComp-Plus):** Across `Tongyi-DeepResearch`, `gpt-oss-120B`, and `GLM-4.7`, moving from **BM25** (~33–36% accuracy, ~31–42 searches) to **Qwen3-Embed-8B** (~49–51% accuracy, ~29–35 searches) to **AgentIR-4B** (~65–67% accuracy, ~24–30 searches) simultaneously boosts accuracy by ~15+ pp and cuts search calls—despite AgentIR-4B having half the parameters of Qwen3-Embed-8B [51:28](https://youtu.be/nKUBrXFQBUM?t=3088), [52:24](https://youtu.be/nKUBrXFQBUM?t=3144) [Slide 54].
* **Component & History Ablations (BrowseComp-Plus Accuracy %):** Even though DR-Synth training data is built solely from Tongyi-DR trajectories, the resulting retriever transfers strongly to unseen agents (`gpt-oss-120B`, `GLM-4.7`) [53:34](https://youtu.be/nKUBrXFQBUM?t=3214) [Slides 55–56]:

| Retriever Configuration | Tongyi-DR | gpt-oss-120B | GLM-4.7 | Tongyi-DR (visit) |
| :--- | :---: | :---: | :---: | :---: |
| *Input & Training Ablation [Slide 55]* | | | | |
| Query only (base retriever) | 48.7 | 47.6 | 50.5 | 50.2 |
| + Current reasoning (inference only) | 55.5 | 51.3 | 50.9 | 54.0 |
| + DR-Synth (query-only trained) | 59.4 | 59.2 | 57.5 | 59.5 |
| **Both: AgentIR ($\tau_t + q_t$ + DR-Synth)** | **66.3** | **67.0** | **64.7** | **68.1** |
| *History Context Ablation (all w/ DR-Synth) [Slide 56]* | | | | |
| Prior queries | 63.1 | 61.9 | 59.1 | 63.0 |
| Queries + all prior reasoning | 63.1 | 64.3 | 60.8 | 66.3 |
| Queries + reasoning + prior retrieved docs | 60.0 | 58.7 | 58.7 | 61.5 |
| **Current reasoning $\tau_t$ only (AgentIR)** | **66.3** | **67.0** | **64.7** | **68.1** |

Passing the entire trajectory including prior retrieved documents *degrades* accuracy (down to 58.7–61.5%) because overly long, noisy inputs overwhelm the embedding model; the immediately preceding reasoning step $\tau_t$ alone works best because it naturally compresses prior discoveries and current search intent [54:28](https://youtu.be/nKUBrXFQBUM?t=3268), [55:14](https://youtu.be/nKUBrXFQBUM?t=3314) [Slide 56].

## Data Science & Engineering Takeaways
* **When to use Deep Research agents vs. standard RAG:** Use single-shot RAG when a single document resolves the query [01:12](https://youtu.be/nKUBrXFQBUM?t=72). Deploy multi-turn DR agents with generous context and tool-call budgets (64K–128K context, up to ~128 calls for hard entity resolution) when answers require iterative hypothesis refinement or multi-source synthesis [09:24](https://youtu.be/nKUBrXFQBUM?t=564) [Slide 12].
* **When to specialize a small model vs. rely on frontier models:** Compact specialized models (e.g., DR Tulu-8B with SFT + RLER) match frontier deep research systems on open-ended synthesis benchmarks at ~1000× lower inference cost [40:30](https://youtu.be/nKUBrXFQBUM?t=2430), [64:59](https://youtu.be/nKUBrXFQBUM?t=3899). However, on ultra-long-horizon, multi-constraint search benchmarks like BrowseComp, 8B–32B models still lag frontier models in long-context management and complex planning [64:06](https://youtu.be/nKUBrXFQBUM?t=3846).
* **Practical Training & Retrieval Engineering:**
  * Always warm-start agentic RL with filtered SFT (even 5% SFT yields >10 pp gains over raw RL cold-start) and add agentic continual pretraining (mid-training) when training budgets allow [30:52](https://youtu.be/nKUBrXFQBUM?t=1852), [41:35](https://youtu.be/nKUBrXFQBUM?t=2495) [Slides 35, 44].
  * Avoid $3,000–$4,000 per-run live web API costs during RL by combining **asynchronous rollouts**, tool caching, and local indices (BM25 or Qwen3-Embed-4B/8B over a fixed corpus or simulated Wiki) before scaling to live APIs like Serper [34:31](https://youtu.be/nKUBrXFQBUM?t=2071), [60:51](https://youtu.be/nKUBrXFQBUM?t=3651), [61:12](https://youtu.be/nKUBrXFQBUM?t=3672) [Slide 38].
  * For agentic retrieval, feed **only the current reasoning turn $\tau_t$ + query $q_t$** to the retriever and train on turn-level labels (DR-Synth); evaluate retriever improvements across *multiple* agent backbones rather than overfitting to one agent [55:28](https://youtu.be/nKUBrXFQBUM?t=3328), [62:15](https://youtu.be/nKUBrXFQBUM?t=3735) [Slides 55–56].
* **When NOT to use common shortcuts:**
  * Do **not** evaluate open-ended research reports with ROUGE, BERTScore, or BLEURT (57–62% expert preference accuracy) [16:14](https://youtu.be/nKUBrXFQBUM?t=974) [Slide 19].
  * Do **not** deploy ungrounded, unaudited LLM-generated rubrics (15% error/vacuity rate including hallucinated papers) [19:18](https://youtu.be/nKUBrXFQBUM?t=1158) [Slide 23].
  * Do **not** stuff full multi-turn document histories into dense embedding retrievers [55:14](https://youtu.be/nKUBrXFQBUM?t=3314) [Slide 56].
* **Critical Failure Modes & Evaluation Gotchas:**
  * *Dataset leakage via live search:* Web-enabled agents can retrieve benchmark answers directly from Hugging Face or OpenAI repositories; enforce a **domain blocklist** (e.g., blocking Hugging Face) during evaluation and test closed-book baselines to monitor contamination [71:14](https://youtu.be/nKUBrXFQBUM?t=4274), [71:55](https://youtu.be/nKUBrXFQBUM?t=4315).
  * *Search drift & non-reproducibility:* Daily search engine updates invalidate live-web comparisons; use fixed-corpus benchmarks like **BrowseComp-Plus** for controlled ablations [10:23](https://youtu.be/nKUBrXFQBUM?t=623), [23:15](https://youtu.be/nKUBrXFQBUM?t=1395).
  * *Rubric biases & judge saturation:* Rubric judges exhibit length bias and weighting disagreement even among human experts; furthermore, higher RL training reward does not always guarantee higher downstream performance [39:48](https://youtu.be/nKUBrXFQBUM?t=2388), [68:04](https://youtu.be/nKUBrXFQBUM?t=4084) [Slide 44].
  * *Citation support vs. source quality:* FACT verifies whether a cited URL supports the stated claim, not whether the cited web page is authoritative [21:32](https://youtu.be/nKUBrXFQBUM?t=1292).
  * *Intrinsic vs. extrinsic evaluation gap:* Existing benchmarks score the final report in isolation rather than measuring whether the report improves downstream human decisions or coding/debugging outcomes [68:30](https://youtu.be/nKUBrXFQBUM?t=4110).
* **Evaluation Criteria & Scoped Benchmarks:** Choose **BrowseComp** (context management / inference scaling) or **BrowseComp-Plus** (low-cost reproducible agent & retriever research) for verifiable short-form tasks, **DeepResearch Bench II** (higher quality than saturating v1) / **ScholarQABench** / **ResearchQA** for open-ended synthesis, and **FinSearchComp** for domain-expert workflows [22:36](https://youtu.be/nKUBrXFQBUM?t=1356).

## Key Readings & References
* [Akari Asai](https://akariasai.github.io/) — Guest lecturer (CMU LTI) and co-lead of OpenScholar, DR Tulu, and AgentIR [00:01](https://youtu.be/nKUBrXFQBUM?t=1) [Slide 1].
* [OpenScholar](https://www.nature.com/articles/s41586-025-10072-4) — Retrieval-augmented LM for scientific literature synthesis over 45M open-access papers and introducer of **ScholarQABench**, demonstrating weighted expert rubrics (79% Expert–LM vs. 80% Expert–expert agreement) and expert-level citation accuracy [01:53](https://youtu.be/nKUBrXFQBUM?t=113), [16:44](https://youtu.be/nKUBrXFQBUM?t=1004) [Slides 4, 20–21].
* [BrowseComp](https://arxiv.org/abs/2504.12516) — OpenAI's 1,266-question multi-constraint browsing benchmark constructed backward from hidden entities, showing GPT-4o (0.6%), human reference match (25.3%), and specialized Deep Research (51.5%) [06:35](https://youtu.be/nKUBrXFQBUM?t=395), [08:05](https://youtu.be/nKUBrXFQBUM?t=485) [Slides 9–11].
* [DeepResearch Bench](https://arxiv.org/abs/2506.11763) — Long-form deep research benchmark introducing the **FACT** citation verification framework to extract `(claim, URL)` pairs, fetch cited sources, and measure citation accuracy and effective citations [20:46](https://youtu.be/nKUBrXFQBUM?t=1246) [Slide 25].
* [Tongyi DeepResearch](https://arxiv.org/abs/2510.24701) — End-to-end open deep research training recipe combining agentic mid-training, filtered SFT, asynchronous GRPO/RLVR with simulated environments, and interaction-budget scaling up to 128K context and 128 tool calls [09:15](https://youtu.be/nKUBrXFQBUM?t=555), [25:34](https://youtu.be/nKUBrXFQBUM?t=1534), [34:31](https://youtu.be/nKUBrXFQBUM?t=2071) [Slides 12, 29, 33, 38–39].
* [DR Tulu](https://arxiv.org/abs/2511.19399) — Introduces **Reinforcement Learning with Evolving Rubrics (RLER)** to train DR Tulu-8B directly for open-ended long-form research, matching OpenAI DR (+0.7%) across four benchmarks at ~1000× lower cost per query [36:16](https://youtu.be/nKUBrXFQBUM?t=2176), [40:02](https://youtu.be/nKUBrXFQBUM?t=2402) [Slides 4, 40–45].
* [AgentIR](https://arxiv.org/abs/2603.04384) — Reasoning-aware 4B dense retriever trained with **DR-Synth** turn-level labels on `current reasoning + query`, substantially improving BrowseComp-Plus accuracy (64.7–68.1%) while reducing search calls across diverse agent backbones [50:41](https://youtu.be/nKUBrXFQBUM?t=3041), [51:28](https://youtu.be/nKUBrXFQBUM?t=3088) [Slides 50–56].

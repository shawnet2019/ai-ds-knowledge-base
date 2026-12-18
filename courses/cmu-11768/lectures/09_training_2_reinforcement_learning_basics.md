---
course_id: "cmu-11768"
item_id: "L09"
title: "Training 2: Reinforcement Learning Basics"
date: "Tue, Sep 22"
video_url: "https://www.youtube.com/watch?v=paAcPaaYZGM&list=PLSN0qpDfUvTM&index=9"
slides_url: "https://www.cmu-agents.com/slides/lecture-09-rl-basics.pdf"
reference_urls:
  - "https://cmu-l3.github.io/anlp-spring2026/static_files/anlp-s2026-16-rl.pdf"
tags: [reinforcement-learning, policy-gradient, reinforce, rest-em, grpo, dr-grpo]
---

# L09: Training 2: Reinforcement Learning Basics

## Executive Summary
Supervised Fine-Tuning (SFT) trains agents to imitate fixed demonstrations via maximum likelihood, leaving three structural gaps: **task mismatch** (token likelihood is not task success), **data mismatch** (inability to learn from suboptimal or failed traces), and **exposure bias** (distribution shift when the model must recover from its own errors at inference time). **Reinforcement Learning (RL)** resolves all three by letting the agent generate on-policy rollouts in a live environment and optimizing expected scalar reward directly through **policy gradient** estimators such as REINFORCE. Because vanilla policy gradients suffer from high variance and zero signal on binary-reward failures, modern agentic RL relies on **baseline subtraction** and **advantage estimation**—culminating in **GRPO** and **Dr. GRPO**, which eliminate the expensive separate critic network by estimating per-instance baselines directly from groups of rollouts while avoiding length and difficulty biases.

## Core Concepts, Diagrams & Architecture

### 1. From Supervised Fine-Tuning to Reinforcement Learning
In Supervised Fine-Tuning (SFT), given a dataset of demonstrations $\mathcal{D} = \{(x^{(i)}, y^{(i)})\}_{i=1}^N$ (or multi-turn trajectories with target actions $a_t^*$), the model maximizes log-likelihood over demonstrated actions conditioned on the ground-truth history $h_t$ [06:14](https://youtu.be/paAcPaaYZGM?t=374) [Slide 3]:

$$
\mathcal{L}_{\text{SFT}}(y_{1:T} \mid x) = -\sum_{t=1}^{T} \log p_\theta(y_t \mid y_{<t}, x)
$$

To illustrate why SFT falls short for sequential decision-making, the lecture introduces a running sandbox task called **Number Search** [02:32](https://youtu.be/paAcPaaYZGM?t=152):
* **Setup:** A hidden integer $n^* \in \{1, \dots, 16\}$ is held by the environment; the agent gets up to **4 guesses**. After each guess, the environment returns `correct` (terminating with reward $R = 1$), `higher`, or `lower`; exhausting all 4 guesses yields $R = 0$ [02:51](https://youtu.be/paAcPaaYZGM?t=171).
* **Optimal Policy:** Information-theoretic binary search (analogous to Wordle [04:17](https://youtu.be/paAcPaaYZGM?t=257)) starts at `8` to halve the space—for hidden target `11`, `8 -> higher -> 12 -> lower -> 10 -> higher -> 11 -> correct` succeeds ($R=1$). Suboptimal starts like `4` can still recover and win ($R=1$), whereas poor policies like `16 -> ...` or linear scanning `1 -> 2 -> 3 -> 4` time out ($R=0$) [03:36](https://youtu.be/paAcPaaYZGM?t=216).

SFT exhibits three fundamental failure modes on sequential agent tasks [07:40](https://youtu.be/paAcPaaYZGM?t=460) [Slides 4–7]:

| SFT Problem | Mechanism & Failure Mode | Concrete Example | How RL Addresses It |
| :--- | :--- | :--- | :--- |
| **1. Task Mismatch** | Maximizing demonstration likelihood $\neq$ maximizing task success: (a) demonstrations cover only one of many valid solutions, and (b) SFT treats all non-demonstrated actions as equally wrong [07:50](https://youtu.be/paAcPaaYZGM?t=470) [Slide 4]. | After `8 -> higher`, guessing `12` is demonstrated, `11` is also valid, and `3` is disastrous—yet SFT assigns identical loss to preferring `3` over `11` [08:56](https://youtu.be/paAcPaaYZGM?t=536). | Optimizes expected task reward $J(\theta)$ directly via verifiable or preference rewards [14:38](https://youtu.be/paAcPaaYZGM?t=878) [Slide 10]. |
| **2. Data Mismatch** | Real corpora contain buggy/toxic outputs, task-specific reasoning traces are scarce, and SFT cannot extract negative learning signal from failed or suboptimal trajectories [09:49](https://youtu.be/paAcPaaYZGM?t=589) [Slide 5]. | A timed-out `1 -> 2 -> 3 -> 4` trace cannot be fed to SFT without teaching bad behavior [10:16](https://youtu.be/paAcPaaYZGM?t=616). | Learns from **any** trajectory whose reward can be evaluated, downweighting failures via advantages [14:56](https://youtu.be/paAcPaaYZGM?t=896) [Slide 12]. |
| **3. Exposure Bias** | Trained via teacher forcing on fixed prefixes, but evaluated autoregressively on its own past actions; one out-of-distribution mistake derails calibration [10:42](https://youtu.be/paAcPaaYZGM?t=642) [Slides 6–7]. | Clicking the wrong page during online shopping or guessing below `8` after `higher` puts the model in an unseen history [11:34](https://youtu.be/paAcPaaYZGM?t=694). | **On-policy** training lets the model generate its own trajectories, experience its own mistakes, and learn error recovery—fixing repetition/looping failures [12:15](https://youtu.be/paAcPaaYZGM?t=735), [15:46](https://youtu.be/paAcPaaYZGM?t=946) [Slide 11]. |

### 2. Formalizing Agentic RL: MDPs, POMDPs, Trajectories & Expected Return
In RL, an agent parameterized by a policy $\pi_\theta$ interacts cyclically with an environment to maximize cumulative scalar reward [16:25](https://youtu.be/paAcPaaYZGM?t=985) [Slides 14–15]:

```
               action a_t ~ π_θ(· | h_t)
         ┌───────────────────────────────────┐
         │                                   ▼
   ┌───────────┐                      ┌─────────────┐
   │   Agent   │                      │ Environment │
   │   (π_θ)   │                      │   (E, R)    │
   └───────────┘                      └─────────────┘
         ▲                                   │
         └───────────────────────────────────┘
            observation o_{t+1}, reward r_{t+1}
```

#### MDP vs. POMDP Formalism
* **Markov Decision Process (MDP):** Defined by tuple $(\mathcal{S}, \mathcal{A}, E, R)$ with state space $\mathcal{S}$, action space $\mathcal{A}$, transition dynamics $E(s_{t+1} \mid s_t, a_t)$, reward function $R(s_t, a_t) \to \mathbb{R}$, and policy $\pi(a_t \mid s_t)$ [Slide 19].
* **Partially Observed MDP (POMDP):** Realistic agent environments hide private state $s_t^E$ (e.g., the secret number in Number Search or the backend database on a shopping site), exposing only partial observations $o_t$ [17:56](https://youtu.be/paAcPaaYZGM?t=1076), [23:19](https://youtu.be/paAcPaaYZGM?t=1399) [Slide 23]. The agent therefore conditions its policy $\pi_\theta(a_t \mid h_t)$ on the full interaction **history** $h_t = (o_0, a_0, r_1, o_1, \dots, o_t)$ (or an agent state summary $s_t = f(h_t)$) [19:16](https://youtu.be/paAcPaaYZGM?t=1156) [Slide 23].

| Domain | Task Instance | Hidden State vs. Observation $o_t$ | Action $a_t$ | Reward $r_t$ |
| :--- | :--- | :--- | :--- | :--- |
| **Text / Math RLVR** | Problem prompt $x$ | Prompt + generated tokens so far $(x, y_{<t})$ | Next token $y_t$ | Terminal $0/1$ correctness verifier or judge score [17:26](https://youtu.be/paAcPaaYZGM?t=1046) [Slides 18, 24] |
| **Coding (SWE-bench)** | Repo + issue | Full codebase / test harness vs. tool output | Shell / file-edit calls | $1$ if all unit tests pass ($0$ else), or pass fraction [05:31](https://youtu.be/paAcPaaYZGM?t=331) |
| **Web Agent** | Instruction + site | Backend DB (hidden) vs. current webpage DOM | Click, type, scroll | Subtask completion count (dense) or final success [17:47](https://youtu.be/paAcPaaYZGM?t=1067) |
| **Number Search** | Secret $n^* \in [1, 16]$ | $n^*$ (hidden; all tasks look identical at $t=0$) vs. `higher`/`lower`/`correct` | Integer guess | Terminal $1$ if correct within 4 turns, else $0$ [18:25](https://youtu.be/paAcPaaYZGM?t=1105) |
| **Atari / Robotics** | Game / physical task | Game screen / camera images & joint angles | Controller buttons / joint torques | Game score / balance or target reaching [Slides 16–17, 22] |

#### Trajectory Distribution & Expected Return Objective
A complete **trajectory** (episode) $\tau = (o_0, a_0, r_1, o_1, \dots, a_{T-1}, o_T, r_T)$ has total return $R(\tau) = \sum_{t=1}^T r_t$ [20:24](https://youtu.be/paAcPaaYZGM?t=1224) [Slide 20]. By the chain rule, its probability factors into unknown environment dynamics multiplied by known policy probabilities [20:49](https://youtu.be/paAcPaaYZGM?t=1249) [Slide 49]:

$$
P_\theta(\tau \mid x) = P(o_0 \mid x) \prod_{t=0}^{T-1} \pi_\theta(a_t \mid h_t) \, P(o_{t+1}, r_{t+1} \mid h_t, a_t, x)
$$

Crucially, RL does **not** require knowing the environment transition distribution $P(o_{t+1}, r_{t+1} \mid \cdot)$; executing actions in the environment samples from it directly—which makes RL broadly applicable but compute-intensive because learning requires live trial-and-error [21:43](https://youtu.be/paAcPaaYZGM?t=1303). The RL objective is to maximize **expected return** $J(\theta)$ [24:01](https://youtu.be/paAcPaaYZGM?t=1441) [Slides 20, 28]:

$$
J(\theta) = \mathbb{E}_{\tau \sim P_\theta(\tau)}[R(\tau)] = \sum_{\tau} P_\theta(\tau)\, R(\tau)
$$

* **Probability Mass Shifting Intuition:** If a simplified Number Search policy places mass $0.3$ and $0.2$ on two winning trajectories ($R=1$) and $0.25$ each on two failing trajectories ($R=0$), then $J(\theta) = 0.5$; RL shifts probability mass off the zero-reward trajectories onto the unit-reward trajectories [25:29](https://youtu.be/paAcPaaYZGM?t=1529).
* **Taxonomy of RL Algorithms [Slide 25]:** **Policy-based** methods optimize $\pi_\theta(a_t \mid s_t)$ directly (the focus of L09); **value-based** methods learn expected future returns $v_\phi(s_t) = \mathbb{E}[\sum_{t'=t+1}^T r_{t'}]$; **model-based** methods learn a dynamics model $e_\psi(r_{t+1}, s_{t+1} \mid s_t, a_t)$. Modern policy gradients often pair a policy with a value function (or rollout baseline) to stabilize updates.

### 3. Expert Iteration & Reinforced Self-Training (ReST / ReST-EM)
Before introducing true policy gradients, **Expert Iteration**—specifically **ReST** (*Reinforced Self-Training*; Gulcehre et al., 2023) and **ReST-EM** (Singh et al., 2024)—bridges SFT and RL by alternating two Expectation-Maximization–like steps [26:56](https://youtu.be/paAcPaaYZGM?t=1616):
1. **Generate & Filter (E-step):** Sample trajectories from the current policy $\pi_\theta$, score each in the environment, and retain only those above a reward threshold (for binary RLVR rewards, keep $R(\tau) = 1$ and discard $R(\tau) = 0$) [27:55](https://youtu.be/paAcPaaYZGM?t=1675), [28:45](https://youtu.be/paAcPaaYZGM?t=1725).
2. **Improve via SFT (M-step):** Aggregate the retained winning trajectories into a growing dataset and run standard SFT (maximizing $\sum \log \pi_\theta(a_t \mid h_t)$) for one or more epochs, then repeat [28:01](https://youtu.be/paAcPaaYZGM?t=1681).

* **ReST vs. Self-Distillation:** Unlike unfiltered self-distillation (which trains on all model outputs), ReST uses environment rewards to filter and *reinforce* only successful behaviors [30:13](https://youtu.be/paAcPaaYZGM?t=1813).
* **The Zero-Reward Cold-Start Problem:** If the initial policy is too weak to produce *any* $R=1$ trajectories, both ReST and RL stall [30:54](https://youtu.be/paAcPaaYZGM?t=1854). Three standard remedies are: (1) **cold-start SFT** on reasoning/agent demonstrations before RL (as in DeepSeek-R1) [31:23](https://youtu.be/paAcPaaYZGM?t=1883), (2) **curriculum learning** starting on easier instances with non-zero pass rates [31:41](https://youtu.be/paAcPaaYZGM?t=1901), and (3) **intermediate / shaped rewards** for useful sub-goals such as locating the right repository file [31:53](https://youtu.be/paAcPaaYZGM?t=1913).

### 4. Policy Gradient & REINFORCE (Score Function Estimator)
We cannot optimize $J(\theta) = \mathbb{E}_{\tau \sim P_\theta}[R(\tau)]$ via direct backpropagation through $R(\tau)$ for two reasons: (1) discrete action sampling has zero derivative with respect to $\theta$ almost everywhere, and (2) the environment and reward evaluator are non-differentiable black boxes [32:30](https://youtu.be/paAcPaaYZGM?t=1950) [Slide 28].

#### The Log-Derivative (Score Function) Trick
**REINFORCE** (Williams, 1992) differentiates the expectation analytically using the identity $\nabla_\theta \log P_\theta(\tau) = \frac{\nabla_\theta P_\theta(\tau)}{P_\theta(\tau)}$ [33:34](https://youtu.be/paAcPaaYZGM?t=2014), [35:41](https://youtu.be/paAcPaaYZGM?t=2141) [Slides 29, 48]:

$$
\nabla_\theta J(\theta) = \nabla_\theta \sum_\tau P_\theta(\tau) R(\tau) = \sum_\tau P_\theta(\tau) \frac{\nabla_\theta P_\theta(\tau)}{P_\theta(\tau)} R(\tau) = \sum_\tau P_\theta(\tau)\, \nabla_\theta \log P_\theta(\tau)\, R(\tau) = \mathbb{E}_{\tau \sim P_\theta}\!\left[ R(\tau)\, \nabla_\theta \log P_\theta(\tau) \right]
$$

#### Cancellation of Environment Dynamics & Token-Level Implementation
Taking the log of the factorized trajectory probability turns the product into a sum; differentiating with respect to $\theta$ eliminates the initial state and environment transition terms completely because they do not depend on $\theta$ [39:50](https://youtu.be/paAcPaaYZGM?t=2390) [Slide 49]:

$$
\nabla_\theta \log P_\theta(\tau) = \nabla_\theta \left[ \log P(o_0) + \sum_{t=0}^{T-1} \log \pi_\theta(a_t \mid h_t) + \sum_{t=0}^{T-1} \log P(o_{t+1}, r_{t+1} \mid h_t, a_t) \right] = \sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t \mid h_t)
$$

* **Monte Carlo Estimation:** Drawing $M$ on-policy trajectories $\{\tau^{(i)}\}_{i=1}^M$ from $\pi_\theta$ yields an unbiased gradient estimate $\hat{g} = \frac{1}{M} \sum_{i=1}^M R(\tau^{(i)}) \sum_t \nabla_\theta \log \pi_\theta(a_t^{(i)} \mid h_t^{(i)})$ [38:11](https://youtu.be/paAcPaaYZGM?t=2291).
* **Multi-Token Actions & Loss Masking:** In LLM agents, a single tool call spans multiple tokens whose log-probabilities sum cleanly into $\log \pi_\theta(a_t \mid h_t)$ [40:33](https://youtu.be/paAcPaaYZGM?t=2433). Crucially, the loss must apply a **binary token mask** so gradients flow *only* through model-generated tokens (blue) and **never** through prompt, scaffold, or environment-observation tokens (gray) [41:39](https://youtu.be/paAcPaaYZGM?t=2499), [43:13](https://youtu.be/paAcPaaYZGM?t=2593):

$$
\mathcal{L}_{\text{PG}}(\theta) = -\sum_{t \in \text{model tokens}} R(\tau)\, \log \pi_\theta(y_t \mid y_{<t})
$$

* **Practical Equivalence & Online vs. Offline:** Under standard autodiff, differentiating $\mathcal{L}_{\text{PG}}$ simply scales an SFT-style cross-entropy gradient on the model's *own* sampled tokens by $R(\tau)$ [42:43](https://youtu.be/paAcPaaYZGM?t=2563) [Slide 31]. With binary $0/1$ rewards, vanilla REINFORCE resembles ReST, except REINFORCE updates **strictly online** on fresh batches whereas ReST accumulates a large dataset for multi-epoch offline SFT [44:31](https://youtu.be/paAcPaaYZGM?t=2671).
* **Reward-to-Go & Discounting:** When environments emit intermediate rewards $r_t$ rather than only terminal rewards, action $a_t$ cannot affect past rewards $r_{<t}$, so replacing total trajectory return $R(\tau)$ with the **reward-to-go** $R_t = \sum_{t'=t+1}^T r_{t'}$—or discounted return $R_t = \sum_{t'=t+1}^T \gamma^{t'-t-1} r_{t'}$ (e.g., $\gamma = 0.9$ decaying $+1$ backward across 6 steps as $1, 0.9, 0.81, 0.73, 0.66, 0.59$)—preserves unbiasedness while reducing variance [64:15](https://youtu.be/paAcPaaYZGM?t=3855) [Slides 30–31, 37, 50].

### 5. Credit Assignment, Baselines & Variance Reduction
Vanilla REINFORCE is rarely used out of the box because raw reward scaling has two severe pathologies [45:08](https://youtu.be/paAcPaaYZGM?t=2708):
1. **Zero Gradient on Failures:** Under binary $0/1$ rewards, failed trajectories contribute $0 \times \nabla_\theta \log \pi_\theta = 0$—the agent never actively pushes down bad actions [45:44](https://youtu.be/paAcPaaYZGM?t=2744).
2. **Lack of Relative Reference & High Variance:** Rewards must be judged relative to expected performance on that task. If a model solves an easy problem $95\%$ of the time, the $5\%$ rare failure should incur a strong negative update; conversely, getting $0.3$ on a hard theorem-proving prompt (expected $0.10$) is $+0.20$ *better* than expected, whereas getting $0.3$ on an easy summarization prompt (expected $0.75$) is $-0.45$ *worse* than expected [46:25](https://youtu.be/paAcPaaYZGM?t=2785) [Slide 38].

#### Advantages & History-Dependent Baselines
The **advantage function** measures how much better action $a_t$ is than the policy's average behavior from history $h_t$ [47:10](https://youtu.be/paAcPaaYZGM?t=2830):

$$
A^\pi(h_t, a_t) = Q^\pi(h_t, a_t) - V^\pi(h_t)
$$

* **Number Search Illustration:** Mid-game after `8 -> higher` and `12 -> lower`, valid candidates are $\{9, 10, 11\}$ with 2 guesses remaining [47:58](https://youtu.be/paAcPaaYZGM?t=2878). Depending on the policy, $V^\pi(h_t) \in [\frac{2}{3}, 1]$. Guessing `10` guarantees a win ($Q^\pi = 1$, positive advantage), whereas guessing `11` leaves two candidates with one guess left if wrong (negative advantage) [48:48](https://youtu.be/paAcPaaYZGM?t=2928).

In practice, $Q^\pi$ is estimated by the sampled return $R_t$ and $V^\pi$ is approximated by a **baseline** $b(h_t)$, yielding the baseline-subtracted policy gradient estimator [50:31](https://youtu.be/paAcPaaYZGM?t=3031) [Slide 39]:

$$
\hat{g}_t = \bigl(R_t - b(h_t)\bigr)\, \nabla_\theta \log \pi_\theta(a_t \mid h_t)
$$

#### Unbiasedness Lemma for Baselines
Subtracting *any* baseline $b(h_t)$ that depends only on the history $h_t$ (and **not** on the sampled action $a_t$) leaves the expected gradient completely **unbiased** [53:03](https://youtu.be/paAcPaaYZGM?t=3183):

$$
\mathbb{E}_{a_t \sim \pi_\theta(\cdot \mid h_t)}\!\left[ b(h_t)\, \nabla_\theta \log \pi_\theta(a_t \mid h_t) \right] = b(h_t) \sum_{a_t} \pi_\theta(a_t \mid h_t) \frac{\nabla_\theta \pi_\theta(a_t \mid h_t)}{\pi_\theta(a_t \mid h_t)} = b(h_t)\, \nabla_\theta \sum_{a_t} \pi_\theta(a_t \mid h_t) = b(h_t)\, \nabla_\theta (1) = 0
$$

#### Variance Reduction Walkthrough (Two-Arm Sigmoid Bandit)
Consider a single-step policy with one parameter $\theta = -1.1$ and $P(A) = \sigma(\theta) = 0.25$ ($R=1$), $P(B) = 1 - \sigma(\theta) = 0.75$ ($R=0$) [55:34](https://youtu.be/paAcPaaYZGM?t=3334). Using $\nabla_\theta \log \sigma(\theta) = 1 - \sigma(\theta) = +0.75$ and $\nabla_\theta \log(1 - \sigma(\theta)) = -\sigma(\theta) = -0.25$, the true gradient is $\nabla_\theta J(\theta) = 0.25(0.75) + 0.75(0) = \mathbf{0.1875}$ [57:43](https://youtu.be/paAcPaaYZGM?t=3463):

| Estimator | Sample $A$ ($p = 0.25$, $R = 1$) | Sample $B$ ($p = 0.75$, $R = 0$) | Expected Gradient $\mathbb{E}[\hat{g}]$ | Behavior |
| :--- | :---: | :---: | :---: | :--- |
| **No Baseline ($b = 0$)** | $(1 - 0)(+0.75) = +0.750$ | $(0 - 0)(-0.25) = 0.000$ | $0.1875$ | High variance: huge spike on $A$, zero learning on $B$ [59:01](https://youtu.be/paAcPaaYZGM?t=3541) |
| **With Baseline ($b = 0.5$)** | $(1 - 0.5)(+0.75) = +0.375$ | $(0 - 0.5)(-0.25) = +0.125$ | $0.1875$ | **Lower variance**: both samples push $\theta$ in the correct positive direction near $0.1875$, converging much faster [59:38](https://youtu.be/paAcPaaYZGM?t=3578) |

#### Spectrum of Advantage Estimators & Step-Size Control
Different choices of baseline and step-size control yield distinct RL algorithms [51:01](https://youtu.be/paAcPaaYZGM?t=3061) [Slides 40–41]:
* **Simple Baselines:** A fixed constant or running average of past rewards [51:17](https://youtu.be/paAcPaaYZGM?t=3077).
* **Learned Critic / Value Network ($v_\phi(s_t)$):** Used in Actor-Critic and PPO (often sharing the policy backbone [75:28](https://youtu.be/paAcPaaYZGM?t=4528)), supporting Monte Carlo baseline $\hat{A}_t = R_t - v_\phi(s_t)$, **Temporal Difference (TD) residual** $\delta_t = r_t + \gamma v_\phi(s_{t+1}) - v_\phi(s_t)$, and **Generalized Advantage Estimation (GAE)** $\hat{A}_t = \sum_{l \ge 0} (\gamma \alpha)^l \delta_{t+l}^V$ [Slide 40]. However, maintaining a separate critic network is memory- and compute-intensive for large LLMs [51:39](https://youtu.be/paAcPaaYZGM?t=3099), [65:51](https://youtu.be/paAcPaaYZGM?t=3951).
* **Step-Size Control (PPO Preview):** Because noisy policy gradients can destabilize training via oversized updates, **Proximal Policy Optimization (PPO)** (Schulman et al., 2017) bounds the probability ratio $\text{ratio}(x, y) = \frac{p_\theta(y \mid x)}{p_{\theta_{\text{old}}}(y \mid x)}$ inside a clipped surrogate objective [71:03](https://youtu.be/paAcPaaYZGM?t=4263) [Slide 41]:

$$
\mathcal{L}_{\text{PPO}} = \min\!\Bigl(\text{ratio}(x, y)\, A(x, y),\; \operatorname{clip}\bigl(\text{ratio}(x, y),\, 1 - \epsilon,\, 1 + \epsilon\bigr)\, A(x, y)\Bigr)
$$

### 6. Group Relative Policy Optimization (GRPO) & Dr. GRPO
Introduced in **DeepSeekMath** (Shao et al., 2024) for compute-efficient LLM reasoning RL, **GRPO** eliminates the separate critic network by estimating the expected return baseline directly from a **group** of $G$ trajectories (typically $G \approx 8$) sampled from the current policy on the **same** task instance $x$ [64:55](https://youtu.be/paAcPaaYZGM?t=3895), [68:27](https://youtu.be/paAcPaaYZGM?t=4107) [Slide 46]:
* **Within-Instance Grouping Rule:** If a batch contains multiple task instances, group means and advantages **must be computed strictly within each task instance**, never across different prompts—otherwise the baseline no longer estimates $V^\pi(x)$ for that specific problem [69:02](https://youtu.be/paAcPaaYZGM?t=4142). Because the baseline depends only on prompt $x$ and current policy rollouts, it remains unbiased [70:12](https://youtu.be/paAcPaaYZGM?t=4212).
* **Original GRPO Advantage & Loss:** Centers each rollout's reward by the group mean and standardizes by the group standard deviation [66:52](https://youtu.be/paAcPaaYZGM?t=4012) (the full paper also adds PPO-style ratio clipping and KL regularization toward a reference policy, covered in L11 [70:58](https://youtu.be/paAcPaaYZGM?t=4258)):

$$
\hat{A}_i^{\text{GRPO}} = \frac{R(\tau_i) - \operatorname{mean}\!\bigl(\{R(\tau_j)\}_{j=1}^G\bigr)}{\operatorname{std}\!\bigl(\{R(\tau_j)\}_{j=1}^G\bigr)}
$$

#### Dr. GRPO ("Done Right" GRPO; Liu et al., 2025)
Dr. GRPO identifies and fixes two systematic biases introduced by the original GRPO normalization terms [71:37](https://youtu.be/paAcPaaYZGM?t=4297):
1. **Remove Standard-Deviation Division (Difficulty Bias):** Dividing by $\operatorname{std}(\{R(\tau_j)\})$ rescales every group to unit variance, erasing problem-difficulty weighting and inflating gradients on near-deterministic easy/hard prompts; Dr. GRPO instead uses pure mean-centered advantages [71:54](https://youtu.be/paAcPaaYZGM?t=4314):

$$
\hat{A}_i^{\text{Dr.GRPO}} = R(\tau_i) - \operatorname{mean}\!\bigl(\{R(\tau_j)\}_{j=1}^G\bigr)
$$

2. **Normalize by Constant Max Length $C$ Instead of $|\tau_i|$ (Length Bias):** Dividing each trajectory's token loss by its own generated length $|\tau_i|$ shrinks the per-token penalty on **long wrong answers** relative to short wrong answers, biasing the model toward verbose failures. Dr. GRPO divides every token's contribution by a fixed constant $C$ (the maximum generation token budget) [72:27](https://youtu.be/paAcPaaYZGM?t=4347):

$$
\mathcal{L}_{\text{Dr.GRPO}}(\theta) = -\frac{1}{G} \sum_{i=1}^{G} \frac{1}{C} \sum_{t \in \text{model tokens}(\tau_i)} \hat{A}_i^{\text{Dr.GRPO}} \, \log \pi_\theta(y_{i,t} \mid y_{i,<t})
$$

#### Zero-Variance Group Collapse
When every rollout in a group fails ($R = 0$ for all $G$; task too hard) or every rollout succeeds ($R = 1$ for all $G$; task too easy), $\hat{A}_i = 0$ for every trajectory, yielding **zero gradient signal** [73:48](https://youtu.be/paAcPaaYZGM?t=4428). Practical mitigations include filtering/selecting medium-difficulty instances, injecting prompt hints during exploration, warm-starting via SFT or mixing expert demonstrations into groups (off-policy RL), and **reward shaping** (assigning dense intermediate credit for milestone steps such as finding the target file) [74:32](https://youtu.be/paAcPaaYZGM?t=4472).

#### Summary Comparison of L09 Weight-Update Methods [75:48](https://youtu.be/paAcPaaYZGM?t=4548)

| Method | Data Regime | Reward Handling & Weighting | Critic Model Needed? | Learns from $R=0$ Failures? | Primary Trade-Off |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **ReST / ReST-EM** | Iterative batch offline SFT | Binary threshold filter (keep $R=1$, discard $R=0$) | No | No | Reuses SFT stack; ignores negative signal and risks stale off-policy data [29:57](https://youtu.be/paAcPaaYZGM?t=1797), [44:47](https://youtu.be/paAcPaaYZGM?t=2687) |
| **Vanilla REINFORCE** | Online PG (1 rollout/instance) | Raw return $R(\tau)$ (or reward-to-go $R_t$) | No | No (if binary $0/1$) | Unbiased and minimal code, but very high gradient variance [45:08](https://youtu.be/paAcPaaYZGM?t=2708) |
| **GRPO / Dr. GRPO** | Online PG ($G \approx 8$ rollouts/instance) | Within-instance group advantage $R(\tau_i) - \bar{R}_G$ (+ constant $C$ norm in Dr. GRPO) | No | **Yes** (negative advantage when $R_i < \bar{R}_G$) | Low memory (no critic); zero signal on all-pass / all-fail groups [65:54](https://youtu.be/paAcPaaYZGM?t=3954), [73:48](https://youtu.be/paAcPaaYZGM?t=4428) |
| **PPO (Preview)** | Online PG + clipped updates | Learned value network $v_\phi(s_t)$ (TD / GAE) + ratio clipping | **Yes** | **Yes** | Strong per-step credit assignment & stability; extra compute/memory for critic [51:37](https://youtu.be/paAcPaaYZGM?t=3097), [75:28](https://youtu.be/paAcPaaYZGM?t=4528) |

## Data Science & Engineering Takeaways
* **When to use Policy Gradient RL (GRPO / Dr. GRPO vs. ReST-EM):**
  * Start with **ReST / ReST-EM** as a fast, low-complexity baseline when you already have an SFT pipeline and binary verifiable rewards, and want to verify that self-generated winning trajectories improve performance [29:57](https://youtu.be/paAcPaaYZGM?t=1797).
  * Use **Dr. GRPO** (mean-centered group advantage, no std division, constant max-length normalization $C$, typically $G \approx 8$ rollouts per prompt) as the default critic-free RLVR algorithm for LLM agents when you have an executable verifier or scalar reward and limited GPU memory [65:54](https://youtu.be/paAcPaaYZGM?t=3954), [68:27](https://youtu.be/paAcPaaYZGM?t=4107), [71:37](https://youtu.be/paAcPaaYZGM?t=4297).
  * Move to **reward-to-go / discounting** or **PPO with a learned value critic** when environments provide dense intermediate rewards or require fine-grained per-turn credit assignment across long horizons [64:15](https://youtu.be/paAcPaaYZGM?t=3855), [75:28](https://youtu.be/paAcPaaYZGM?t=4528) [Slides 37, 40–41].
* **When NOT to use RL (Yet):**
  * Do **not** launch on-policy RL or ReST directly on a base policy whose pass rate is $0\%$ across task instances—without positive trajectories, neither reward filtering nor group advantages produce learning signal. Run **cold-start SFT** on demonstrations, build an easier **curriculum**, or add **shaped intermediate rewards** first [30:54](https://youtu.be/paAcPaaYZGM?t=1854), [74:32](https://youtu.be/paAcPaaYZGM?t=4472).
  * Do **not** use online RL if environment rollouts cannot be reset/sandboxed cheaply or evaluated reliably with a verifier or calibrated reward model [22:32](https://youtu.be/paAcPaaYZGM?t=1352).
* **Critical Failure Modes & Engineering Gotchas:**
  * *Missing environment-token masking:* Computing policy-gradient log-probs over prompt, scaffold, or tool-observation tokens corrupts updates; mask strictly to model-generated tokens [41:39](https://youtu.be/paAcPaaYZGM?t=2499), [43:13](https://youtu.be/paAcPaaYZGM?t=2593).
  * *Cross-instance baseline leakage:* Computing GRPO group means across *different* task instances instead of *within* each prompt breaks the per-instance value-function estimate [69:02](https://youtu.be/paAcPaaYZGM?t=4142).
  * *Length & difficulty bias in naive GRPO:* Dividing by trajectory length $|\tau_i|$ encourages **long wrong answers**, and dividing by group std removes difficulty weighting—apply Dr. GRPO's constant $C$ denominator and unscaled mean-centering [72:08](https://youtu.be/paAcPaaYZGM?t=4328).
  * *Zero-variance group waste:* Groups where all $G$ rollouts succeed or all fail contribute zero gradient; monitor pass-rate distributions and filter or reshape rewards accordingly [73:48](https://youtu.be/paAcPaaYZGM?t=4428).
  * *Unclipped gradient explosions:* Pure policy gradients without ratio clipping or KL regularization (covered in L11) can take destructive steps from noisy batches [71:03](https://youtu.be/paAcPaaYZGM?t=4263) [Slide 41].
* **Evaluation Criteria:** Track **expected task return / pass rate** on held-out live environment rollouts (not offline teacher-forced perplexity) [07:59](https://youtu.be/paAcPaaYZGM?t=479), **within-group reward variance** (fraction of non-degenerate groups with $0 < \bar{R}_G < 1$) [74:20](https://youtu.be/paAcPaaYZGM?t=4460), **response length split by outcome** (to detect verbose failure drift from length bias) [72:27](https://youtu.be/paAcPaaYZGM?t=4347), and **gradient variance / stability** across training steps [55:13](https://youtu.be/paAcPaaYZGM?t=3313).

## Key Readings & References
* [CMU ANLP Spring 2026 — Reinforcement Learning Slides](https://cmu-l3.github.io/anlp-spring2026/static_files/anlp-s2026-16-rl.pdf) — Companion CMU slide deck cited by `[Slide ...]` numbers throughout this note alongside the 11-768 lecture recording.
* [ReST](https://arxiv.org/abs/2308.08998) — Introduces Reinforced Self-Training, an iterative grow-and-improve expert iteration loop that samples trajectories from the current policy, filters by reward threshold, and updates via SFT [27:05](https://youtu.be/paAcPaaYZGM?t=1625).
* [ReST-EM](https://arxiv.org/abs/2312.06585) — Formulates iterative reward-filtered self-training as Expectation-Maximization (E-step trajectory generation/filtering, M-step SFT maximization) for reasoning and verifiable-reward domains [27:39](https://youtu.be/paAcPaaYZGM?t=1659).
* [DeepSeekMath](https://arxiv.org/abs/2402.03300) — Introduces Group Relative Policy Optimization (GRPO), replacing the separate value/critic network with within-prompt group-averaged rollout baselines for compute-efficient LLM RL [65:20](https://youtu.be/paAcPaaYZGM?t=3920) [Slide 46].
* [DrGRPO](https://arxiv.org/abs/2503.20783) — Diagnoses difficulty and response-length biases in standard GRPO and removes std-deviation division while normalizing token loss by a constant max length $C$ [71:37](https://youtu.be/paAcPaaYZGM?t=4297).

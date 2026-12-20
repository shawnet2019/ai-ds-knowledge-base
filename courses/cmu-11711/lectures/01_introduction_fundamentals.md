---
course_id: "cmu-11711"
item_id: "L01"
title: "Introduction & Fundamentals"
date: "01/13/2026"
video_url: "https://www.youtube.com/watch?v=dnnBCi-qd0Q"
slides_url: "https://cmu-l3.github.io/anlp-spring2026/static_files/anlp-s2026-01-intro.pdf"
tags: [natural-language-processing, machine-learning, representation-learning, generative-models, inference]
---

# L01: Introduction & Fundamentals

## Executive Summary

This lecture frames natural language processing as the design of systems that process, generate, and interact with language. It introduces a general input-output view that covers classification, translation, retrieval, generation, and agent decision-making, then organizes system construction around three decisions: modeling or parameterization, learning, and inference. A bag-of-words classifier provides a concrete example of this recipe, including its strengths and failure modes. The lecture then generalizes from scores to probabilities, text generation, and action policies, establishing the conceptual foundation for the rest of the course.

## Core Concepts, Diagrams & Architecture

### What NLP systems do

NLP is presented as technology that enables computers to process, generate, and interact with language, including natural-language text and programming languages [Slide 2]. The lecture emphasizes three related capabilities:

- **Representation:** learn useful representations, such as document embeddings that can support classification or retrieval.
- **Generation:** produce language such as translations, dialogue responses, code, or answers.
- **Language-to-action:** use language in a larger environment, such as an IDE, where a system may call tools or take actions.

This broad framing matters for modern AI engineering because the output of an NLP system need not be a text label or sentence. It can be a ranked set of documents, a structured tool call, or an action in an environment. The lecture gives examples of language-model interfaces, retrieval-augmented research systems, and coding agents as contemporary instances of these capabilities [04:04](https://youtu.be/dnnBCi-qd0Q?t=244), [05:45](https://youtu.be/dnnBCi-qd0Q?t=345), [06:42](https://youtu.be/dnnBCi-qd0Q?t=402).

A useful abstraction is a mapping from input $x \in \mathcal{X}$ to output $y \in \mathcal{Y}$. Depending on the task, either side—or both—may involve language [09:00](https://youtu.be/dnnBCi-qd0Q?t=540):

| Input | Output | Example task |
|---|---|---|
| Text | Label | Text classification |
| Text | Text in another language | Translation |
| Image | Text | Image captioning |
| Search query | Ranked documents | Retrieval |
| Environment state | Action | Agent decision-making |

The system-building goal is therefore not tied to one model family. It is to choose an appropriate representation of the input and output, learn the parameters needed for the task, and perform reliable inference.

### Rules, supervised learning, and reinforcement learning

The lecture contrasts three ways of constructing an NLP system [Slide 8]:

1. **Rules:** manually specify behavior, such as assigning a sports label when an input contains a sports keyword.
2. **Supervised learning:** learn from examples containing inputs and target outputs.
3. **Reinforcement learning:** learn through interaction with an environment containing states, actions, transitions, and rewards.

These choices have different data requirements [Slide 9]. Rules or prompting based on intuition need no dataset but provide no performance guarantee. Spot-checking requires a small set of inputs, while supervised learning requires labeled training data. Reinforcement learning requires an environment and a reward signal. In practice, the data and feedback available to a project should influence the method selected, rather than treating a larger model as a universal solution [12:08](https://youtu.be/dnnBCi-qd0Q?t=728), [14:09](https://youtu.be/dnnBCi-qd0Q?t=849).

### A general scoring-function view

The lecture first develops the framework through sentiment classification. Given an input sentence $x$ and an output label $y$, the system computes a score that reflects how compatible the input and output are. For a simple binary classifier, a feature extractor produces a vector $f(x)$ and a parameter vector $w$ produces a scalar score:

$$
s_\theta(x) = w^\top f(x).
$$

For labels $y \in \{-1, 1\}$, the score of a particular input-output pair can be written as:

$$
s_\theta(x, y) = y \cdot s_\theta(x).
$$

Inference selects the label with the highest score. In the binary case this reduces to a sign decision:

$$
\hat{y} = \arg\max_{y \in \{-1,1\}} s_\theta(x,y) = \operatorname{sign}(s_\theta(x)).
$$

The feature vector and weighted sum are introduced around [17:00](https://youtu.be/dnnBCi-qd0Q?t=1020), while the inference decision appears around [18:31](https://youtu.be/dnnBCi-qd0Q?t=1111) and [37:26](https://youtu.be/dnnBCi-qd0Q?t=2246). The same abstraction extends to multiclass classification: a parameter matrix $W \in \mathbb{R}^{h \times K}$ maps features to one score per class, and inference selects the class with the maximum score [Slides 16–17].

The lecture identifies three general ingredients of a learning-based system [Slide 15]:

1. **Model or parameterization:** choose the form of the scoring function and the parameters, such as features, weights, or a neural-network architecture.
2. **Learning:** set the parameters using supervision, rewards, or another training signal.
3. **Inference:** use the learned scoring function to make a decision, such as maximization or sampling.

This separation is an important engineering diagnostic. A poor result may arise from an inadequate representation or architecture, an ineffective learning objective or optimization procedure, or an inference strategy that does not match the task [19:05](https://youtu.be/dnnBCi-qd0Q?t=1145), [20:10](https://youtu.be/dnnBCi-qd0Q?t=1210).

### Bag-of-words as a concrete parameterization

The bag-of-words model represents a document using a vocabulary-indexed feature vector $f(x) \in \{0,1\}^{V}$, where $V$ is the vocabulary size. Each coordinate records whether a word appears in the input, and a weight vector $w \in \mathbb{R}^{V}$ scores the input through a dot product [Slide 27]:

$$
s_\theta(x) = w^\top f(x).
$$

In the binary sentiment setting, a positive weight indicates that a word tends to support the positive class, while a negative weight supports the negative class. In the multiclass case, each word can have a separate weight for each class [Slide 28]. The code example implements a structured perceptron: predict a label, and when the prediction is wrong, update the weights using the gold label and the active features [Slide 31]. Conceptually, the update is an error-driven adjustment rather than gradient-based optimization.

Bag-of-words is useful as a transparent baseline because its features and weights can be inspected directly. However, the representation loses word order and does not naturally capture morphology, synonymy, compositional structure, or long-range interactions. The lecture illustrates failures involving conjugation, synonyms, sentence structure, negation, metaphor, and other-language inputs [Slides 18–26]. The transcript emphasizes that a model can fit observed examples while learning unintuitive correlations—for example, assigning misleading sentiment to words whose association is specific to the training data [44:27](https://youtu.be/dnnBCi-qd0Q?t=2667), [45:01](https://youtu.be/dnnBCi-qd0Q?t=2701).

### Neural networks and learned representations

A neural network replaces manually designed features with a learned feature extractor that maps an input into a representation used for scoring [Slide 33]. This addresses some limitations of bag-of-words by allowing the system to learn features for similarity, composition, and context. It does not eliminate the need for design decisions: the practitioner still must select an architecture, learning algorithm, objective, data, and inference procedure [32:28](https://youtu.be/dnnBCi-qd0Q?t=1948), [46:17](https://youtu.be/dnnBCi-qd0Q?t=2777).

The lecture's central recipe can therefore be written as:

$$
\text{input} \xrightarrow{\text{feature extractor}} f_\phi(x) \xrightarrow{\text{scoring function}} s_\theta(x,y) \xrightarrow{\text{inference}} \hat{y}.
$$

Here, the parameters may include both the feature-extractor parameters $\phi$ and the scoring parameters. This formulation is broad enough to include classifiers, ranking systems, language models, and policies.

### From scores to probabilities and generation

Scores can be converted into a conditional probability distribution with a normalized exponential:

$$
p_\theta(y \mid x) = \frac{\exp(s_\theta(x,y))}{\sum_{y'} \exp(s_\theta(x,y'))}.
$$

The normalization allows the system to express uncertainty and enables sampling rather than only choosing the maximum-scoring output [Slides 38–39]. The lecture connects this idea to classification probabilities, then to sequence generation: if $y$ is a sequence, the same conceptual model defines a distribution over possible texts, images, or other outputs [50:11](https://youtu.be/dnnBCi-qd0Q?t=3011), [53:37](https://youtu.be/dnnBCi-qd0Q?t=3217).

For an agent, the output can be an action $a$ selected in a state $s$. The lecture writes the policy analogy as:

$$
\pi(a \mid s) \Longleftrightarrow p_\theta(y=a \mid x=s).
$$

This unifies text generation and action selection at the level of conditional decision-making, while leaving the environment, action space, training signal, and inference strategy task-specific [Slide 40].

### Course roadmap

The rest of the course develops the three-part recipe across several families of systems [Slides 41–42]: neural architectures; learning from unstructured data, paired data, or rewards; autoregressive, diffusion, and flow-based generation; retrieval and tools; optimization and sampling; evaluation and research skills; reinforcement learning and agents; and scaling and efficiency. The lecture positions this first session as a framework for understanding later topics rather than as a complete treatment of any one model family [48:01](https://youtu.be/dnnBCi-qd0Q?t=2881), [53:51](https://youtu.be/dnnBCi-qd0Q?t=3231).

## Data Science & Engineering Takeaways

- Start a new NLP system by specifying the input space, output space, and success criterion. Do not choose a model before defining the decision the system must make.
- Separate **modeling**, **learning**, and **inference** during design and debugging. A stronger architecture cannot compensate for a mismatched objective or poor inference procedure.
- Use a bag-of-words or similarly interpretable baseline when you need a fast sanity check, feature-level diagnostics, or a reproducible reference point.
- Do not use bag-of-words as the primary representation when word order, morphology, negation, compositional meaning, multilingual behavior, or long-range context are central to the task.
- Treat weights and high validation scores as evidence about the dataset, not proof of robust language understanding. Inspect errors involving rare words, synonyms, negation, phrasing changes, and domain shifts.
- Choose the learning paradigm based on available feedback: labels for supervised learning, an environment and reward for reinforcement learning, and carefully validated rules or prompting for low-data prototypes.
- Use scores when ranking or selecting outputs is sufficient. Use normalized probabilities when uncertainty estimates or sampling are needed, and evaluate the resulting calibration and output quality separately.
- For agent systems, define the action space, environment transitions, reward or evaluation signal, and safety boundaries explicitly. A text-generation interface and an action policy share a formal shape but do not share the same operational risks.

## Key Readings & References

- [Course code: `01_intro`](https://github.com/cmu-l3/anlp-spring2026-code/tree/main/01_intro) — Companion implementations of the rule-based and bag-of-words classification examples, including the structured perceptron workflow.
- [Natural Language Understanding with Distributed Representation, Chapter 1](https://arxiv.org/abs/1511.07916) — Background on distributed representations and their use in language understanding.
- [Machine Learning: a Lecture Note, Chapter 1](https://arxiv.org/abs/2505.03861) — Introductory machine-learning framing relevant to modeling, learning, and inference.
- [Official lecture slides](https://cmu-l3.github.io/anlp-spring2026/static_files/anlp-s2026-01-intro.pdf) — Figures, equations, and the course roadmap cited above.
- [Lecture video](https://www.youtube.com/watch?v=dnnBCi-qd0Q) — Timestamped lecture source for the explanatory claims cited above.

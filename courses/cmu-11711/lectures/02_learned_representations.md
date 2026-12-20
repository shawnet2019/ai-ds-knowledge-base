---
course_id: "cmu-11711"
item_id: "L02"
title: "Learned Representations"
date: "01/15/2026"
video_url: "https://www.youtube.com/watch?v=TVA86i4hqKI"
slides_url: "https://cmu-l3.github.io/anlp-spring2026/static_files/anlp-s2026-02-representations.pdf"
tags: [tokenization, subword-models, word-embeddings, neural-networks, backpropagation]
---

# L02: Learned Representations

## Executive Summary

This lecture develops the representation and learning components needed to move beyond a bag-of-words classifier built from word identities and one-hot vectors. It introduces subword tokenization to construct manageable vocabularies, learned dense embeddings to represent tokens, and neural-network layers with nonlinearities to model combinations of features. It then reviews loss functions and gradient-based optimization, connecting binary and multiclass cross-entropy to KL divergence and explaining how computation graphs support backpropagation. These components form foundations used in modern NLP systems, although sequence models are needed to represent sentence order and structure.

## Core Concepts, Diagrams & Architecture

### 1. From bag-of-words features to learned representations

The previous lecture framed supervised prediction around a scoring function $s_\theta(x,y)$ and a corresponding probabilistic model. The lecture recalls three ingredients:

- **Modeling/parameterization:** how the scoring function or probability model is implemented.
- **Learning:** how supervision is used to set parameters.
- **Inference:** how a decision is made after learning.

The earlier bag-of-words (BoW) classifier represented each word with a one-hot vector and summed the vectors. Its learned weights then produced class scores. This representation has limitations: it does not naturally share information between conjugated or similar words, does not directly represent combinations such as negation, and discards word order and sentence structure. The lecture uses examples such as “I love this movie” versus “I don’t love this movie” to motivate richer features. [00:07](https://youtu.be/TVA86i4hqKI?t=67)–[05:10](https://youtu.be/TVA86i4hqKI?t=310) · [Slides 2–5]

The lecture continues to focus on classification, but replaces word-identity features with subword units and continuous embeddings, uses neural networks for parameterization, and uses loss optimization with backpropagation instead of the structured perceptron. [03:00](https://youtu.be/TVA86i4hqKI?t=180)–[03:40](https://youtu.be/TVA86i4hqKI?t=220) · [Slide 3]

### 2. Subword models and tokenization

#### 2.1 Why split words into subwords?

A subword model splits less-common words into multiple tokens. The slides illustrate this with “the companies are expanding” represented as pieces such as `compan` + `_ies` and `expand` + `_ing`. This lets different word forms share parameters through common subword pieces, while reducing vocabulary size and associated parameter, memory, and compute requirements. [05:16](https://youtu.be/TVA86i4hqKI?t=316)–[06:30](https://youtu.be/TVA86i4hqKI?t=390) · [Slides 6–7]

Tokenization maps text into a sequence of discrete token IDs from a vocabulary $\mathcal{V}$. The vocabulary should be expressive enough to represent arbitrary text (including multiple languages and code), but efficient:
- An excessively large vocabulary increases the number of parameters that must be stored and learned.
- An excessively small vocabulary produces longer token sequences.

The slides frame tokenization as a trade-off between vocabulary size and sequence length. [Slide 8]

#### 2.2 UTF-8 bytes

One possible base representation is to tokenize text as UTF-8 bytes. The byte vocabulary has 256 possible values and can represent any Unicode string, including text in different writing systems. However, this vocabulary is small, so text may expand into long sequences of byte tokens. [15:51](https://youtu.be/TVA86i4hqKI?t=951)–[16:00](https://youtu.be/TVA86i4hqKI?t=960) · [Slides 9–10]

#### 2.3 Byte Pair Encoding (BPE)

BPE builds a larger vocabulary by repeatedly merging frequent adjacent token pairs:

1. Start with a base vocabulary (the slides use UTF-8 bytes as an example) and a training corpus.
2. Count adjacent token pairs in the current tokenized corpus.
3. Select the pair that occurs most often.
4. Add a new token representing the merged pair and replace occurrences of that pair.
5. Repeat until the desired vocabulary size is reached.

The resulting vocabulary contains reusable multi-byte or multi-character pieces. This is a data-dependent procedure: the learned vocabulary reflects the frequency patterns of the training data. [17:45](https://youtu.be/TVA86i4hqKI?t=1065)–[20:27](https://youtu.be/TVA86i4hqKI?t=1227) · [Slides 11–12]

#### 2.4 Practical tokenizer tools and limitations

The slides mention two practical tools:

- **tiktoken:** can load pre-existing OpenAI vocabularies (the slides give GPT-2 and GPT-4 as examples), and tokenize and decode text.
- **SentencePiece:** also supports training a tokenizer. The slides describe Unicode as its base vocabulary and `byte_fallback=True` as a way to tokenize an out-of-vocabulary Unicode character using UTF-8 bytes. [Slides 13–14]

The lecture highlights two consequences of training-data distribution and tokenization rules:

- Languages that are under-represented in the BPE training data receive fewer merges, which can produce longer token sequences. The stated workaround is to upsample under-represented languages.
- Numbers can be tokenized inconsistently; the slides illustrate `123` as one token versus `927` as `92` + `7`. A possible workaround is a hand-designed rule, such as never grouping digits together. [Slides 15–16]

**Engineering implication:** tokenizer choice affects both vocabulary parameters and the number of tokens a model processes. Inspect tokenization on the languages, scripts, code, and numeric formats relevant to the application rather than assuming a tokenizer behaves uniformly.

### 3. Continuous token embeddings

#### 3.1 One-hot vectors versus dense vectors

A one-hot representation for a vocabulary of size $V$ is a sparse vector in $\{0,1\}^{V}$ with exactly one active coordinate. A continuous embedding instead represents token $x_t$ as a dense vector in $\mathbb{R}^{d_{\text{emb}}}$, where $d_{\text{emb}}$ is the embedding dimension. The slides show an example dense vector and contrast its dimension with the vocabulary-sized one-hot vector. [Slides 17–18]

#### 3.2 Embedding layer as a lookup table

An embedding layer is a parameter matrix with one vector for each vocabulary token. Looking up a token selects its corresponding row or column (depending on the matrix convention). This lookup is mathematically equivalent to multiplying the embedding matrix by the token's one-hot vector: the one-hot vector selects the corresponding embedding. [28:06](https://youtu.be/TVA86i4hqKI?t=1686)–[34:39](https://youtu.be/TVA86i4hqKI?t=2079) · [Slides 19–20]

The embeddings are learned parameters. The lecture cautions that there are no guarantees about what individual dimensions mean. The desired outcome is that similar words may be close in vector space and that vector elements can function as learned features. The slide's two-dimensional illustration is conceptual; practical embedding dimensions can be much larger (the slide mentions 512 and 1024 as examples). [Slides 21–22]

### 4. Continuous Bag of Words (CBoW)

CBoW combines the embeddings of input tokens to create a representation $h \in \mathbb{R}^{d}$, then applies a linear classifier to produce $K$ class scores. The slide identifies the main parameters as the embedding layer, classifier weights $W \in \mathbb{R}^{K \times d}$, and bias in $\mathbb{R}^{K}$. [42:20](https://youtu.be/TVA86i4hqKI?t=2540) · [Slides 23–24]

At a high level, the architecture is:

```text
token IDs:       x1       x2       ...       xT
                  |        |                  |
               embedding lookup for each token
                  |        |                  |
                e1       e2       ...        eT
                   \       |                 /
                    combine token embeddings
                              |
                         h in R^d
                              |
                      linear classifier
                         W h + b
                              |
                       K class scores
```

The slides show the implementation using a library embedding layer (for example, `nn.Embedding`). CBoW still aggregates token representations and therefore does not, by itself, preserve the full order of the input sequence. [Slides 23–25]

### 5. Deep CBoW and nonlinear feature combinations

The lecture motivates deeper networks with examples where the interpretation depends on combinations of words or features. A shallow linear representation may not adequately distinguish phrases such as “I don’t love this movie” and “There’s nothing I don’t love about this movie.” [Slide 26]

Deep CBoW adds hidden layers to the embedding-based representation. The slide depicts transformations of the form:

$$
h^{(1)} = \tanh(W^{(1)}h + b^{(1)})
$$

$$
h^{(2)} = \tanh(W^{(2)}h^{(1)} + b^{(2)})
$$

followed by a linear layer that produces class scores. The slide's parameter list includes the embedding layer, weight matrices, and biases. [Slides 27–28]

An activation function such as $\tanh$ introduces nonlinearity. Without a nonlinear activation, stacking linear transformations is still equivalent to one linear transformation:

$$
W_2(W_1h) = (W_2W_1)h
$$

Thus, merely adding linear layers does not provide the ability to represent more complex nonlinear feature functions. The slides also name sigmoid, ReLU, and GELU as other activation functions. [42:53](https://youtu.be/TVA86i4hqKI?t=2573)–[45:24](https://youtu.be/TVA86i4hqKI?t=2724) · [Slides 29–30]

The lecture describes hidden units as potentially learning feature combinations—for example, a unit that responds when “feature 1 AND feature 5” are active, or a combination involving “not” and “hate.” These are illustrative interpretations, not guaranteed human-readable meanings for every neuron. [Slide 31]

### 6. Training neural networks with loss functions

The lecture presents gradient descent as a three-part process:

1. Define a loss function.
2. Calculate gradients of the loss with respect to model parameters.
3. Update parameters in a direction that reduces the loss. [Slides 33–34]

#### 6.1 Binary cross-entropy

For binary classification, the model predicts a probability $p_\theta(x) \in [0,1]$ for the positive class. A sigmoid maps a score $s$ to a probability:

$$
\sigma(s) = \frac{1}{1+\exp(-s)}
$$

For a target label $y \in \{0,1\}$, binary cross-entropy is:

$$
L_{\mathrm{BCE}}(\theta;x,y)
= -y\log p_\theta(x)
  -(1-y)\log(1-p_\theta(x))
$$

When $y=1$, the loss is $-\log p_\theta(x)$: predicting a probability near 1 gives a small loss, while predicting a probability near 0 gives a large loss. The analogous behavior applies to the negative class when $y=0$. [48:49](https://youtu.be/TVA86i4hqKI?t=2929)–[50:00](https://youtu.be/TVA86i4hqKI?t=3000) · [Slides 35–36]

#### 6.2 Multiclass cross-entropy and softmax

For a $K$-class problem, the model produces scores $z \in \mathbb{R}^{K}$. Softmax converts them into a probability vector:

$$
p_i = \frac{\exp(z_i)}{\sum_{j=1}^{K}\exp(z_j)}
$$

The target is represented as a one-hot vector $y$, and multiclass cross-entropy is:

$$
L_{\mathrm{CE}} = -\sum_{i=1}^{K} y_i\log(p_i)
$$

For a one-hot target, only the log probability assigned to the correct class contributes. A high probability for the correct class gives a small loss; a low probability gives a large loss. The slide's example uses probabilities $[0.2,0.5,0.3]$ and target $[0,0,1]$. [53:48](https://youtu.be/TVA86i4hqKI?t=3228) · [Slides 37–39]

#### 6.3 Connection to KL divergence

The lecture motivates cross-entropy through KL divergence between a target distribution $p_1$ and a model distribution $p_2$:

$$
\mathrm{KL}(p_1\|p_2)
= \sum_x p_1(x)\log\frac{p_1(x)}{p_2(x)}
$$

Expanding the expression gives:

$$
\mathrm{KL}(p_1\|p_2)
= -\sum_x p_1(x)\log p_2(x)
  + \sum_x p_1(x)\log p_1(x)
$$

The first term is cross-entropy $H(p_1,p_2)$ and the second is the negative entropy of the target distribution. Since the target distribution is fixed during model optimization, minimizing KL divergence with respect to the model distribution is equivalent to minimizing cross-entropy. [57:08](https://youtu.be/TVA86i4hqKI?t=3428)–[58:39](https://youtu.be/TVA86i4hqKI?t=3519) · [Slides 40–41]

### 7. Gradients, gradient descent, and backpropagation

#### 7.1 A logistic-regression gradient example

The slides work through a binary classifier:

$$
p = \sigma(z), \qquad z = wx+b
$$

with binary cross-entropy:

$$
L = -y\log p -(1-y)\log(1-p)
$$

Using the chain rule:

$$
\frac{\partial L}{\partial w}
=
\frac{\partial L}{\partial p}
\frac{\partial p}{\partial z}
\frac{\partial z}{\partial w}
$$

The component derivatives shown in the slides are:

$$
\frac{\partial L}{\partial p}
= -\frac{y}{p}+\frac{1-y}{1-p}
$$

$$
\frac{\partial p}{\partial z}=p(1-p),
\qquad
\frac{\partial z}{\partial w}=x
$$

Multiplying them gives:

$$
\frac{\partial L}{\partial w}=(p-y)x
$$

This example demonstrates how the chain rule turns local derivatives into the gradient of the loss with respect to a parameter. [Slides 42–44]

#### 7.2 Gradient descent and stochastic gradient descent

Gradient descent updates parameters in the direction opposite the gradient. In the standard form:

$$
\theta \leftarrow \theta - \eta \nabla_\theta L
$$

where $\eta$ is the learning rate. The lecture discusses stochastic gradient descent as a practical variant and illustrates parameter updates during training. [65:35](https://youtu.be/TVA86i4hqKI?t=3935) · [Slides 45–50]

#### 7.3 Computation graphs and automatic differentiation

A neural network computation can be represented as a directed computation graph. Each node performs an operation and receives inputs from earlier nodes. During the forward pass, node values are computed in topological order until the output or loss is reached. During the backward pass, gradients are propagated in reverse topological order. [69:19](https://youtu.be/TVA86i4hqKI?t=4159)–[73:01](https://youtu.be/TVA86i4hqKI?t=4381) · [Slides 51–63]

Backpropagation applies the chain rule recursively. Each operation needs to compute its output and its local gradients with respect to its inputs. The incoming gradient is combined with the local gradient to obtain gradients for preceding nodes. Repeating this process makes it possible to calculate the loss gradient with respect to model parameters throughout the graph. [70:23](https://youtu.be/TVA86i4hqKI?t=4223)–[74:26](https://youtu.be/TVA86i4hqKI?t=4466) · [Slides 54–63]

The lecture connects this mechanism to neural-network libraries. It mentions PyTorch and JAX as frameworks that construct dynamically computed graphs, and contrasts them with TensorFlow's older static-graph paradigm as described in the lecture. It points to the course notebook for concrete model variants and a training loop. The instructor reports that the deep-learning model in that notebook performs substantially better than the non-deep-learning model in the demonstrated comparison; the slides do not provide a numeric benchmark in this lecture. [75:13](https://youtu.be/TVA86i4hqKI?t=4513)–[76:33](https://youtu.be/TVA86i4hqKI?t=4593) · [Slides 64–67]

### 8. How the pieces fit together

The lecture's classification pipeline can be summarized as:

```text
raw text
   |
   v
tokenizer (subword vocabulary)
   |
   v
token IDs
   |
   v
embedding lookup
   |
   v
combine token embeddings (CBoW)
   |
   v
optional nonlinear hidden layers (Deep CBoW)
   |
   v
class scores
   |
   v
sigmoid (binary) or softmax (multiclass)
   |
   v
cross-entropy loss against target
   |
   v
computation graph + backpropagation
   |
   v
parameter gradients
   |
   v
gradient-based parameter updates
```

This pipeline addresses token representation, feature learning, model parameterization, and supervised optimization. It does not solve the full sentence-structure problem: the lecture explicitly identifies recurrent neural networks and transformers as sequence-model topics to come in later lectures. [04:57](https://youtu.be/TVA86i4hqKI?t=297)–[05:10](https://youtu.be/TVA86i4hqKI?t=310) · [Slides 4–5, 67]

## Data Science & Engineering Takeaways

- **Use subword tokenization** when a word-level vocabulary would be too large or would fail to share parameters across related word forms. Choose vocabulary size with both parameter/storage cost and resulting sequence length in mind.
- **Evaluate tokenizer coverage empirically.** Inspect token counts and segmentation for the languages, scripts, code, rare words, and numbers present in the target data. The lecture specifically warns that under-represented languages may be split into longer sequences and that numeric segmentation can be inconsistent.
- **Treat tokenizer training data as a design decision.** BPE merges reflect the frequency distribution of the training corpus. The lecture's suggested mitigation for under-represented languages is to upsample them during tokenizer training.
- **Use byte-level fallback when arbitrary Unicode coverage is required.** The slides describe UTF-8 byte tokenization as expressive but potentially inefficient because it can create long sequences.
- **Use embeddings instead of one-hot vectors** when the model should learn dense, reusable token representations. Remember that embedding vectors are learned parameters; do not assume their individual dimensions have fixed semantic meanings.
- **Use CBoW for a simple classification baseline** when aggregating token information is acceptable. Its aggregation does not retain the full sequence order, so it is not a solution when word order or long-range structure is essential.
- **Add nonlinear hidden layers when feature interactions matter.** A stack of linear layers without nonlinear activations collapses to a single linear transformation. Compare shallow and deeper variants rather than assuming depth alone guarantees improvement.
- **Select the loss to match the prediction task.** The lecture uses sigmoid plus binary cross-entropy for binary classification and softmax plus multiclass cross-entropy for mutually exclusive classes.
- **Check probability/target alignment.** Multiclass cross-entropy compares the model's probability distribution with the target distribution; with one-hot labels, the loss penalizes low probability on the correct class.
- **Use gradient-based optimization to fit model parameters.** The learning rate controls update size; monitor training behavior rather than assuming every update improves generalization.
- **Understand backpropagation as the chain rule on a computation graph.** Each operation supplies local derivatives; the backward pass composes them to obtain gradients for earlier nodes and parameters.
- **Do not use CBoW as a substitute for a sequence model when structure is central.** The lecture points to RNNs and transformers for modeling sentence structure in subsequent lectures.
- **Evaluate model variants on the task's held-out data.** The lecture refers to a course notebook comparing BoW, CBoW, and Deep CBoW, but this source bundle does not provide detailed numeric metrics or a full evaluation protocol. Do not infer benchmark values from the instructor's qualitative statement that the deep model performs better in the demonstrated example.

## Key Readings & References

- [Course lecture slides: Learned Representations](https://cmu-l3.github.io/anlp-spring2026/static_files/anlp-s2026-02-representations.pdf) — primary visual reference for tokenization, embeddings, CBoW, loss functions, and computation graphs.
- [Lecture video: CMU Advanced NLP Spring 2026 (2): Learned Representations](https://www.youtube.com/watch?v=TVA86i4hqKI) — lecture explanations and timestamped references throughout this note.
- [Course code: `02_wordrep_classification`](https://github.com/cmu-l3/anlp-spring2026-code/tree/main/02_wordrep_classification) — course implementation referenced by the lecture for BoW/CBoW/deep CBoW classification and training.
- [Natural Language Understanding with Distributed Representation, Chapters 2–3](https://arxiv.org/abs/1511.07916) — the course's listed main reading.
- [Let's build the GPT Tokenizer](https://www.youtube.com/watch?v=zduSFxRajkE) — supplementary tokenizer reference listed in the course metadata.

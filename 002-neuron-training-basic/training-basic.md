# Perceptron Training, Explained Piece by Piece

![Perceptron Training](./images/entrenamiento_perceptron.png)

Here is the training diagram explained piece by piece, following the 8 numbered steps.

## The Problem It Solves

In the first diagram, the neuron already "knew" how to decide because we gave it the weights by hand (`w₁ = 2.0`, `w₂ = 1.5`, `w₃ = 3.0`, `b = −2.5`). The question this second diagram answers is: **where do those numbers come from?** Answer: from **training** — an automatic loop where the neuron starts knowing nothing and keeps adjusting its 4 parameters until its predictions match reality.

## Step 1 — DATASET (Training Dataset)

The blue box on the left is the raw material: a table of past decisions. Each row has two parts:

| `x₁` money | `x₂` weather | `x₃` partner | `y` true |
| :---: | :---: | :---: | :--- |
| `1` | `1` | `1` | `1` (went) |
| `1` | `1` | `0` | `1` (went) |
| `0` | `0` | `1` | `1` (went) |
| `1` | `0` | `0` | `0` (stayed) |
| `0` | `1` | `0` | `0` (stayed) |
| `0` | `0` | `0` | `0` (stayed) |

- The `xᵢ` columns are the **features**: the situation at that moment.
- The `y` column is the **label**: what you actually decided — it is the "right answer" the neuron must learn to predict.

**Important detail:** the dataset already implicitly contains your "travel personality." From those rows, the neuron can deduce that when only your partner wants to go `(0, 0, 1)` you still went — a sign that `w₃` is strong — and that money alone `(1, 0, 0)` was not enough — a sign that `w₁` alone does not clear the threshold.

## Step 2 — INITIALIZATION (Random Weights)

The upper amber box: before training, the weights are set to small random values:

```text
w₁ = 0.3   w₂ = −0.7   w₃ = 0.1   b = 0.0
```

This represents that the neuron knows nothing yet: it does not even know whether more money favors (`w > 0`) or hurts (`w < 0`) the trip. The negative `w₂` says "good weather discourages going" — absurd, but it does not matter: training will fix it.

The orange arrow pointing down toward the neuron indicates that these initial weights are "loaded" into it.

## Step 3 — NEURON (The One from the First Diagram)

The central purple zone is the same perceptron as before: it takes an example from the dataset, computes `z = Σ xᵢwᵢ + b`, and passes it through `f(z) = σ`. Below it is a reminder that its parameters (`w₁, w₂, w₃, b`) are what will be modified.

It works one example at a time (or with batches of examples): it takes the row, say `(x₁=1, x₂=0, x₃=1)`, and produces its prediction.

## Step 4 — PREDICTION `ŷ`

The cyan box: the neuron, with its current random weights, produces its answer:

```text
ŷ = 0.4   but   y = 1
```

It said "probably not going" (`0.4 < 0.5`) when in reality you did go. It got it wrong — and that is normal and desirable: making mistakes is the only way to learn.

## Step 5 — LOSS FUNCTION

The red box: an error detector that compares the prediction against the true answer and produces a single number:

```text
error = (ŷ − y)² = (0.4 − 1)² = 0.36
```

Its job is to turn "it was pretty far off" into a measurable quantity. If `ŷ = 0.95` and `y = 1`, the error would be `0.0025` (almost right); if `ŷ = 0.1` and `y = 1`, the error is `0.81` (a major miss). The exact formula varies (mean squared error, cross-entropy, etc.), but the idea is always the same: a number that grows larger the worse the prediction is.

Notice the two inputs to this box: `ŷ` arrives from the prediction, and `y` true arrives along the blue line coming directly from the dataset — training always needs both sides: what the machine says and what actually happened.

## Step 6 — OPTIMIZER (Gradient Descent)

The lower amber box is the heart of learning. It receives the error and computes how to adjust each weight so that next time the error is smaller:

```text
w ← w − η · ∂error/∂w
```

In plain words: the error depends on the weights (changing a weight changes the prediction, which changes the error). The gradient `∂error/∂w` tells you which direction increases the error; the optimizer pushes the weight in the opposite direction. The number `η` (eta) is the **learning rate** — how big each step is:

- Large `η` → learns fast, but can overshoot;
- Small `η` → learns slowly, but accurately.

In this example, since `ŷ = 0.4` came out below `y = 1`, the optimizer increases the weights (especially for the inputs that were `1` in that example) so the next prediction will be higher. The upward orange arrow `"nuevos w, b / new w, b"` going back to the neuron is that update: all 4 parameters change a little.

This mechanism, applied across many layers, is called **backpropagation** — the exact same algorithm that trains LLMs.

## Step 7 — REPEAT / EPOCHS

The lower-right purple box: that cycle — `example → prediction → error → update` — is repeated for every row in the dataset. One full pass through all the rows is called an **epoch**. Many epochs are run (dozens, thousands) until the error stops improving: that is **convergence**.

It is like studying with flashcards: one full pass through all cards = one epoch; with each pass, you make fewer mistakes.

## Step 8 — TRAINED NEURON (Convergence)

The lower-left green box: when the error converges, the resulting weights are the learned values:

```text
w₁ = 2.0   w₂ = 1.5   w₃ = 3.0   b = −2.5
```

Exact match with the values we used "by hand" in the first diagram — the difference is that here they emerged from the data, rather than being chosen by a human. The `"converge / converges"` arrow marks the end of training: the neuron is now ready for **inference** — deciding on new cases it has never seen in the dataset.

## The Full Loop, Summarized

```text
         ┌──────────────────────────────────────────┐
         │                                          │
         ▼                                          │
DATASET → random weights → NEURON predicts ŷ → LOSS measures error
                                                    │
                       OPTIMIZER adjusts w,b ←──────┘
                               │
                               ▼ (×N epochs)
                      TRAINED NEURON → inference
```

## The Two Phases of a Neuron's Life

| Aspect | Training | Inference |
| :--- | :--- | :--- |
| **What happens** | Weights are adjusted | Weights are frozen |
| **What is needed** | Dataset with true answers (`y`) | Only the new situation (`xᵢ`) |
| **What comes out** | Final weights | The decision `ŷ` |
| **Cost** | High (thousands of iterations) | Low (a single calculation) |

> **In one sentence:** training is a loop where the neuron predicts, gets it wrong, measures how wrong it was, and nudges its weights slightly — repeated thousands of times until its 4 parameters reflect the hidden patterns in your past decisions.

**And the connection to large-scale AI:** an LLM runs this exact same loop, except the "dataset" is billions of texts and the "parameters" are billions or trillions of weights instead of 4.

---

## Most Common Optimization Functions (Optimizers), in Historical Order

All of them are variants of the gradient descent shown in the diagram.

### Foundational

| Optimizer | How It Works | Notes |
| :--- | :--- | :--- |
| **Batch Gradient Descent (BGD)** | Computes the gradient over the ENTIRE dataset before each step | Didactic; impractical with millions of examples (very slow per step). |
| **Stochastic Gradient Descent (SGD)** | One example (or mini-batch) per step | The classic workhorse: noisy, yet fast and generalizes well. Today "SGD" almost always means mini-batch SGD. |
| **SGD + Momentum** | Accumulates "velocity": averages recent gradients to avoid zigzagging | Accelerates through elongated valleys and smooths SGD noise. Typical momentum value is `0.9`. |
| **Nesterov (NAG)** | Momentum with "look-ahead": evaluates the gradient where velocity is taking you | Refinement of momentum; slightly better convergence. |

### Adaptive (Adjust Learning Rate Per Parameter)

| Optimizer | How It Works | Notes |
| :--- | :--- | :--- |
| **AdaGrad** | Each parameter gets its own learning rate, shrinking with accumulated gradients | Good for sparse data (rare features). Problem: the learning rate dies → stalls on long training runs. |
| **RMSProp** | Like AdaGrad, but with an exponential moving average of accumulated gradients (does not grow forever) | Fixes AdaGrad's dying learning rate; classic in RNNs. |
| **Adadelta** | Variant of RMSProp that also removes the manual global learning rate | Historical; rarely used today. |
| **Adam (Adaptive Moment Estimation)** | Combines Momentum + RMSProp: tracks mean (1st moment) and variance (2nd moment) of the gradient, with bias correction | The universal standard since 2015: default starting point for almost everything. Converges fast and is robust. |
| **AdamW** | Adam + decoupled weight decay (regularization is not mixed with adaptation) | The real standard in LLMs and Transformers: GPT, BERT, and LLaMA are trained with AdamW. |

### State of the Art / Specialized

| Optimizer | How It Works | Notes |
| :--- | :--- | :--- |
| **LAMB** | Layer-wise adapted Adam (normalizes the step by each layer's weight norm) | Enables training with gigantic batches (e.g., BERT in 76 min). |
| **Lion (2023, Google)** | Uses only the sign of the averaged gradient: simpler and lower memory than Adam | Modern alternative for vision / diffusion models. |
| **Adafactor** | Memory-reduced Adam (factorizes the 2nd moment) | Huge models where optimizer memory matters (T5, some LLMs). |
| **Shampoo / SOAP / Muon** | Approximate "second-order" optimizer family: uses the geometry of the gradient matrix | Current frontier in LLM training; faster per step, but more complex. |

### One-Line Summary

```text
Didactic            → Batch GD
Classic robust      → SGD + Momentum
Universal default   → Adam / AdamW  (LLMs → AdamW almost always)
Low memory          → Adafactor
LLM frontier        → Shampoo / Muon
```

**The key intuition:** all of them solve the exact same problem — *"adjust `w` in the direction that lowers the error"* — but they differ in two choices: **what data** you compute the gradient on (full dataset vs. mini-batches) and **what gradient history** you remember (none → SGD; velocity → momentum; variance → RMSProp/Adam; matrix structure → Shampoo).

**For your vacation neuron:** with 4 parameters and 6 examples, simple Batch Gradient Descent is plenty — the error converges in just a few iterations. Adam is only justified when there are millions of parameters and complex error landscapes.

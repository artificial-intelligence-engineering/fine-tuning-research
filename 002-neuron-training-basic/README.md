# Perceptron Training, Explained Piece by Piece

![Perceptron Training](./images/entrenamiento_perceptron.png)

Here is the training diagram explained piece by piece, following the 8 numbered steps.

## The Problem It Solves

In the first diagram, the neuron already "knew" how to decide because we gave it the weights by hand (`w₁ = 2.0`, `w₂ = 1.5`, `w₃ = 3.0`, `b = −2.5`). The question this second diagram answers is: **where do those numbers come from?** Answer: from **training** — an automatic loop where the neuron starts knowing nothing and keeps adjusting its 4 parameters until its predictions match reality.

## Types of Machine Learning (Where Does This Perceptron Fit?)

Before diving into the 8 training steps, it helps to place this exercise on the map of Machine Learning paradigms. Models generally learn in one of four ways:

1. **Supervised Learning *(used here in `002`)*:** The model learns from labeled examples `(x, y)`—every input `x` comes paired with its known true answer `y`. The model makes a prediction `ŷ`, measures the error against `y`, and adjusts its parameters.
   - *Two main flavors:* **Classification** (predicting discrete categories like `VACATION` vs. `STAY HOME`) and **Regression** (predicting continuous numbers like a house price).
2. **Unsupervised Learning:** The model receives **only** inputs `x`, with no `y` labels at all. Its goal is to discover hidden structure, groupings, or patterns in the data (e.g., customer segmentation via *clustering*, or dimensionality reduction like PCA).
3. **Self-Supervised Learning:** No human-written labels are needed; the supervision signal is generated automatically from the data itself. For example, LLMs are pre-trained by hiding the next word in a sentence and learning to predict it from the preceding words.
4. **Reinforcement Learning (RL):** An agent interacts with an environment, tries actions, and learns from **rewards or penalties** rather than explicit `(x, y)` answer keys (e.g., game-playing AI, robotics, and aligning LLMs with human preferences via RLHF).

| Paradigm | Training Data | Goal | Classic Example | Where in This Repo |
| :--- | :--- | :--- | :--- | :--- |
| **Supervised Learning** | Labeled pairs `(x, y)` | Predict `y` from `x` | Spam filter, vacation decision | **`002`**, `004`, `fine-tuning-classification`, `fine-tuning-SFT` |
| **Unsupervised Learning** | Unlabeled inputs `x` only | Find clusters or structure | Customer grouping (k-means), PCA | — |
| **Self-Supervised Learning** | Raw data (labels derived from `x`) | Predict masked/next part of data | Next-token prediction in LLMs | Foundation model pre-training |
| **Reinforcement Learning** | States, actions, rewards | Maximize cumulative reward | AlphaGo, RLHF alignment | LLM post-training / alignment |

> **What we are doing in `002`:** Because [`dataset.csv`](./dataset.csv) pairs each situation `(x₁, x₂, x₃)` with a known outcome `y_true` (`1` or `0`), this perceptron is a textbook example of **Supervised Learning — Binary Classification**. If we removed the `y_true` column, the neuron could no longer learn whether to go on vacation; we would be in unsupervised territory (for instance, grouping similar trip situations together without knowing the outcome).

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

---

## Pure Python Implementation (Modular Pipeline)

The entire 8-step training pipeline is implemented in pure Python (standard library only: `csv`, `math`, `random`, `pathlib`) with one module per phase and an orchestrator script:

| File | Role in the Pipeline |
| :--- | :--- |
| [`dataset.csv`](./dataset.csv) | Separate training dataset with the 6 past decisions (`x1_money, x2_weather, x3_partner, y_true`). |
| [`step1_dataset.py`](./step1_dataset.py) | **Step 1:** Loads `dataset.csv` into `((x1, x2, x3), y_true)` tuples. |
| [`step2_initialize.py`](./step2_initialize.py) | **Step 2:** Initializes `w1, w2, w3, b` (defaults to the diagram's `0.3, -0.7, 0.1, 0.0`, or random weights). |
| [`step3_neuron.py`](./step3_neuron.py) | **Step 3:** Core perceptron math (`weighted_sum`, `sigmoid`, `sigmoid_derivative`). |
| [`step4_predict.py`](./step4_predict.py) | **Step 4:** Forward pass computing `(z, y_hat)`. |
| [`step5_loss.py`](./step5_loss.py) | **Step 5:** Squared error `(y_hat - y_true)^2` and epoch Mean Squared Error (MSE). |
| [`step6_optimizer.py`](./step6_optimizer.py) | **Step 6:** Computes gradients via the chain rule and applies `w <- w - eta * d_error/d_w`. |
| [`step7_trainer.py`](./step7_trainer.py) | **Step 7:** Runs the Batch Gradient Descent loop over epochs until convergence or `max_epochs`, and saves the learned parameters via `save_model()`. |
| [`step8_inference.py`](./step8_inference.py) | **Step 8:** Loads the trained parameters from `model.json` via `load_model()` and evaluates the four benchmark vacation scenarios (can also be run standalone). |
| [`model.json`](./model.json) | Persisted model artifact (`weights` and `bias`) generated after training. |
| [`main.py`](./main.py) | Orchestrates Steps 1–8 end-to-end, saves `model.json`, and prints training progress and final predictions. |

### Running the Pipeline

```bash
python3 main.py
```

Or, once `model.json` has been generated, run inference standalone without retraining:

```bash
python3 step8_inference.py
```

Expected output:

```text
[Step 1] Loaded 6 training examples from dataset.csv
[Step 2] Initial parameters: w1=0.30, w2=-0.70, w3=0.10, b=0.00
[Steps 3-5] Before training on (1, 1, 1) (y=1): z=-0.30, y_hat=0.43, error=0.3300

[Steps 6-7] Training with Batch Gradient Descent (lr=0.5)...
  Epoch    1 | MSE = 0.267357
  Epoch  500 | MSE = 0.043655
  Epoch 1000 | MSE = 0.024129
  ...
  Epoch 5000 | MSE = 0.004357

[Step 8] Learned parameters: w1=4.65, w2=4.65, w3=9.87, b=-7.03

Scenario                       Inputs            z   y_hat  Decision
------------------------------------------------------------------------
Everything in favor            (1, 1, 1)     12.14    1.00  VACATION
Money + weather, partner no    (1, 1, 0)      2.27    0.91  VACATION
Only partner wants to go       (0, 0, 1)      2.84    0.94  VACATION
Nothing in favor               (0, 0, 0)     -7.03    0.00  STAY HOME
```

### Design Decision: Batch GD vs. SGD

In [`step7_trainer.py`](./step7_trainer.py), we chose **Batch Gradient Descent (Batch GD)** over **Stochastic Gradient Descent (SGD)**. The difference is how often the weights (`w₁, w₂, w₃, b`) are updated inside each epoch:

- **Batch GD (used here):** Processes **all** rows in `dataset.csv` (all 6 examples), averages their gradients, and performs **1 parameter update per epoch**.
  - *Pros:* Smooth, deterministic, monotonically decreasing MSE curve.
  - *Cons:* Impractical on large datasets (millions of rows) because each step requires a full pass.
- **SGD / Mini-batch SGD:** Updates the parameters **after every single row** (or after each small mini-batch of rows), performing `N` updates per epoch.
  - *Pros:* Much faster on large datasets; gradient noise helps escape shallow local minima.
  - *Cons:* The loss curve zigzags slightly from step to step rather than descending smoothly.

**Why Batch GD here:** With only 6 training examples and 4 parameters, a full pass takes microseconds, and Batch GD lets you observe a clean, predictable convergence curve across epochs. In real-world deep learning and LLM training, **mini-batch SGD** (typically paired with AdamW) is always used instead.

### About `model.json`

[`model.json`](./model.json) is the **output artifact** of training, storing the converged `weights` and `bias`:

- **Initial weights are not read from `model.json`:** every run of `python3 main.py` starts fresh from `initialize_parameters()` in [`step2_initialize.py`](./step2_initialize.py) (`w₁=0.3, w₂=-0.7, w₃=0.1, b=0.0`) and **overwrites** `model.json` once training finishes.
- **Pre-populated in the repo:** committing the trained `model.json` allows you to run standalone inference (`python3 step8_inference.py`) right away without having to run `main.py` first.
- **Is `model.json` a checkpoint?** In practice, yes — it is the **final inference checkpoint** (a snapshot of the learned model weights at epoch 5000). Strictly speaking in deep learning / LLM terminology, a full **training checkpoint** also saves the optimizer state (e.g., AdamW moments), epoch/step counter, and learning-rate scheduler so training can resume mid-run; because `model.json` stores only `weights` and `bias`, it is more precisely a **final model weights** file (though with stateless Batch GD, loading those weights would also suffice to resume training).





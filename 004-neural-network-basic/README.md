# Why We Need a Neural Network: Beyond a Single Neuron

![Multi-Layer Neural Network (MLP)](./images/neural_network_mlp.png)

**Core question:** *What happens when a decision can no longer be expressed as a single weighted sum?*

In [`001-neuron-basic`](../001-neuron-basic/README.md), a single neuron combines **money**, **weather**, and **partner's preference** into one weighted sum. In [`002-neuron-training-basic`](../002-neuron-training-basic/README.md), it learns those 4 parameters from data. Here in `004-neural-network-basic`, we keep the exact same three inputs, but introduce a rule that **combines conditions**—and proves why a single neuron hits a mathematical wall.

---

## 1. A More Interesting Problem (Combined Conditions)

Suppose we invent this decision rule for learning purposes (not real travel advice):

- **If the weather is good**, we go **if we have money**.
- **If the weather is bad**, we go **if our partner wants to go** (for instance, a low-cost getaway).

This rule preserves the 6 examples from `002` and adds the 2 missing binary combinations to complete all 8 possible cases:

| Money (`x₁`) | Good Weather (`x₂`) | Partner Wants to Go (`x₃`) | Decision (`y`) | Note |
| :---: | :---: | :---: | :---: | :--- |
| `0` | `0` | `0` | **No** (`0`) | |
| `0` | `0` | `1` | **Yes** (`1`) | |
| `0` | `1` | `0` | **No** (`0`) | |
| `0` | `1` | `1` | **No** (`0`) | ← new |
| `1` | `0` | `0` | **No** (`0`) | |
| `1` | `0` | `1` | **Yes** (`1`) | ← new |
| `1` | `1` | `0` | **Yes** (`1`) | |
| `1` | `1` | `1` | **Yes** (`1`) | |

**Why this matters:** with these 8 examples, a single linear neuron with sigmoid and a threshold **cannot** classify every row correctly. A multi-layer neural network with hidden layers **can**. Thus, adding extra layers has a clear mathematical reason—we are not adding complexity just for its own sake.

---

## 2. Why a Single Neuron Fails: The Contradiction

A single neuron computes:

```text
z = money · w₁ + weather · w₂ + partner · w₃ + b
```

Because `sigmoid(z) ≥ 0.5` is equivalent to `z ≥ 0`, the decision rule simplifies to:

```text
z ≥ 0  → Go (Yes)
z < 0  → Stay home (No)
```

Notice what this forces: **each input has a single fixed weight**. If `w₂` is positive, good weather *always* increases `z`. If `w₂` is negative, good weather *always* decreases `z`.

Now look at two pairs from our 8-row dataset:

### Case A: No money (`x₁ = 0`), partner wants to go (`x₃ = 1`)

- Bad weather `(0, 0, 1)` → **Yes**
- Good weather `(0, 1, 1)` → **No** *(new example)*

The only input that changes is weather (`x₂`). To flip the decision from **Yes** to **No**, the neuron needs `w₂ < 0`.

### Case B: Have money (`x₁ = 1`), partner does not want to go (`x₃ = 0`)

- Bad weather `(1, 0, 0)` → **No**
- Good weather `(1, 1, 0)` → **Yes**

Again, only weather (`x₂`) changes. But now, to flip from **No** to **Yes**, the neuron needs `w₂ > 0`.

### The Contradiction

A single neuron has only **one** weight `w₂` for weather:

- Case A requires `w₂ < 0`
- Case B requires `w₂ > 0`

It cannot satisfy both at the same time. Adjusting the other weights or training for more epochs will never resolve this contradiction—the incompatibility is already introduced the moment we add `(0, 1, 1) → No` to the original dataset.

---

## 3. Connection to XOR and Minsky & Papert (1969)

This limitation is the classic **XOR problem** highlighted by Marvin Minsky and Seymour Papert (*Perceptrons*, 1969), which famously showed that a single neural unit cannot compute simple non-linearly separable functions—contributing to the first "AI winter" (roughly 1969–1986) before multi-layer backpropagation gained traction.

### The 2-Input XOR Truth Table

| Input A | Input B | XOR Output |
| :---: | :---: | :---: |
| `0` | `0` | `0` |
| `0` | `1` | `1` |
| `1` | `0` | `1` |
| `1` | `1` | `0` |

On a 2D plane, `(0, 0)` and `(1, 1)` output `0`, while `(0, 1)` and `(1, 0)` output `1`. No single straight line (`w₁x₁ + w₂x₂ + b = 0`) can separate the two classes.

### The Exact Same Geometry in Our Vacation Dataset

Look at these four rows from our table:

| Money | Weather | Partner | Decision |
| :---: | :---: | :---: | :---: |
| `0` | `0` | `1` | **Yes** |
| `1` | `1` | `0` | **Yes** |
| `1` | `0` | `0` | **No** |
| `0` | `1` | `1` | **No** |

- The midpoint of the two **Yes** points is `(0.5, 0.5, 0.5)`.
- The midpoint of the two **No** points is **also** `(0.5, 0.5, 0.5)`.

Because the two classes share the same geometric center, no single plane can place both **Yes** cases on one side and both **No** cases on the other. In fact, across these four rows `partner = 1 − money`; looking only at `(money, weather)` yields `00→1, 01→0, 10→0, 11→1`, which is **XNOR** (the inverse of XOR).

Our full rule acts as a **selector** (*if good weather, decide by money; else, decide by partner*), and it carries that exact same non-linear geometric barrier.

---

## 4. How a Hidden Layer Solves It

Instead of asking a single neuron to make the entire decision at once, we split the work across layers:

```text
                           ┌─► Neuron A: (money AND good weather) ──┐
money   ───────────────────┤                                        ├──► Output: (A OR B)
weather ───────────────────┤                                        │
partner ───────────────────┴─► Neuron B: (partner AND bad weather) ─┘
```

Each hidden neuron learns an intermediate condition:

- **Neuron A** detects *"have money AND good weather"*.
- **Neuron B** detects *"partner wants to go AND bad weather"*.
- **Output neuron** returns **Yes** if `A` OR `B` fires.

Checking the four conflicting cases:

| Situation | `A` (money & good weather) | `B` (partner & bad weather) | Output (`A OR B`) |
| :--- | :---: | :---: | :---: |
| `(0, 0, 1)` | No | Yes | **Yes** |
| `(0, 1, 1)` | No | No | **No** |
| `(1, 0, 0)` | No | No | **No** |
| `(1, 1, 0)` | Yes | No | **Yes** |

Thanks to **non-linear activations** between layers, the meaning of weather can now change depending on context.

> **Design note:** A single hidden layer is already enough to solve XOR and this rule. We can also use two hidden layers in `004` to demonstrate how deeper layers compose representations—not because XOR requires two hidden layers. Also note that a neural network is not the *only* way to solve this: an `if/else` rule, a decision tree, or manually engineered interaction features would work too, but a hidden-layer network learns those intermediate features automatically from data.

---

## 5. Why Straight Lines Fail: Linear vs. Curved Decision Boundaries

To classify data, a model draws **decision boundaries**—invisible dividing lines (or surfaces) that separate one category from another.

When the training data is arranged cleanly into uniform groups or distinct clusters, **linear functions** work well because straight lines are enough to separate every category:

![Linear Decision Boundaries](./images/linear_decision_boundaries.png)

However, real-world data is rarely that tidy. Imagine a dataset arranged in a **spiral** with three intertwined arms (yellow/orange, red, and gray circles). No matter how you tilt or shift straight lines, **linear functions cannot draw boundaries that follow the spiral**—many points always end up on the wrong side:

![Spiral Dataset with Linear Decision Boundaries](./images/spiral_linear_boundaries.png)

To solve this, we stack multiple layers of neurons together to form a **Deep Neural Network (DNN)**:

![Deep Neural Network Architecture](./images/deep_neural_network_layers.png)

Thanks to these stacked layers and their non-linear activations, the network can **bend the decision boundaries into smooth curves** instead of straight lines—wrapping cleanly around each arm of the spiral:

![Spiral Dataset with Curved Decision Boundaries](./images/spiral_curved_boundaries.png)

That is the fundamental reason why we add multiple layers of neurons in Deep Neural Networks: **each layer transforms the data so the network can carve curved, flexible decision boundaries** that a single linear neuron could never draw.

---

## 6. Proposed Multi-Layer Architecture (35 Parameters)

A small feed-forward network (MLP) for `004` repeats the exact same neuron from `001`, stacked in layers so the output of one layer becomes the input to the next:

- **Input layer (3 features):** `money`, `weather`, `partner` (no learned weights).
- **Hidden layer 1 (4 neurons, ReLU):** `3 × 4 weights + 4 biases = 16 parameters`.
- **Hidden layer 2 (3 neurons, ReLU):** `4 × 3 weights + 3 biases = 15 parameters`.
- **Output layer (1 neuron, Sigmoid):** `3 weights + 1 bias = 4 parameters`.

**Total: 35 parameters** (compared to 4 parameters in the single-neuron model).

### Why Non-Linear Activations Matter

Hidden layers use **ReLU** (`max(0, z)`), and the output layer uses **Sigmoid** (`1 / (1 + e⁻ᶻ)`). Non-linearities are essential: if every layer were purely linear, stacking multiple layers would mathematically collapse into a single linear transformation—bringing us right back to the single-neuron limitation.

*(In practice, hidden neurons do not necessarily isolate clean human-readable rules like "Neuron A = money & weather"; the representation is learned jointly across all 35 parameters.)*

---

## 7. Training & Comparison Plan

Keeping the pure-Python approach from [`002-neuron-training-basic`](../002-neuron-training-basic/README.md), training a multi-layer network follows the same core loop:

1. Load the 8 training examples.
2. Initialize weights and biases with a reproducible random seed.
3. Run the **forward pass** through all layers (Input → Hidden 1 → Hidden 2 → Output).
4. Compute the **loss** (starting with MSE for continuity with `002`, and optionally comparing against binary cross-entropy).
5. Propagate the error backward through every layer (**backpropagation**).
6. Update all 35 parameters with gradient descent and repeat across epochs *(experimenting with initialization and learning rate, since having the capacity to represent a rule does not guarantee every random run converges)*.

### Expected Comparison

| Model | Observation on the 8-Row Dataset |
| :--- | :--- |
| **Single Neuron (4 parameters)** | Cannot classify all 8 cases without error (hits the linear separability limit). |
| **2-Hidden-Layer Network (35 parameters)** | Has the capacity to learn the combined rule and classify all 8 cases accurately. |

> **Caveat:** Because there are only 8 possible binary combinations of 3 inputs, getting 8/8 right demonstrates that the network **memorized/learned this toy truth table**—not that it generalizes to unseen real-world data. Inspecting the activations at each layer during a prediction will show that a neural network is not an alien black box: it is simply the neuron we already know, connected in layers and trained jointly.

---

## Pure Python Implementation (Modular Pipeline)

Following the exact modular structure of [`002-neuron-training-basic`](../002-neuron-training-basic/README.md), the entire comparison and backpropagation pipeline is implemented in pure Python (standard library only: `csv`, `json`, `math`, `random`, `pathlib`):

| File | Role in the Pipeline |
| :--- | :--- |
| [`dataset.csv`](./dataset.csv) | 8-row combined-condition dataset (`x1_money, x2_weather, x3_partner, y_true`). |
| [`step1_dataset.py`](./step1_dataset.py) | **Step 1:** Loads `dataset.csv` into `((x1, x2, x3), y_true)` tuples. |
| [`step2_initialize.py`](./step2_initialize.py) | **Step 2:** Initializes the `3 → 4 (ReLU) → 3 (ReLU) → 1 (Sigmoid)` network (35 parameters) with He/Xavier scaling and a fixed seed (`seed=7`). |
| [`step3_network.py`](./step3_network.py) | **Step 3:** Core math (`relu`, `relu_derivative`, `sigmoid`, `sigmoid_derivative`, `dense_forward`). |
| [`step4_predict.py`](./step4_predict.py) | **Step 4:** Runs `forward_pass` through all layers, returning `y_hat` and intermediate `(inputs, zs, acts)` caches. |
| [`step5_loss.py`](./step5_loss.py) | **Step 5:** Squared error `(y_hat - y_true)^2` and epoch Mean Squared Error (MSE). |
| [`step6_optimizer.py`](./step6_optimizer.py) | **Step 6:** Multi-layer `backpropagate` and `apply_gradient_descent`. |
| [`step7_trainer.py`](./step7_trainer.py) | **Step 7:** Batch Gradient Descent training loop (`train_network`) and checkpoint persistence (`save_model`). |
| [`step8_inference.py`](./step8_inference.py) | **Step 8:** Loads `model.json` (`load_model`), evaluates all 8 truth-table cases, and prints layer-by-layer activations (can also run standalone). |
| [`model.json`](./model.json) | Persisted inference checkpoint storing the trained weights and biases for all 3 layers (35 parameters). |
| [`main.py`](./main.py) | Orchestrates Steps 1–8: first trains a 4-parameter single neuron baseline (showing it gets stuck at `6/8`), then trains the 35-parameter MLP to `8/8` and saves `model.json`. |

### Running the Pipeline

```bash
python3 main.py
```

Expected output:

```text
[Step 1] Loaded 8 training examples from dataset.csv

[Baseline - Single Neuron (4 params)] Final MSE=0.1253 | Accuracy=6/8

[Steps 2-7] Training 3 -> 4 (ReLU) -> 3 (ReLU) -> 1 (Sigmoid) (35 params)...
  Epoch    1 | MSE = 0.250848
  Epoch  704 | MSE = 0.000998

[Step 8] Saved trained network checkpoint to model.json

Inputs (M, W, P)    True    y_hat   Pred  Match
----------------------------------------------------
(0, 0, 0)              0   0.0501     No  OK
(0, 0, 1)              1   0.9696    Yes  OK
(0, 1, 0)              0   0.0129     No  OK
(0, 1, 1)              0   0.0260     No  OK
(1, 0, 0)              0   0.0501     No  OK
(1, 0, 1)              1   0.9950    Yes  OK
(1, 1, 0)              1   0.9659    Yes  OK
(1, 1, 1)              1   0.9999    Yes  OK

Accuracy: 8/8 cases classified correctly

Layer activations for (0, 1, 1) (good weather, partner yes, no money -> y_hat=0.0260):
  Layer 1 output: [1.76, 0.0, 2.259, 1.45]
  Layer 2 output: [0.165, 0.0, 1.71]
  Layer 3 output: [0.026]
```

Once `model.json` exists, you can also run inference standalone without retraining:

```bash
python3 step8_inference.py
```


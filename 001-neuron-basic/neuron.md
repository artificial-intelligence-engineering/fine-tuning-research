# The Neuron, Explained Simply

![Artificial Neuron — Perceptron](./images/neurona.png)

A neuron is a tiny decision-making machine. It does not reason, and it does not "understand" anything: it simply performs a mathematical operation — a weighted sum — and turns the result into a yes or a no.

## Step 1: Inputs (Features)

Each situation is translated into numbers. Here there are three yes/no questions, encoded as `1` (yes) or `0` (no):

```text
x₁ = Do I have enough money?            → 1 yes, 0 no
x₂ = Is the weather good at destination? → 1 yes, 0 no
x₃ = Does my partner want to go?         → 1 yes, 0 no
```

This step is key: the neuron only sees numbers. All the "intelligence" in AI systems begins by turning real-world things (text, images, decisions) into numbers.

## Step 2: Weights

Not all reasons matter equally. Each input is multiplied by a weight, which represents how much that reason counts toward the decision:

```text
w₁ = 2.0  → money matters
w₂ = 1.5  → weather matters, but less
w₃ = 3.0  → what my partner wants carries the most weight
```

The weight is the "learned" part: if in the past trips always depended on whether the partner wanted to go, the neuron would end up with a high `w₃`. Weights encode experience.

## Step 3: Bias

The bias `b` is an extra number that is always added, without being multiplied by anything. It represents the neuron's prior predisposition before looking at the inputs:

```text
b = −2.5  → this neuron is "cautious": it starts negative,
            so it needs evidence to be convinced
```

A positive bias would make the neuron more willing to say "yes"; a very negative one makes it demanding.

## Step 4: Weighted Sum

Everything is combined into a single score called `z`:

```text
z = x₁·w₁ + x₂·w₂ + x₃·w₃ + b
```

Example — money yes, weather yes, partner no:

```text
z = 1·2.0 + 1·1.5 + 0·3.0 + (−2.5) = 1.0
```

The higher `z` is, the more in favor the neuron is of going on vacation.

## Step 5: Activation Function

`z` can be any number (`−∞` to `+∞`), but the final decision needs to be something interpretable. The activation function `σ` squashes it into the `0–1` range:

```text
σ(z) → probability between 0 and 1
```

With sigmoid, `z = 1.0` becomes `ŷ ≈ 0.73`. Another simpler option is the step function: if `z > 0` it returns `1`, otherwise it returns `0` — that was the one used in the original 1957 perceptron.

## Step 6: Decision (Output)

```text
ŷ ≈ 0.73  →  a 73% "conviction" that I should go
```

With a threshold at `0.5`: if `ŷ ≥ 0.5` → **VACATION**; if `ŷ < 0.5` → **STAY HOME**.

## Putting It All Together, with Four Situations

| Situation | Calculation | `z` | `ŷ` | Decision |
| :--- | :--- | :---: | :---: | :--- |
| Everything in favor `(1, 1, 1)` | `2.0 + 1.5 + 3.0 − 2.5` | `4.0` | `0.98` | **VACATION** |
| Money + weather, partner no `(1, 1, 0)` | `2.0 + 1.5 + 0 − 2.5` | `1.0` | `0.73` | **VACATION** (just enough) |
| Only partner wants to go `(0, 0, 1)` | `0 + 0 + 3.0 − 2.5` | `0.5` | `0.62` | **VACATION** (undecided) |
| Nothing in favor `(0, 0, 0)` | `−2.5` | `−2.5` | `0.08` | **STAY HOME** |

## The Key Takeaways

- **The perceptron is the red block in the diagram:** the weighted sum + the activation. It is the minimal unit of a neural network.
- **It has 4 parameters (`w₁`, `w₂`, `w₃`, `b`):** these are the only values that change during learning. Everything else (the inputs, the formula, the `σ` function) is fixed.
- **Learning = adjusting the 4 numbers:** if the neuron gets it wrong (it said "stay home" when I actually went), the weights are nudged slightly. Repeated thousands of times across many examples, it finds the weights that best predict reality.
- **A single neuron only makes a linear split of the decision space** — it separates "favorable cases" from "unfavorable cases" with a rule like "more positive weight than negative." It cannot capture rules like "I only go if A happens and B does not at the same time" (the famous XOR problem). For that, you need multiple neurons connected in layers: a neural network.
- **An LLM is this exact same thing, scaled up massively:** instead of 3 inputs and 4 parameters, it has billions or trillions of weights distributed across thousands of neurons organized in layers. The basic idea — summing weighted inputs and passing through an activation — is exactly the same.

> **In one sentence:** the neuron turns each reason into a number, scores each one with a learned weight, adds them together with its predisposition (bias), and if the score crosses the threshold, it says yes.

---

## Most Common Activation Functions, Grouped by Where They Are Used

### Historical / Classical

| Activation | Output Range | Formula / Behavior | Notes |
| :--- | :---: | :--- | :--- |
| **Step** | `0` or `1` | If `z > 0 → 1`, else `0` | Used in the original perceptron (1957). Historical only: non-differentiable, cannot be used with gradient descent. |
| **Sigmoid (`σ`)** | `0` to `1` | Squashes `z` into an S-curve: `σ(z) = 1 / (1 + e⁻ᶻ)` | Output layer for binary classification (like our vacation neuron). Problem: vanishing gradient in deep networks — when `z` is very large or very small, the slope `≈ 0` and learning stalls. |
| **Tanh** | `−1` to `1` | Zero-centered sigmoid | Better than sigmoid for older hidden layers (zero-centered outputs); same vanishing gradient issue. Classic in RNNs/LSTMs. |

### Dominant in Deep Networks

| Activation | Output Range | Formula / Behavior | Notes |
| :--- | :---: | :--- | :--- |
| **ReLU (Rectified Linear Unit)** | `0` to `∞` | `max(0, z)`: if `z > 0` passes through, else `0` | Default standard since ~2012 (AlexNet). Cheap, avoids vanishing gradient for `z > 0`, trains fast. Flaw: "dying" neurons (if `z` is always `< 0`, it never activates). |
| **Leaky ReLU** | `−∞` to `∞` | Like ReLU, but with a small slope for `z < 0` (e.g. `0.01·z`) | Fixes ReLU's dying neurons. |
| **GELU (Gaussian Error Linear Unit)** | `≈` smoothed ReLU | Weights `z` by a Gaussian probability | Standard in Transformers: used by BERT, GPT, ViT. Like ReLU, but with a smooth curve around `0`. |
| **Swish / SiLU** | `≈` smoothed ReLU | `z · σ(z)` | Google's alternative to GELU; used in EfficientNet and some LLM variants. |
| **SwiGLU / GeGLU** | "gated" variants | Combines Swish/GELU with a multiplicative gate | Used by modern LLMs: LLaMA, PaLM, and Mistral use SwiGLU in their feed-forward layers. |

### Output Layers by Problem Type

| Activation | Output | Use Case |
| :--- | :---: | :--- |
| **Sigmoid** | `0–1` | Binary or multi-label classification (each output is an independent probability). |
| **Softmax** | Vector summing to `1` | Mutually exclusive multi-class classification (only one right answer). Turns logits into probabilities distributed across classes. |
| **Linear / Identity** | Any number | Regression (predicting a continuous value, e.g. a price). |

### One-Line Summary

```text
Classic Perceptron   → Step
1990s–2000s Networks → Sigmoid / Tanh
2010s Networks (CNNs)→ ReLU (+ Leaky variants)
Transformers / LLMs  → GELU, SwiGLU
Output Layer         → Sigmoid (binary), Softmax (multi-class), Linear (regression)
```

**Why the choice matters:** the activation decides whether the gradient can flow backward during training (as shown in the training diagram). Sigmoid and tanh saturate — which is why ReLU and its family (GELU, SwiGLU) dominate in deep networks: they preserve a useful slope and make it possible to train hundreds of layers.

**For your vacation neuron:** sigmoid was the right choice — it turns `z` into an interpretable probability for a binary decision. If you had used ReLU, `ŷ` could come out as `4.0` instead of `0.98`, with no clear threshold.

---

## Pure Python Implementation (`neuron.py`)

You can run this exact neuron without any external libraries (only Python's built-in `math` module) in [`neuron.py`](./neuron.py).

### How the Code Maps to the Diagram

- **Parameters (`WEIGHTS`, `BIAS`, `THRESHOLD`):** Hardcodes the 4 learned parameters (`w₁ = 2.0`, `w₂ = 1.5`, `w₃ = 3.0`, `b = -2.5`) and the `0.5` decision threshold.
- **`weighted_sum(inputs, weights, bias)`:** Computes `z = x₁·w₁ + x₂·w₂ + x₃·w₃ + b` using `zip` and `sum`.
- **`sigmoid(z)`:** Applies `1.0 / (1.0 + math.exp(-z))` to squash `z` into a probability between `0` and `1`.
- **`predict(inputs)`:** Runs the weighted sum + sigmoid activation and compares `ŷ >= 0.5` to return `(z, y_hat, decision)`.
- **`main()`:** Evaluates the four vacation scenarios from the table above and prints the results.

### Running the Example

```bash
python3 neuron.py
```

Expected output:

```text
Scenario                       Inputs           z   y_hat  Decision
----------------------------------------------------------------------
Everything in favor            (1, 1, 1)      4.0    0.98  VACATION
Money + weather, partner no    (1, 1, 0)      1.0    0.73  VACATION
Only partner wants to go       (0, 0, 1)      0.5    0.62  VACATION
Nothing in favor               (0, 0, 0)     -2.5    0.08  STAY HOME
```


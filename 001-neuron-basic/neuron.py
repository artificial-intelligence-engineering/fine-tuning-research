"""Pure Python implementation of the artificial neuron (perceptron) from README.md.

Uses only the Python standard library (zero external dependencies).
"""

import math

# Learned parameters (weights and bias)
WEIGHTS = (2.0, 1.5, 3.0)  # w1: money, w2: weather, w3: partner
BIAS = -2.5
THRESHOLD = 0.5


def sigmoid(z: float) -> float:
    """Squash any real number z into the (0, 1) probability range."""
    return 1.0 / (1.0 + math.exp(-z))


def weighted_sum(inputs: tuple[int, int, int], weights: tuple[float, float, float], bias: float) -> float:
    """Compute z = x1*w1 + x2*w2 + x3*w3 + b."""
    return sum(x * w for x, w in zip(inputs, weights)) + bias


def predict(inputs: tuple[int, int, int]) -> tuple[float, float, str]:
    """Return (z, y_hat, decision) for a binary input tuple (money, weather, partner)."""
    z = weighted_sum(inputs, WEIGHTS, BIAS)
    y_hat = sigmoid(z)
    decision = "VACATION" if y_hat >= THRESHOLD else "STAY HOME"
    return z, y_hat, decision


def main() -> None:
    scenarios = [
        ("Everything in favor", (1, 1, 1)),
        ("Money + weather, partner no", (1, 1, 0)),
        ("Only partner wants to go", (0, 0, 1)),
        ("Nothing in favor", (0, 0, 0)),
    ]

    print(f"{'Scenario':<30} {'Inputs':<11} {'z':>6} {'y_hat':>7}  {'Decision'}")
    print("-" * 70)
    for label, inputs in scenarios:
        z, y_hat, decision = predict(inputs)
        print(f"{label:<30} {str(inputs):<11} {z:>6.1f} {y_hat:>7.2f}  {decision}")


if __name__ == "__main__":
    main()

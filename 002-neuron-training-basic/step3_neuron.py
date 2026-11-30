"""Step 3: Core perceptron math (weighted sum and sigmoid activation)."""

import math


def weighted_sum(inputs: tuple[int, int, int], weights: list[float], bias: float) -> float:
    """Compute z = x1*w1 + x2*w2 + x3*w3 + b."""
    return sum(x * w for x, w in zip(inputs, weights)) + bias


def sigmoid(z: float) -> float:
    """Squash z into the (0, 1) probability range."""
    return 1.0 / (1.0 + math.exp(-z))


def sigmoid_derivative(y_hat: float) -> float:
    """Compute d(sigmoid)/dz = y_hat * (1 - y_hat)."""
    return y_hat * (1.0 - y_hat)

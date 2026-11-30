"""Step 4: Forward pass to produce a prediction y_hat."""

from step3_neuron import sigmoid, weighted_sum


def predict(inputs: tuple[int, int, int], weights: list[float], bias: float) -> tuple[float, float]:
    """Compute (z, y_hat) for a single input tuple."""
    z = weighted_sum(inputs, weights, bias)
    y_hat = sigmoid(z)
    return z, y_hat

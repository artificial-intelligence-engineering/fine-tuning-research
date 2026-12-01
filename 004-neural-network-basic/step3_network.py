"""Step 3: Core neural network math (ReLU, Sigmoid, and dense layer forward pass)."""

import math

from step2_initialize import LayerParams


def relu(z: float) -> float:
    return z if z > 0.0 else 0.0


def relu_derivative(z: float) -> float:
    return 1.0 if z > 0.0 else 0.0


def sigmoid(z: float) -> float:
    z = max(-60.0, min(60.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def sigmoid_derivative(a: float) -> float:
    """Derivative of sigmoid expressed using its output activation a = sigmoid(z)."""
    return a * (1.0 - a)


def dense_forward(inputs: list[float], layer: LayerParams) -> tuple[list[float], list[float]]:
    """Compute pre-activations z and activations a for one dense layer."""
    weights: list[list[float]] = layer["weights"]  # type: ignore[assignment]
    biases: list[float] = layer["biases"]          # type: ignore[assignment]
    activation: str = layer["activation"]          # type: ignore[assignment]

    act_fn = relu if activation == "relu" else sigmoid
    zs: list[float] = []
    acts: list[float] = []

    for neuron_w, b in zip(weights, biases):
        z = sum(x * w for x, w in zip(inputs, neuron_w)) + b
        zs.append(z)
        acts.append(act_fn(z))

    return zs, acts

"""Step 2: Initialize parameters for the 3 -> 4 -> 3 -> 1 MLP (35 parameters)."""

import math
import random

LayerParams = dict[str, object]


def _init_layer(
    in_features: int,
    out_features: int,
    activation: str,
    rng: random.Random,
) -> LayerParams:
    """Initialize a dense layer with He (ReLU) or Xavier (Sigmoid) scaling."""
    scale = math.sqrt(2.0 / in_features) if activation == "relu" else math.sqrt(1.0 / in_features)
    weights = [
        [rng.gauss(0.0, scale) for _ in range(in_features)]
        for _ in range(out_features)
    ]
    biases = [0.0 for _ in range(out_features)]
    return {
        "weights": weights,
        "biases": biases,
        "activation": activation,
    }


def initialize_network(seed: int = 7) -> list[LayerParams]:
    """Initialize the 3-layer MLP: 3 -> 4 (ReLU) -> 3 (ReLU) -> 1 (Sigmoid)."""
    rng = random.Random(seed)
    return [
        _init_layer(3, 4, "relu", rng),     # 3*4 + 4 = 16 params
        _init_layer(4, 3, "relu", rng),     # 4*3 + 3 = 15 params
        _init_layer(3, 1, "sigmoid", rng),  # 3*1 + 1 = 4 params  (total: 35)
    ]


def count_parameters(layers: list[LayerParams]) -> int:
    """Return total trainable parameters (weights + biases) across all layers."""
    total = 0
    for layer in layers:
        weights: list[list[float]] = layer["weights"]  # type: ignore[assignment]
        biases: list[float] = layer["biases"]          # type: ignore[assignment]
        total += sum(len(row) for row in weights) + len(biases)
    return total

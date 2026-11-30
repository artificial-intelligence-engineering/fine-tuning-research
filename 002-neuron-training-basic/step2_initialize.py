"""Step 2: Initialize the neuron's parameters (weights and bias)."""

import random


def initialize_parameters(use_random: bool = False, seed: int = 42) -> tuple[list[float], float]:
    """Return initial ([w1, w2, w3], b).

    Defaults to the diagram's explicit starting values so every run is
    reproducible; set use_random=True to sample small random weights instead.
    """
    if not use_random:
        return [0.3, -0.7, 0.1], 0.0

    rng = random.Random(seed)
    weights = [rng.uniform(-1.0, 1.0) for _ in range(3)]
    bias = rng.uniform(-0.5, 0.5)
    return weights, bias

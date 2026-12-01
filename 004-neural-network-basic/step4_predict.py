"""Step 4: Forward pass through all layers of the network."""

from step2_initialize import LayerParams
from step3_network import dense_forward


def forward_pass(
    inputs: tuple[int, int, int],
    layers: list[LayerParams],
) -> tuple[float, list[dict[str, list[float]]]]:
    """Run inputs through all layers and return (y_hat, layer_cache)."""
    current: list[float] = [float(x) for x in inputs]
    cache: list[dict[str, list[float]]] = []

    for layer in layers:
        zs, acts = dense_forward(current, layer)
        cache.append({"inputs": current, "zs": zs, "acts": acts})
        current = acts

    return current[0], cache

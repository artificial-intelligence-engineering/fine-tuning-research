"""Step 7: Epoch training loop (Batch Gradient Descent) and model checkpoint saving."""

import json
from pathlib import Path

from step1_dataset import Sample
from step2_initialize import LayerParams, count_parameters
from step4_predict import forward_pass
from step5_loss import mean_squared_error, squared_error
from step6_optimizer import LayerGrads, apply_gradient_descent, backpropagate


def _zero_grads(layers: list[LayerParams]) -> list[LayerGrads]:
    acc: list[LayerGrads] = []
    for layer in layers:
        weights: list[list[float]] = layer["weights"]  # type: ignore[assignment]
        biases: list[float] = layer["biases"]          # type: ignore[assignment]
        acc.append(
            {
                "grad_w": [[0.0] * len(row) for row in weights],
                "grad_b": [0.0] * len(biases),
            }
        )
    return acc


def _accumulate_grads(acc: list[LayerGrads], sample_grads: list[LayerGrads]) -> None:
    for a_layer, s_layer in zip(acc, sample_grads):
        for j in range(len(a_layer["grad_b"])):
            a_layer["grad_b"][j] += s_layer["grad_b"][j]
            for i in range(len(a_layer["grad_w"][j])):
                a_layer["grad_w"][j][i] += s_layer["grad_w"][j][i]


def _average_grads(acc: list[LayerGrads], n: int) -> list[LayerGrads]:
    return [
        {
            "grad_w": [[val / n for val in row] for row in layer["grad_w"]],
            "grad_b": [val / n for val in layer["grad_b"]],
        }
        for layer in acc
    ]


def train_network(
    samples: list[Sample],
    layers: list[LayerParams],
    learning_rate: float = 0.5,
    max_epochs: int = 8000,
    tolerance: float = 1e-3,
    log_every: int = 1000,
) -> list[tuple[int, float]]:
    """Train layers with Batch Gradient Descent and return (epoch, mse) history."""
    history: list[tuple[int, float]] = []
    n = len(samples)

    for epoch in range(1, max_epochs + 1):
        errors: list[float] = []
        acc_grads = _zero_grads(layers)

        for inputs, y_true in samples:
            y_hat, cache = forward_pass(inputs, layers)
            errors.append(squared_error(y_hat, y_true))
            sample_grads = backpropagate(layers, cache, y_hat, y_true)
            _accumulate_grads(acc_grads, sample_grads)

        mse = mean_squared_error(errors)
        mean_grads = _average_grads(acc_grads, n)
        apply_gradient_descent(layers, mean_grads, learning_rate)

        if epoch == 1 or epoch % log_every == 0:
            history.append((epoch, mse))

        if mse < tolerance:
            if not history or history[-1][0] != epoch:
                history.append((epoch, mse))
            break

    return history


def save_model(model_path: str | Path, layers: list[LayerParams]) -> None:
    """Persist the trained multi-layer network checkpoint to JSON."""
    payload = {
        "architecture": "3 -> 4 (ReLU) -> 3 (ReLU) -> 1 (Sigmoid)",
        "total_parameters": count_parameters(layers),
        "layers": layers,
    }
    Path(model_path).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

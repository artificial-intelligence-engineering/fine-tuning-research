"""Step 7: Epoch training loop (Batch Gradient Descent until convergence)."""

import json
from pathlib import Path

from step1_dataset import Sample
from step4_predict import predict
from step5_loss import mean_squared_error, squared_error
from step6_optimizer import apply_gradient_descent, compute_gradients


def save_model(model_path: str | Path, weights: list[float], bias: float) -> None:
    """Persist trained weights and bias to a JSON file."""
    payload = {"weights": weights, "bias": bias}
    Path(model_path).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def train(
    samples: list[Sample],
    weights: list[float],
    bias: float,
    learning_rate: float = 0.5,
    max_epochs: int = 5000,
    tolerance: float = 1e-4,
    log_every: int = 500,
) -> tuple[list[float], float, list[tuple[int, float]]]:
    """Run batch gradient descent over epochs and return (weights, bias, history)."""
    history: list[tuple[int, float]] = []
    n = len(samples)

    for epoch in range(1, max_epochs + 1):
        errors: list[float] = []
        acc_grad_w = [0.0, 0.0, 0.0]
        acc_grad_b = 0.0

        for inputs, y_true in samples:
            _, y_hat = predict(inputs, weights, bias)
            errors.append(squared_error(y_hat, y_true))
            gw, gb = compute_gradients(inputs, y_hat, y_true)
            acc_grad_w = [a + b for a, b in zip(acc_grad_w, gw)]
            acc_grad_b += gb

        mse = mean_squared_error(errors)
        mean_gw = [g / n for g in acc_grad_w]
        mean_gb = acc_grad_b / n
        weights, bias = apply_gradient_descent(weights, bias, mean_gw, mean_gb, learning_rate)

        if epoch == 1 or epoch % log_every == 0:
            history.append((epoch, mse))

        if mse < tolerance:
            if not history or history[-1][0] != epoch:
                history.append((epoch, mse))
            break

    return weights, bias, history

"""Step 6: Backpropagation and Gradient Descent optimizer across all layers."""

from step2_initialize import LayerParams
from step3_network import relu_derivative, sigmoid_derivative

LayerGrads = dict[str, list]


def backpropagate(
    layers: list[LayerParams],
    cache: list[dict[str, list[float]]],
    y_hat: float,
    y_true: int,
) -> list[LayerGrads]:
    """Compute gradients (grad_w, grad_b) for every layer via backpropagation."""
    num_layers = len(layers)
    grads: list[LayerGrads] = [{} for _ in range(num_layers)]

    # Output layer gradient for MSE: d/dz (y_hat - y_true)^2
    out_act = str(layers[-1]["activation"])
    d_loss_d_a = 2.0 * (y_hat - y_true)
    if out_act == "sigmoid":
        delta = [d_loss_d_a * sigmoid_derivative(y_hat)]
    else:
        delta = [d_loss_d_a * relu_derivative(cache[-1]["zs"][0])]

    for idx in range(num_layers - 1, -1, -1):
        layer_inputs = cache[idx]["inputs"]
        weights: list[list[float]] = layers[idx]["weights"]  # type: ignore[assignment]

        grad_w = [[d_j * x_i for x_i in layer_inputs] for d_j in delta]
        grad_b = list(delta)
        grads[idx] = {"grad_w": grad_w, "grad_b": grad_b}

        if idx > 0:
            prev_act = str(layers[idx - 1]["activation"])
            prev_zs = cache[idx - 1]["zs"]
            prev_acts = cache[idx - 1]["acts"]
            in_size = len(layer_inputs)

            next_delta: list[float] = []
            for i in range(in_size):
                d_a_prev = sum(delta[j] * weights[j][i] for j in range(len(delta)))
                deriv = (
                    relu_derivative(prev_zs[i])
                    if prev_act == "relu"
                    else sigmoid_derivative(prev_acts[i])
                )
                next_delta.append(d_a_prev * deriv)
            delta = next_delta

    return grads


def apply_gradient_descent(
    layers: list[LayerParams],
    mean_grads: list[LayerGrads],
    learning_rate: float,
) -> None:
    """Update weights and biases in-place via w <- w - eta * grad."""
    for layer, grads in zip(layers, mean_grads):
        weights: list[list[float]] = layer["weights"]  # type: ignore[assignment]
        biases: list[float] = layer["biases"]          # type: ignore[assignment]
        grad_w: list[list[float]] = grads["grad_w"]
        grad_b: list[float] = grads["grad_b"]

        for j in range(len(weights)):
            biases[j] -= learning_rate * grad_b[j]
            for i in range(len(weights[j])):
                weights[j][i] -= learning_rate * grad_w[j][i]

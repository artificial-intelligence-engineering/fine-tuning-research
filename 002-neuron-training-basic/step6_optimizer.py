"""Step 6: Gradient descent optimizer for updating weights and bias."""

from step3_neuron import sigmoid_derivative


def compute_gradients(
    inputs: tuple[int, int, int],
    y_hat: float,
    y_true: int,
) -> tuple[list[float], float]:
    """Return (d_weights, d_bias) for error = (y_hat - y_true)^2."""
    d_error_d_yhat = 2.0 * (y_hat - y_true)
    d_yhat_d_z = sigmoid_derivative(y_hat)
    delta = d_error_d_yhat * d_yhat_d_z

    d_weights = [delta * x for x in inputs]
    d_bias = delta
    return d_weights, d_bias


def apply_gradient_descent(
    weights: list[float],
    bias: float,
    grad_weights: list[float],
    grad_bias: float,
    learning_rate: float,
) -> tuple[list[float], float]:
    """Update parameters via w <- w - eta * d_error/d_w."""
    new_weights = [w - learning_rate * gw for w, gw in zip(weights, grad_weights)]
    new_bias = bias - learning_rate * grad_bias
    return new_weights, new_bias

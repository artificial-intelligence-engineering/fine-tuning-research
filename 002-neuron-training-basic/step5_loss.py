"""Step 5: Loss function measuring how wrong predictions are."""


def squared_error(y_hat: float, y_true: int) -> float:
    """Compute error = (y_hat - y_true)^2 for a single sample."""
    return (y_hat - y_true) ** 2


def mean_squared_error(errors: list[float]) -> float:
    """Compute the mean squared error (MSE) over a list of sample errors."""
    return sum(errors) / len(errors)

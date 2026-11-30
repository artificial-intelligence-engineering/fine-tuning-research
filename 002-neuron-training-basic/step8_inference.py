"""Step 8: Inference using the trained neuron."""

from step4_predict import predict

THRESHOLD = 0.5


def run_inference(weights: list[float], bias: float) -> None:
    """Evaluate the trained neuron on the four benchmark vacation scenarios."""
    scenarios = [
        ("Everything in favor", (1, 1, 1)),
        ("Money + weather, partner no", (1, 1, 0)),
        ("Only partner wants to go", (0, 0, 1)),
        ("Nothing in favor", (0, 0, 0)),
    ]

    print(f"{'Scenario':<30} {'Inputs':<11} {'z':>7} {'y_hat':>7}  {'Decision'}")
    print("-" * 72)
    for label, inputs in scenarios:
        z, y_hat = predict(inputs, weights, bias)
        decision = "VACATION" if y_hat >= THRESHOLD else "STAY HOME"
        print(f"{label:<30} {str(inputs):<11} {z:>7.2f} {y_hat:>7.2f}  {decision}")

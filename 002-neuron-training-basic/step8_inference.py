"""Step 8: Inference using the trained neuron (loads weights from model.json)."""

import json
from pathlib import Path

from step4_predict import predict

THRESHOLD = 0.5


def load_model(model_path: str | Path) -> tuple[list[float], float]:
    """Load trained weights and bias from a JSON file."""
    data = json.loads(Path(model_path).read_text(encoding="utf-8"))
    return list(data["weights"]), float(data["bias"])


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


if __name__ == "__main__":
    default_model = Path(__file__).parent / "model.json"
    loaded_weights, loaded_bias = load_model(default_model)
    run_inference(loaded_weights, loaded_bias)

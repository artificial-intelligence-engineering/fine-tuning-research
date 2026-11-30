"""Load the trained neuron checkpoint (model.json) and run inference."""

import json
import math
from dataclasses import dataclass
from pathlib import Path

DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parent.parent / "002-neuron-training-basic" / "model.json"
)
THRESHOLD = 0.5


@dataclass(frozen=True)
class NeuronModel:
    """Immutable container for the trained perceptron parameters."""

    weights: tuple[float, float, float]
    bias: float

    @classmethod
    def from_json(cls, path: str | Path = DEFAULT_MODEL_PATH) -> "NeuronModel":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        weights = tuple(float(w) for w in data["weights"])
        if len(weights) != 3:
            raise ValueError(f"Expected 3 weights, got {len(weights)}")
        return cls(weights=weights, bias=float(data["bias"]))

    def weighted_sum(self, money: int, weather: int, partner: int) -> float:
        return sum(x * w for x, w in zip((money, weather, partner), self.weights)) + self.bias

    @staticmethod
    def sigmoid(z: float) -> float:
        return 1.0 / (1.0 + math.exp(-z))

    def predict(self, money: int, weather: int, partner: int) -> dict:
        z = self.weighted_sum(money, weather, partner)
        y_hat = self.sigmoid(z)
        decision = "VACATION" if y_hat >= THRESHOLD else "STAY HOME"
        return {
            "inputs": {"money": money, "weather": weather, "partner": partner},
            "z": round(z, 4),
            "y_hat": round(y_hat, 4),
            "decision": decision,
        }

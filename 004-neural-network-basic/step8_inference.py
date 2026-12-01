"""Step 8: Inference using the trained multi-layer network (loads model.json)."""

import json
from pathlib import Path

from step1_dataset import Sample, load_dataset
from step2_initialize import LayerParams
from step4_predict import forward_pass

THRESHOLD = 0.5


def load_model(model_path: str | Path) -> list[LayerParams]:
    """Load trained network layers from a JSON checkpoint."""
    data = json.loads(Path(model_path).read_text(encoding="utf-8"))
    return list(data["layers"])


def evaluate_accuracy(samples: list[Sample], layers: list[LayerParams]) -> tuple[int, int]:
    """Return (correct_count, total_count) across all dataset samples."""
    correct = 0
    for inputs, y_true in samples:
        y_hat, _ = forward_pass(inputs, layers)
        pred = 1 if y_hat >= THRESHOLD else 0
        if pred == y_true:
            correct += 1
    return correct, len(samples)


def run_inference(samples: list[Sample], layers: list[LayerParams]) -> None:
    """Print predictions for all 8 truth-table cases and inspect one forward pass."""
    print(f"{'Inputs (M, W, P)':<18} {'True':>5} {'y_hat':>8} {'Pred':>6}  {'Match'}")
    print("-" * 52)
    correct = 0
    for inputs, y_true in samples:
        y_hat, _ = forward_pass(inputs, layers)
        pred = 1 if y_hat >= THRESHOLD else 0
        ok = pred == y_true
        if ok:
            correct += 1
        label = "Yes" if pred == 1 else "No"
        mark = "OK" if ok else "MISS"
        print(f"{str(inputs):<18} {y_true:>5} {y_hat:>8.4f} {label:>6}  {mark}")

    print(f"\nAccuracy: {correct}/{len(samples)} cases classified correctly")

    # Inspect layer-by-layer activations for a tricky combined case: (0, 1, 1) -> No
    sample_inputs = (0, 1, 1)
    y_hat, cache = forward_pass(sample_inputs, layers)
    print(f"\nLayer activations for {sample_inputs} (good weather, partner yes, no money -> y_hat={y_hat:.4f}):")
    for idx, layer_cache in enumerate(cache, start=1):
        acts = [round(v, 3) for v in layer_cache["acts"]]
        print(f"  Layer {idx} output: {acts}")


if __name__ == "__main__":
    base_dir = Path(__file__).parent
    loaded_layers = load_model(base_dir / "model.json")
    dataset_samples = load_dataset(base_dir / "dataset.csv")
    run_inference(dataset_samples, loaded_layers)

"""Orchestrates the 8-step comparison: single neuron vs. 2-hidden-layer neural network."""

from pathlib import Path

from step1_dataset import load_dataset
from step2_initialize import LayerParams, count_parameters, initialize_network
from step7_trainer import save_model, train_network
from step8_inference import evaluate_accuracy, load_model, run_inference


def build_single_neuron() -> list[LayerParams]:
    """Build a single 4-parameter sigmoid neuron (3 -> 1) for comparison."""
    return [
        {
            "weights": [[0.3, -0.7, 0.1]],
            "biases": [0.0],
            "activation": "sigmoid",
        }
    ]


def main() -> None:
    base_dir = Path(__file__).parent
    dataset_path = base_dir / "dataset.csv"
    model_path = base_dir / "model.json"

    # Step 1: Load the 8-row combined-condition dataset
    samples = load_dataset(dataset_path)
    print(f"[Step 1] Loaded {len(samples)} training examples from {dataset_path.name}")

    # Baseline: Single neuron (4 parameters) cannot separate the combined rule
    single_neuron = build_single_neuron()
    single_history = train_network(
        samples,
        single_neuron,
        learning_rate=0.5,
        max_epochs=5000,
        tolerance=1e-4,
        log_every=2500,
    )
    single_ok, total = evaluate_accuracy(samples, single_neuron)
    print(
        f"\n[Baseline - Single Neuron ({count_parameters(single_neuron)} params)] "
        f"Final MSE={single_history[-1][1]:.4f} | Accuracy={single_ok}/{total}"
    )

    # Steps 2-7: Initialize and train the 3 -> 4 -> 3 -> 1 MLP (35 parameters)
    mlp_layers = initialize_network(seed=7)
    print(
        f"\n[Steps 2-7] Training 3 -> 4 (ReLU) -> 3 (ReLU) -> 1 (Sigmoid) "
        f"({count_parameters(mlp_layers)} params)..."
    )
    mlp_history = train_network(
        samples,
        mlp_layers,
        learning_rate=0.3,
        max_epochs=8000,
        tolerance=1e-3,
        log_every=1000,
    )
    for epoch, mse in mlp_history:
        print(f"  Epoch {epoch:>4d} | MSE = {mse:.6f}")

    # Step 8: Save checkpoint to model.json, reload, and run inference
    save_model(model_path, mlp_layers)
    loaded_layers = load_model(model_path)
    print(f"\n[Step 8] Saved trained network checkpoint to {model_path.name}\n")
    run_inference(samples, loaded_layers)


if __name__ == "__main__":
    main()

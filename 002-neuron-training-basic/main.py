"""Orchestrates the 8-step perceptron training pipeline in pure Python."""

from pathlib import Path

from step1_dataset import load_dataset
from step2_initialize import initialize_parameters
from step4_predict import predict
from step5_loss import squared_error
from step7_trainer import train
from step8_inference import run_inference


def format_params(weights: list[float], bias: float) -> str:
    w1, w2, w3 = weights
    return f"w1={w1:.2f}, w2={w2:.2f}, w3={w3:.2f}, b={bias:.2f}"


def main() -> None:
    dataset_path = Path(__file__).parent / "dataset.csv"

    # Step 1: Load dataset
    samples = load_dataset(dataset_path)
    print(f"[Step 1] Loaded {len(samples)} training examples from {dataset_path.name}")

    # Step 2: Initialize parameters
    weights, bias = initialize_parameters(use_random=False)
    print(f"[Step 2] Initial parameters: {format_params(weights, bias)}")

    # Steps 3-5: Show one initial forward pass + loss before training
    sample_x, sample_y = samples[0]
    z0, y_hat0 = predict(sample_x, weights, bias)
    loss0 = squared_error(y_hat0, sample_y)
    print(
        f"[Steps 3-5] Before training on {sample_x} (y={sample_y}): "
        f"z={z0:.2f}, y_hat={y_hat0:.2f}, error={loss0:.4f}"
    )

    # Steps 6-7: Train with Gradient Descent over epochs
    print("\n[Steps 6-7] Training with Batch Gradient Descent (lr=0.5)...")
    trained_weights, trained_bias, history = train(
        samples,
        weights,
        bias,
        learning_rate=0.5,
        max_epochs=5000,
        tolerance=1e-3,
        log_every=500,
    )
    for epoch, mse in history:
        print(f"  Epoch {epoch:>4d} | MSE = {mse:.6f}")

    # Step 8: Converged parameters and inference
    print(f"\n[Step 8] Learned parameters: {format_params(trained_weights, trained_bias)}\n")
    run_inference(trained_weights, trained_bias)


if __name__ == "__main__":
    main()

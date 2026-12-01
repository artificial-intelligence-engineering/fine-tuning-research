"""Step 1: Load the 8-row combined-condition training dataset from CSV."""

import csv
from pathlib import Path

Sample = tuple[tuple[int, int, int], int]


def load_dataset(csv_path: str | Path) -> list[Sample]:
    """Read (x1_money, x2_weather, x3_partner, y_true) rows from a CSV file."""
    samples: list[Sample] = []
    with Path(csv_path).open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            features = (
                int(row["x1_money"]),
                int(row["x2_weather"]),
                int(row["x3_partner"]),
            )
            label = int(row["y_true"])
            samples.append((features, label))
    return samples

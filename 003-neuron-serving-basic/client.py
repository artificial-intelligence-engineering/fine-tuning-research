"""Pure Python client to query the neuron REST API."""

import argparse
import json
import urllib.request


def get_health(base_url: str) -> dict:
    with urllib.request.urlopen(f"{base_url}/health") as resp:
        return json.loads(resp.read().decode("utf-8"))


def post_predict(base_url: str, money: int, weather: int, partner: int) -> dict:
    payload = json.dumps({"money": money, "weather": weather, "partner": partner}).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/predict",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Test the neuron REST API.")
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="Base server URL")
    args = parser.parse_args()

    health = get_health(args.url)
    print(f"Health check: status={health['status']}, weights={health['weights']}, bias={health['bias']:.4f}\n")

    scenarios = [
        ("Everything in favor", 1, 1, 1),
        ("Money + weather, partner no", 1, 1, 0),
        ("Only partner wants to go", 0, 0, 1),
        ("Nothing in favor", 0, 0, 0),
    ]

    print(f"{'Scenario':<30} {'Inputs':<11} {'z':>7} {'y_hat':>7}  {'Decision'}")
    print("-" * 72)
    for label, money, weather, partner in scenarios:
        res = post_predict(args.url, money, weather, partner)
        inputs = str((money, weather, partner))
        print(f"{label:<30} {inputs:<11} {res['z']:>7.2f} {res['y_hat']:>7.2f}  {res['decision']}")


if __name__ == "__main__":
    main()

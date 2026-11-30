"""Pure Python REST API server for the trained perceptron model."""

import argparse
import json
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from model import DEFAULT_MODEL_PATH, NeuronModel

REQUIRED_FIELDS = ("money", "weather", "partner")


def parse_and_validate_payload(raw_body: bytes) -> tuple[int, int, int]:
    """Parse JSON body and ensure money, weather, partner are binary (0 or 1)."""
    try:
        payload = json.loads(raw_body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid JSON payload: {exc}") from exc

    if not isinstance(payload, dict):
        raise ValueError("JSON body must be an object")

    values: list[int] = []
    for field in REQUIRED_FIELDS:
        if field not in payload:
            raise ValueError(f"Missing required field: '{field}'")
        val = payload[field]
        if isinstance(val, bool) or val not in (0, 1):
            raise ValueError(f"Field '{field}' must be 0 or 1, got {val!r}")
        values.append(int(val))

    return values[0], values[1], values[2]


class NeuronRequestHandler(BaseHTTPRequestHandler):
    """HTTP request handler exposing GET /health and POST /predict."""

    model: NeuronModel

    def _send_json(self, status: HTTPStatus, body: dict) -> None:
        encoded = (json.dumps(body, indent=2) + "\n").encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self) -> None:
        if self.path == "/health":
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "model_loaded": True,
                    "weights": list(self.model.weights),
                    "bias": self.model.bias,
                },
            )
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {self.path}"})

    def do_POST(self) -> None:
        if self.path != "/predict":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {self.path}"})
            return

        content_length = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(content_length)
        try:
            money, weather, partner = parse_and_validate_payload(raw_body)
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        result = self.model.predict(money, weather, partner)
        self._send_json(HTTPStatus.OK, result)

    def log_message(self, format: str, *args) -> None:
        print(f"[server] {self.address_string()} - {format % args}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve the trained neuron over a REST API.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument(
        "--model",
        default=os.environ.get("MODEL_PATH", str(DEFAULT_MODEL_PATH)),
        help="Path to model.json checkpoint",
    )
    args = parser.parse_args()

    model = NeuronModel.from_json(Path(args.model))
    NeuronRequestHandler.model = model

    server = ThreadingHTTPServer((args.host, args.port), NeuronRequestHandler)
    print(f"Serving neuron checkpoint from {args.model}")
    print(f"Listening on http://{args.host}:{args.port} (GET /health, POST /predict)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server.")
        server.server_close()


if __name__ == "__main__":
    main()

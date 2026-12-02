# Serving a Basic Neuron Model over a REST API

![Model Serving via REST API](./images/serving_model_rest.png)

Once a model is trained and its weights are saved to an inference checkpoint ([`model.json`](../002-neuron-training-basic/model.json)), **model serving** is the step that exposes that trained model over a network interface (typically HTTP/REST) so external applications can send inputs and receive predictions in real time.

Because this model is a single perceptron (3 weights and 1 bias), we can serve it cleanly in **pure Python** using only the standard library (`http.server`, `json`, `math`, `urllib.request`) — zero external frameworks required.

---

## Architecture & Files

```text
client.py / test.sh (curl)
        │
        │  HTTP (GET /health, POST /predict)
        ▼
   server.py  (ThreadingHTTPServer)
        │
        │  loads once at startup
        ▼
    model.py  ──► ../002-neuron-training-basic/model.json
```

| File | Purpose |
| :--- | :--- |
| [`model.py`](./model.py) | Loads `model.json` into `NeuronModel` and implements `weighted_sum`, `sigmoid`, and `predict`. |
| [`server.py`](./server.py) | Pure Python `ThreadingHTTPServer` exposing `GET /health` and `POST /predict` with JSON validation. |
| [`client.py`](./client.py) | Pure Python test client (`urllib.request`) that checks `/health` and queries the four vacation scenarios. |
| [`test.sh`](./test.sh) | Shell script using `curl` to test `/health`, all four `/predict` scenarios, and invalid-input error handling (`400`). |

---

## API Contract

### `GET /health`

Returns server readiness and the loaded model parameters.

```json
{
  "status": "ok",
  "model_loaded": true,
  "weights": [4.649867239853314, 4.649867239829592, 9.873503248674394],
  "bias": -7.03317599952477
}
```

### `POST /predict`

Accepts a JSON object with three binary (`0` or `1`) features:

```json
{
  "money": 1,
  "weather": 1,
  "partner": 0
}
```

Returns `200 OK` with the raw logit `z`, sigmoid probability `y_hat`, and binary `decision`:

```json
{
  "inputs": {
    "money": 1,
    "weather": 1,
    "partner": 0
  },
  "z": 2.2666,
  "y_hat": 0.9061,
  "decision": "VACATION"
}
```

If any field is missing, malformed, or not `0`/`1`, the server responds with `400 Bad Request` and an `{"error": "..."}` JSON payload.

---

## Running & Testing

### 1. Start the Server

```bash
python3 server.py
```

Optional flags:

- `--host 0.0.0.0` (default: `127.0.0.1`)
- `--port 8000` (default: `8000`)
- `--model /path/to/model.json` (default: `../002-neuron-training-basic/model.json`, or `MODEL_PATH` env var)

### 2. Query with the Python Client (`client.py`)

In a second terminal:

```bash
python3 client.py
```

Expected output:

```text
Health check: status=ok, weights=[4.649867239853314, 4.649867239829592, 9.873503248674394], bias=-7.0332

Scenario                       Inputs            z   y_hat  Decision
------------------------------------------------------------------------
Everything in favor            (1, 1, 1)     12.14    1.00  VACATION
Money + weather, partner no    (1, 1, 0)      2.27    0.91  VACATION
Only partner wants to go       (0, 0, 1)      2.84    0.94  VACATION
Nothing in favor               (0, 0, 0)     -7.03    0.00  STAY HOME
```

### 3. Query with `curl` (`test.sh`)

```bash
./test.sh
```

Or invoke a single prediction manually:

```bash
curl -sS -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"money": 1, "weather": 1, "partner": 0}'
```

---

## From a Single Neuron to Production Model Serving

| Aspect | Single Neuron (`server.py`) | Production ML / LLM Serving |
| :--- | :--- | :--- |
| **Runtime** | `http.server.ThreadingHTTPServer` | FastAPI + Uvicorn, TorchServe, Triton, vLLM, TGI |
| **Compute** | 4 floating-point ops on CPU | Billions of matrix ops on GPU/TPU |
| **Throughput** | One request at a time per thread | Continuous / dynamic batching across concurrent requests |
| **Memory** | ~4 floats in RAM | Model weights in VRAM + KV-cache management |

The core serving pattern, however, is identical: **load the checkpoint once at startup, validate incoming requests, run the forward pass, and return structured JSON predictions**.

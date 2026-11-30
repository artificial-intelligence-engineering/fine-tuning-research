#!/usr/bin/env bash
set -euo pipefail

BASE_URL="${1:-http://127.0.0.1:8000}"

echo "=== 1. Health check (GET /health) ==="
curl -sS "${BASE_URL}/health"
echo

echo "=== 2. Everything in favor (1, 1, 1) ==="
curl -sS -X POST "${BASE_URL}/predict" \
  -H "Content-Type: application/json" \
  -d '{"money": 1, "weather": 1, "partner": 1}'
echo

echo "=== 3. Money + weather, partner no (1, 1, 0) ==="
curl -sS -X POST "${BASE_URL}/predict" \
  -H "Content-Type: application/json" \
  -d '{"money": 1, "weather": 1, "partner": 0}'
echo

echo "=== 4. Only partner wants to go (0, 0, 1) ==="
curl -sS -X POST "${BASE_URL}/predict" \
  -H "Content-Type: application/json" \
  -d '{"money": 0, "weather": 0, "partner": 1}'
echo

echo "=== 5. Nothing in favor (0, 0, 0) ==="
curl -sS -X POST "${BASE_URL}/predict" \
  -H "Content-Type: application/json" \
  -d '{"money": 0, "weather": 0, "partner": 0}'
echo

echo "=== 6. Invalid payload check (expects 400 Bad Request) ==="
curl -sS -i -X POST "${BASE_URL}/predict" \
  -H "Content-Type: application/json" \
  -d '{"money": 2, "weather": 1, "partner": 0}'
echo

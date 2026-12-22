#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [ -f "$ROOT/.env" ]; then
  set -a
  # shellcheck disable=SC1091
  source "$ROOT/.env"
  set +a
fi

API_HOST="${API_HOST:-127.0.0.1}"
API_PORT="${API_PORT:-18000}"
QDRANT_MODE="${QDRANT_MODE:-server}"
DEMO_QDRANT_HTTP_PORT="${DEMO_QDRANT_HTTP_PORT:-16333}"

if ! docker ps --filter "name=^nexusdemo-qdrant$" --filter "status=running" --format '{{.Names}}' 2>/dev/null | grep -qx 'nexusdemo-qdrant'; then
  "$ROOT/scripts/preflight.sh"
fi

if [ "$QDRANT_MODE" = "server" ]; then
  docker compose -p nexusdemo -f "$ROOT/docker-compose.yml" up -d
  echo "Waiting for Qdrant on 127.0.0.1:$DEMO_QDRANT_HTTP_PORT..."
  for _ in $(seq 1 30); do
    if curl -fsS "http://127.0.0.1:${DEMO_QDRANT_HTTP_PORT}/healthz" >/dev/null 2>&1; then
      echo "Qdrant is healthy."
      break
    fi
    sleep 0.5
  done
fi

mkdir -p "$ROOT/.run"
export PYTHONPATH="$ROOT/src"
"$ROOT/.venv/bin/uvicorn" demo.api:app --host "$API_HOST" --port "$API_PORT" > "$ROOT/.run/api.log" 2>&1 &
echo $! > "$ROOT/.run/api.pid"
echo "NexusRAG Demo API started (PID $(cat "$ROOT/.run/api.pid")) at http://${API_HOST}:${API_PORT}"

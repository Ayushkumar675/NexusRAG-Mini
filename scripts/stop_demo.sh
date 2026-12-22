#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PID_FILE="$ROOT/.run/api.pid"

if [ -f "$PID_FILE" ]; then
  PID="$(cat "$PID_FILE")"
  if [ -n "$PID" ] && kill -0 "$PID" 2>/dev/null; then
    kill "$PID" || true
    echo "Stopped demo API (PID $PID)"
  fi
  rm -f "$PID_FILE"
fi

if [ -f "$ROOT/docker-compose.yml" ]; then
  docker compose -p nexusdemo -f "$ROOT/docker-compose.yml" stop
fi

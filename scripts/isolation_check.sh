#!/usr/bin/env bash
# usage: scripts/isolation_check.sh snapshot | verify
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SNAP="$ROOT/.isolation/protected_snapshot.txt"
mkdir -p "$ROOT/.isolation"

current() {
  echo "--containers (id|name|status|startedAt)--"
  docker ps -a --format '{{.ID}}|{{.Names}}' | awk -F'|' '$2 !~ /^nexusdemo/' | sort |
  while IFS='|' read -r id name; do
    echo "$id|$name|$(docker inspect -f '{{.State.Status}}|{{.State.StartedAt}}' "$id")"
  done
  echo "--networks--"; docker network ls --format '{{.Name}}' | grep -v '^nexusdemo' | sort || true
  echo "--volumes--";  docker volume  ls --format '{{.Name}}' | grep -v '^nexusdemo' | sort || true
}

case "${1:-}" in
  snapshot) current > "$SNAP"; echo "Saved protected snapshot -> $SNAP"; cat "$SNAP" ;;
  verify)
    if diff <(cat "$SNAP") <(current); then echo "ISOLATION OK: no protected container, network or volume changed."
    else echo "ISOLATION VIOLATION: stop work and tell the user."; exit 1; fi ;;
  *) echo "usage: $0 snapshot|verify"; exit 2 ;;
esac

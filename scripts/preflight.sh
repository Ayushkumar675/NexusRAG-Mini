#!/usr/bin/env bash
# usage: PROTECTED_PATHS="/path/a:/path/b" scripts/preflight.sh
set -uo pipefail
NEW_DIR="$(cd "$(dirname "$0")/.." && pwd)"
fail=0
say() { printf '%s\n' "$*"; }

command -v docker >/dev/null && docker info >/dev/null 2>&1 \
  && say "OK  docker reachable" || { say "WARN docker not reachable (embedded Qdrant mode only)"; }

IFS=':' read -ra P <<< "${PROTECTED_PATHS:-}"
for p in "${P[@]}"; do
  [ -z "$p" ] && continue
  case "$NEW_DIR/" in "$(cd "$p" 2>/dev/null && pwd)"/*) say "FAIL NEW_DIR is inside protected path $p"; fail=1;; esac
done

if git -C "$NEW_DIR/.." rev-parse --show-toplevel >/dev/null 2>&1; then
  top="$(git -C "$NEW_DIR/.." rev-parse --show-toplevel)"
  [ "$top" != "$NEW_DIR" ] && { say "FAIL NEW_DIR is inside git repo $top"; fail=1; }
fi

for port in "${DEMO_QDRANT_HTTP_PORT:-16333}" "${DEMO_QDRANT_GRPC_PORT:-16334}" "${API_PORT:-18000}"; do
  if ss -ltn "( sport = :$port )" 2>/dev/null | grep -q LISTEN; then say "FAIL port $port already in use"; fail=1
  else say "OK  port $port free"; fi
done
exit $fail

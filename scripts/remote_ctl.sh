#!/usr/bin/env bash
set -euo pipefail

REMOTE_HOST="${JETSON_HOST:-jetson}"
REMOTE_DIR="${JETSON_DIR:-/home/jetson/arm}"
ACTION="${1:-status}"
PORT="${2:-${ARM_WEB_PORT:-8090}}"

case "${ACTION}" in
  start|stop|restart|status|logs)
    ssh "${REMOTE_HOST}" "bash '${REMOTE_DIR}/scripts/run_server.sh' '${ACTION}' '${PORT}'"
    ;;
  *)
    echo "Usage: $0 {start|stop|restart|status|logs} [port]"
    exit 1
    ;;
esac

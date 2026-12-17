#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REMOTE_HOST="${JETSON_HOST:-jetson}"
REMOTE_DIR="${JETSON_DIR:-/home/jetson/arm}"
PORT="${ARM_WEB_PORT:-8090}"

"${SCRIPT_DIR}/sync.sh"

echo "[deploy] Restarting DOFBOT Web console on ${REMOTE_HOST} (port ${PORT})..."
ssh "${REMOTE_HOST}" "bash '${REMOTE_DIR}/scripts/run_server.sh' restart '${PORT}'"

echo "[deploy] Checking health endpoint..."
sleep 1
if ssh "${REMOTE_HOST}" "curl -fsS http://127.0.0.1:${PORT}/api/health"; then
  echo ""
  REMOTE_IP=$(ssh -G "${REMOTE_HOST}" | awk '/^hostname /{print $2}')
  echo "[deploy] Web 上位机已启动: http://${REMOTE_IP}:${PORT}"
else
  echo "[deploy] Health check failed! Showing recent logs:"
  ssh "${REMOTE_HOST}" "bash '${REMOTE_DIR}/scripts/run_server.sh' logs"
  exit 1
fi

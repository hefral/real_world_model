#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
RUNTIME_DIR="${PROJECT_ROOT}/runtime_data"
PID_FILE="${RUNTIME_DIR}/server.pid"
LOG_FILE="${RUNTIME_DIR}/server.log"

ACTION="${1:-status}"
PORT="${2:-${ARM_WEB_PORT:-8090}}"

mkdir -p "${RUNTIME_DIR}"

is_running() {
  if [[ -f "${PID_FILE}" ]]; then
    local pid
    pid="$(cat "${PID_FILE}")"
    if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
      return 0
    fi
  fi
  return 1
}

stop_server() {
  if is_running; then
    local pid
    pid="$(cat "${PID_FILE}")"
    echo "Stopping server (PID ${pid})..."
    kill "${pid}" 2>/dev/null || true
    for _ in $(seq 1 20); do
      if ! kill -0 "${pid}" 2>/dev/null; then
        break
      fi
      sleep 0.2
    done
    if kill -0 "${pid}" 2>/dev/null; then
      kill -9 "${pid}" 2>/dev/null || true
    fi
    rm -f "${PID_FILE}"
    echo "Stopped."
  else
    rm -f "${PID_FILE}"
    # Fallback cleanup if orphaned
    pkill -f "server/app.py" 2>/dev/null || true
    echo "Server is not running."
  fi
}

start_server() {
  if is_running; then
    echo "Server is already running (PID $(cat "${PID_FILE}"))."
    return 0
  fi
  echo "Starting DOFBOT Web console on 0.0.0.0:${PORT}..."
  cd "${PROJECT_ROOT}"
  nohup python3 -u -m server.app --host 0.0.0.0 --port "${PORT}" >> "${LOG_FILE}" 2>&1 < /dev/null &
  local pid=$!
  echo "${pid}" > "${PID_FILE}"
  sleep 1
  if kill -0 "${pid}" 2>/dev/null; then
    echo "Started (PID ${pid}), log: ${LOG_FILE}"
  else
    echo "Failed to start! Last logs:"
    tail -n 40 "${LOG_FILE}" || true
    rm -f "${PID_FILE}"
    exit 1
  fi
}

case "${ACTION}" in
  start)
    start_server
    ;;
  stop)
    stop_server
    ;;
  restart)
    stop_server
    start_server
    ;;
  status)
    if is_running; then
      echo "Running (PID $(cat "${PID_FILE}")), port ${PORT}"
    else
      echo "Not running"
      exit 1
    fi
    ;;
  logs)
    tail -n 60 "${LOG_FILE}" 2>/dev/null || echo "No log file yet."
    ;;
  *)
    echo "Usage: $0 {start|stop|restart|status|logs} [port]"
    exit 1
    ;;
esac

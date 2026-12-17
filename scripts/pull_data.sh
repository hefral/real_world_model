#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

REMOTE_HOST="${JETSON_HOST:-jetson}"
REMOTE_DIR="${JETSON_DIR:-/home/jetson/arm}"

mkdir -p "${PROJECT_ROOT}/runtime_data"
echo "[pull] ${REMOTE_HOST}:${REMOTE_DIR}/runtime_data/ -> ${PROJECT_ROOT}/runtime_data/"
rsync -avz "${REMOTE_HOST}:${REMOTE_DIR}/runtime_data/" "${PROJECT_ROOT}/runtime_data/"
echo "[pull] Done."

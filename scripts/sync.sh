#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

REMOTE_HOST="${JETSON_HOST:-jetson}"
REMOTE_DIR="${JETSON_DIR:-/home/jetson/arm}"

echo "[sync] ${PROJECT_ROOT}/ -> ${REMOTE_HOST}:${REMOTE_DIR}/"
ssh "${REMOTE_HOST}" "mkdir -p '${REMOTE_DIR}'"

rsync -avz --delete \
  --exclude '.git/' \
  --exclude '__pycache__/' \
  --exclude '*.pyc' \
  --exclude '.venv/' \
  --exclude 'venv/' \
  --exclude 'rl/.venv/' \
  --exclude 'rl/logs/' \
  --exclude 'mujoco_sim/' \
  --exclude 'cpp_deploy/build/' \
  --exclude 'cpp_deploy/build_local/' \
  --exclude 'runtime_data/' \
  --exclude 'real_logs/' \
  --exclude '*.log' \
  --exclude '*.pid' \
  --exclude '.DS_Store' \
  "${PROJECT_ROOT}/" "${REMOTE_HOST}:${REMOTE_DIR}/"

echo "[sync] Done."

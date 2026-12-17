#!/usr/bin/env bash
# ==============================================================================
# Resumable 23-Trajectory x N-Repeats Real-Robot Collection Script (Run on Jetson)
#
# Safety & Features:
#   - Verifies exclusive /dev/i2c-1 access, 200 kHz I2C clock, and jetson_clocks
#   - Requires ONE interactive confirmation ("ENABLE_REAL_ROBOT") before starting
#   - Auto-resumes: skips any rep_XX.csv that already exists with >= 100 lines
#   - Supports --repeats 3..5, --modes open_loop,ppo, --start-idx, --end-idx
#   - Saves metadata (meta.json) + per-trajectory repeat CSVs under runtime_data/real_logs/
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CPP_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PROJECT_ROOT="$(cd "${CPP_DIR}/.." && pwd)"

BATCH_NAME="val23_$(date +%Y-%m-%d_%H-%M-%S)"
REPEATS=3
MODES="open_loop,ppo"
START_IDX=0
END_IDX=22
INDICES=""
OVERWRITE=0
READ_MODE="arm5_sync"
SETTLE_US=1750
MOVE_TIME_MS=20
COOLDOWN_S=1.5
I2C_CLK=200000
POLICY_BIN="${CPP_DIR}/models/policy_v2.bin"
CALIB_JSON="${PROJECT_ROOT}/runtime_data/calibration.json"
VAL_DIR="${CPP_DIR}/data/val_23"
DRY_RUN=0

usage() {
  cat <<EOF
Usage: $0 [options]
  --batch-name <name>     Output folder name under runtime_data/real_logs/ (reuse same name to RESUME!)
  --repeats <N>           Repeats per trajectory per mode (default: 3; recommended 3-5)
  --modes <list>          Comma-separated modes: open_loop,ppo (default: open_loop,ppo)
  --start-idx <idx>       First val_idx to run (default: 0)
  --end-idx <idx>         Last val_idx to run (default: 22)
  --indices <list>        Optional comma-separated val_idx list (e.g. 4,5,15,16,17,18,19,20,21,22)
  --overwrite             Overwrite existing rep_*.csv instead of skipping (useful when re-running a subset)
  --read-mode <mode>      arm5_sync (default) or all6
  --settle-us <us>        I2C read settle delay us (default: 1750 @ 200kHz)
  --move-time-ms <ms>     Servo move_time_ms (default: 20)
  --cooldown <sec>        Rest seconds between runs (default: 1.5)
  --i2c-clk <hz>          Target /dev/i2c-1 clock Hz (default: 200000)
  --policy <path>         Policy binary path (default: models/policy_v2.bin)
  --dry-run               Run strictly in dry_run mode (zero motor motion, tests pipeline)
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --batch-name) BATCH_NAME="$2"; shift 2 ;;
    --repeats) REPEATS="$2"; shift 2 ;;
    --modes) MODES="$2"; shift 2 ;;
    --start-idx) START_IDX="$2"; shift 2 ;;
    --end-idx) END_IDX="$2"; shift 2 ;;
    --indices) INDICES="$2"; shift 2 ;;
    --overwrite) OVERWRITE=1; shift ;;
    --read-mode) READ_MODE="$2"; shift 2 ;;
    --settle-us) SETTLE_US="$2"; shift 2 ;;
    --move-time-ms) MOVE_TIME_MS="$2"; shift 2 ;;
    --cooldown) COOLDOWN_S="$2"; shift 2 ;;
    --i2c-clk) I2C_CLK="$2"; shift 2 ;;
    --policy) POLICY_BIN="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown arg: $1"; usage; exit 1 ;;
  esac
done

OUT_ROOT="${PROJECT_ROOT}/runtime_data/real_logs/${BATCH_NAME}"
MANIFEST="${VAL_DIR}/manifest.json"
RUNNER="${CPP_DIR}/build/rl_runner"

if [[ ! -x "${RUNNER}" ]]; then
  echo "[ERROR] ${RUNNER} not found! Compile cpp_deploy first."
  exit 1
fi
if [[ ! -f "${MANIFEST}" ]]; then
  echo "[ERROR] ${MANIFEST} not found! Export val_23 trajectories and sync first."
  exit 1
fi

echo "========================================================================"
echo " DOFBOT 23-Trajectory Batch Real-Robot Collector"
echo "========================================================================"
echo "  Batch dir   : ${OUT_ROOT}"
echo "  Val indices : ${START_IDX} .. ${END_IDX}"
echo "  Modes       : ${MODES}"
echo "  Repeats     : ${REPEATS}x per trajectory per mode"
echo "  Read mode   : ${READ_MODE} | settle_us=${SETTLE_US} | move_time_ms=${MOVE_TIME_MS}"
echo "  Target I2C  : ${I2C_CLK} Hz | Dry-run: ${DRY_RUN}"
echo "========================================================================"

# 1. Environment pre-flight checks
echo "[Preflight] Checking /dev/i2c-1 exclusivity..."
if fuser /dev/i2c-1 >/dev/null 2>&1; then
  echo "[ERROR] /dev/i2c-1 is currently held by another process!"
  fuser -v /dev/i2c-1 2>&1 || true
  echo "Please stop Web Console (bash ~/arm/scripts/run_server.sh stop) and/or YahboomArm.pyc first!"
  exit 1
fi

echo "[Preflight] Locking Jetson clocks & setting I2C-1 to ${I2C_CLK} Hz..."
sudo jetson_clocks
echo "${I2C_CLK}" | sudo tee /sys/bus/i2c/devices/i2c-1/bus_clk_rate >/dev/null
ACTUAL_CLK="$(cat /sys/bus/i2c/devices/i2c-1/bus_clk_rate)"
echo "[Preflight] Verified bus_clk_rate=${ACTUAL_CLK} Hz, CPU=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq) kHz"

# 2. Parse trajectory list from manifest.json using python3
mapfile -t TRAJ_LIST < <(python3 - "${MANIFEST}" "${START_IDX}" "${END_IDX}" "${INDICES}" <<'PY'
import json, sys
items = json.load(open(sys.argv[1]))
lo, hi = int(sys.argv[2]), int(sys.argv[3])
idx_filter = set(int(x) for x in sys.argv[4].split(",") if x.strip()) if sys.argv[4].strip() else None
for it in items:
    vid = int(it["val_idx"])
    if idx_filter is not None:
        if vid in idx_filter:
            print(f"{it['val_idx']}|{it['dataset_id']}|{it['category']}|{it['stem']}|{it['csv']}|{it['steps']}")
    elif lo <= vid <= hi:
        print(f"{it['val_idx']}|{it['dataset_id']}|{it['category']}|{it['stem']}|{it['csv']}|{it['steps']}")
PY
)

TOTAL_TRAJS="${#TRAJ_LIST[@]}"
IFS=',' read -r -a MODE_ARR <<< "${MODES}"
TOTAL_RUNS=$(( TOTAL_TRAJS * ${#MODE_ARR[@]} * REPEATS ))
EST_MIN=$(python3 -c "print(f'{${TOTAL_RUNS} * (7.5 + ${COOLDOWN_S}) / 60.0:.1f}')")
echo "[Plan] ${TOTAL_TRAJS} trajectories x ${#MODE_ARR[@]} modes x ${REPEATS} repeats = ${TOTAL_RUNS} runs (~${EST_MIN} min)"

if [[ "${DRY_RUN}" -eq 0 ]]; then
  echo ""
  echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
  echo " WARNING: THIS WILL ACTUATE THE REAL PHYSICAL DOFBOT ROBOT!"
  echo " - Confirm workspace around the robot is completely clear."
  echo " - Press Ctrl+C at ANY moment to abort cleanly (progress is saved and"
  echo "   re-running with --batch-name ${BATCH_NAME} will resume automatically)."
  echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
  read -r -p "Type ENABLE_REAL_ROBOT and press Enter to begin: " CONFIRM
  if [[ "${CONFIRM}" != "ENABLE_REAL_ROBOT" ]]; then
    echo "[ABORTED] Confirmation mismatch. Exiting safely."
    exit 2
  fi
fi

mkdir -p "${OUT_ROOT}"
cp "${MANIFEST}" "${OUT_ROOT}/manifest.json"
[[ -f "${CALIB_JSON}" ]] && cp "${CALIB_JSON}" "${OUT_ROOT}/calibration_snapshot.json"

python3 - "${OUT_ROOT}/meta.json" "${BATCH_NAME}" "${MODES}" "${REPEATS}" "${READ_MODE}" "${SETTLE_US}" "${MOVE_TIME_MS}" "${ACTUAL_CLK}" "${POLICY_BIN}" <<'PY'
import json, sys, time
meta = {
    "batch_name": sys.argv[2],
    "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    "modes": sys.argv[3].split(","),
    "repeats": int(sys.argv[4]),
    "read_mode": sys.argv[5],
    "settle_us": int(sys.argv[6]),
    "move_time_ms": int(sys.argv[7]),
    "i2c_clk_hz": int(sys.argv[8]),
    "control_hz": 50.0,
    "policy_bin": sys.argv[9],
}
with open(sys.argv[1], "w") as f:
    json.dump(meta, f, indent=2)
PY

DONE_COUNT=0
SKIP_COUNT=0

for entry in "${TRAJ_LIST[@]}"; do
  IFS='|' read -r VAL_IDX DS_ID CAT STEM CSV_FILE STEPS <<< "${entry}"
  TRAJ_CSV="${VAL_DIR}/${CSV_FILE}"

  for mode in "${MODE_ARR[@]}"; do
    MODE_DIR="${OUT_ROOT}/${mode}/${STEM}"
    mkdir -p "${MODE_DIR}"

    for rep in $(seq -w 1 "${REPEATS}"); do
      OUT_CSV="${MODE_DIR}/rep_${rep}.csv"
      DONE_COUNT=$(( DONE_COUNT + 1 ))

      # Resume support: skip if already recorded completely (unless --overwrite is set)
      if [[ "${OVERWRITE}" -eq 0 && -f "${OUT_CSV}" ]]; then
        LINES=$(wc -l < "${OUT_CSV}")
        if [[ "${LINES}" -ge "${STEPS}" ]]; then
          SKIP_COUNT=$(( SKIP_COUNT + 1 ))
          echo "[${DONE_COUNT}/${TOTAL_RUNS}] SKIP (already done): ${mode} / ${STEM} / rep_${rep}"
          continue
        fi
      fi

      echo ""
      echo "------------------------------------------------------------------------"
      echo "[${DONE_COUNT}/${TOTAL_RUNS}] RUNNING: mode=${mode} | val_${VAL_IDX} (${CAT}) | rep ${rep}/${REPEATS}"
      echo "------------------------------------------------------------------------"

      if [[ "${DRY_RUN}" -eq 1 ]]; then
        "${RUNNER}" \
          --mode dry_run \
          --read-mode "${READ_MODE}" \
          --policy "${POLICY_BIN}" \
          --traj "${TRAJ_CSV}" \
          --calib "${CALIB_JSON}" \
          --hz 50 \
          --settle-us "${SETTLE_US}" \
          --move-time-ms "${MOVE_TIME_MS}" \
          --out "${OUT_CSV}"
      else
        printf "ENABLE_REAL_ROBOT\n" | "${RUNNER}" \
          --mode "${mode}" \
          --read-mode "${READ_MODE}" \
          --policy "${POLICY_BIN}" \
          --traj "${TRAJ_CSV}" \
          --calib "${CALIB_JSON}" \
          --hz 50 \
          --settle-us "${SETTLE_US}" \
          --move-time-ms "${MOVE_TIME_MS}" \
          --out "${OUT_CSV}" \
          --arm-actuate-real
      fi

      sleep "${COOLDOWN_S}"
    done
  done
done

echo ""
echo "========================================================================"
echo " Batch Complete! Total=${TOTAL_RUNS}, Skipped=${SKIP_COUNT}"
echo " Output saved in: ${OUT_ROOT}"
echo " Pull to local machine with: ./scripts/pull_data.sh"
echo "========================================================================"

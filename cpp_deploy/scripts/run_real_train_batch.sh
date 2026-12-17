#!/usr/bin/env bash
# ==============================================================================
# Resumable Real-Robot Training & SysID Collection Script for World Model Fine-Tuning
#
# Runs on Jetson over cpp_deploy/data/real_train_88/ (80 stratified train + 8 SysID
# trajectories, strictly disjoint from the 23 validation trajectories!).
#
# Supported collection modes (--modes):
#   open_loop    : Pure reference trajectory (zero residual action)
#   ppo          : Closed-loop policy (models/policy_v2.bin)
#   ppo_explore  : PPO + smooth AR(1) Gaussian exploration noise (std=0.14, alpha=0.75)
#   ppo_boost    : 1.25x amplified PPO residual + light noise (std=0.06, alpha=0.80)
#   ol_explore   : Open-loop + smooth AR(1) exploration noise (std=0.16, alpha=0.78)
#
# Examples:
#   # Full recommended batch (88 trajs x 3 modes x 1 rep = 264 runs, ~38 min, resumable!)
#   bash cpp_deploy/scripts/run_real_train_batch.sh --batch-name train88_v1
#
#   # Collect in two halves (e.g., first 44 trajs, then remaining 44 + SysID)
#   bash cpp_deploy/scripts/run_real_train_batch.sh --batch-name train88_v1 --start-idx 0 --end-idx 43
#   bash cpp_deploy/scripts/run_real_train_batch.sh --batch-name train88_v1 --start-idx 44 --end-idx 87
#
#   # SysID trajectories only (indices 80..87) with open_loop + ol_explore
#   bash cpp_deploy/scripts/run_real_train_batch.sh --batch-name train88_v1 --start-idx 80 --end-idx 87 --modes open_loop,ol_explore
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CPP_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PROJECT_ROOT="$(cd "${CPP_DIR}/.." && pwd)"

BATCH_NAME="train88_$(date +%Y-%m-%d_%H-%M-%S)"
REPEATS=1
MODES="open_loop,ppo,ppo_explore"
START_IDX=0
END_IDX=999
INDICES=""
OVERWRITE=0
READ_MODE="arm5_sync"
SETTLE_US=1750
MOVE_TIME_MS=20
COOLDOWN_S=1.2
I2C_CLK=200000
POLICY_BIN="${CPP_DIR}/models/policy_v2.bin"
CALIB_JSON="${PROJECT_ROOT}/runtime_data/calibration.json"
DATA_DIR="${CPP_DIR}/data/real_train_88"
EXPLORE_STD="0.14"
EXPLORE_ALPHA="0.75"
DRY_RUN=0

usage() {
  cat <<EOF
Usage: $0 [options]
  --batch-name <name>     Output folder name under runtime_data/real_logs/ (reuse to RESUME!)
  --data-dir <path>       Trajectory folder with manifest.json (default: cpp_deploy/data/real_train_88)
  --repeats <N>           Repeats per trajectory per mode (default: 1)
  --modes <list>          Comma-separated modes: open_loop,ppo,ppo_explore,ppo_boost,ol_explore
                          (default: open_loop,ppo,ppo_explore)
  --start-idx <idx>       First train_idx to run (default: 0)
  --end-idx <idx>         Last train_idx to run (default: all)
  --indices <list>        Optional comma-separated train_idx list
  --explore-std <float>   AR(1) exploration noise std for ppo_explore (default: 0.14)
  --explore-alpha <float> AR(1) smoothing alpha (default: 0.75)
  --overwrite             Overwrite existing rep_*.csv instead of skipping
  --read-mode <mode>      arm5_sync (default) or all6
  --settle-us <us>        I2C read settle delay us (default: 1750 @ 200kHz)
  --move-time-ms <ms>     Servo move_time_ms (default: 20)
  --cooldown <sec>        Rest seconds between runs (default: 1.2)
  --i2c-clk <hz>          Target /dev/i2c-1 clock Hz (default: 200000)
  --policy <path>         Policy binary path (default: models/policy_v2.bin)
  --dry-run               Run strictly in dry_run mode (zero motor motion)
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --batch-name) BATCH_NAME="$2"; shift 2 ;;
    --data-dir) DATA_DIR="$2"; shift 2 ;;
    --repeats) REPEATS="$2"; shift 2 ;;
    --modes) MODES="$2"; shift 2 ;;
    --start-idx) START_IDX="$2"; shift 2 ;;
    --end-idx) END_IDX="$2"; shift 2 ;;
    --indices) INDICES="$2"; shift 2 ;;
    --explore-std) EXPLORE_STD="$2"; shift 2 ;;
    --explore-alpha) EXPLORE_ALPHA="$2"; shift 2 ;;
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
MANIFEST="${DATA_DIR}/manifest.json"
RUNNER="${CPP_DIR}/build/rl_runner"

if [[ ! -x "${RUNNER}" ]]; then
  echo "[ERROR] ${RUNNER} not found! Recompile cpp_deploy/build on Jetson first."
  exit 1
fi
if [[ ! -f "${MANIFEST}" ]]; then
  echo "[ERROR] ${MANIFEST} not found! Run export_real_train_set.py and sync first."
  exit 1
fi

echo "========================================================================"
echo " DOFBOT Real-Robot World Model Training Data Collector"
echo "========================================================================"
echo "  Batch dir   : ${OUT_ROOT}"
echo "  Data dir    : ${DATA_DIR}"
echo "  Modes       : ${MODES} (explore_std=${EXPLORE_STD}, alpha=${EXPLORE_ALPHA})"
echo "  Repeats     : ${REPEATS}x | Read mode: ${READ_MODE} | settle_us=${SETTLE_US}"
echo "  Target I2C  : ${I2C_CLK} Hz | Dry-run: ${DRY_RUN}"
echo "========================================================================"

if [[ "${DRY_RUN}" -eq 0 ]]; then
  echo "[Preflight] Checking /dev/i2c-1 exclusivity..."
  if fuser /dev/i2c-1 >/dev/null 2>&1; then
    echo "[ERROR] /dev/i2c-1 is currently held by another process!"
    fuser -v /dev/i2c-1 2>&1 || true
    exit 1
  fi
  echo "[Preflight] Locking Jetson clocks & setting I2C-1 to ${I2C_CLK} Hz..."
  sudo jetson_clocks
  echo "${I2C_CLK}" | sudo tee /sys/bus/i2c/devices/i2c-1/bus_clk_rate >/dev/null
  ACTUAL_CLK="$(cat /sys/bus/i2c/devices/i2c-1/bus_clk_rate)"
  echo "[Preflight] Verified bus_clk_rate=${ACTUAL_CLK} Hz"
else
  ACTUAL_CLK=0
fi

mapfile -t TRAJ_LIST < <(python3 - "${MANIFEST}" "${START_IDX}" "${END_IDX}" "${INDICES}" <<'PY'
import json, sys
items = json.load(open(sys.argv[1]))
lo, hi = int(sys.argv[2]), int(sys.argv[3])
idx_filter = set(int(x) for x in sys.argv[4].split(",") if x.strip()) if sys.argv[4].strip() else None
for it in items:
    tid = int(it["train_idx"])
    if idx_filter is not None:
        if tid in idx_filter:
            print(f"{tid}|{it['dataset_id']}|{it['category']}|{it['stem']}|{it['csv']}|{it['steps']}")
    elif lo <= tid <= hi:
        print(f"{tid}|{it['dataset_id']}|{it['category']}|{it['stem']}|{it['csv']}|{it['steps']}")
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
  echo " - Press Ctrl+C at ANY moment to pause cleanly (re-run with"
  echo "   --batch-name ${BATCH_NAME} to resume automatically)."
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

python3 - "${OUT_ROOT}/meta.json" "${BATCH_NAME}" "${MODES}" "${REPEATS}" "${READ_MODE}" "${SETTLE_US}" "${MOVE_TIME_MS}" "${ACTUAL_CLK}" "${POLICY_BIN}" "${EXPLORE_STD}" "${EXPLORE_ALPHA}" <<'PY'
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
    "explore_std": float(sys.argv[10]),
    "explore_alpha": float(sys.argv[11]),
}
with open(sys.argv[1], "w") as f:
    json.dump(meta, f, indent=2)
PY

DONE_COUNT=0
SKIP_COUNT=0

for entry in "${TRAJ_LIST[@]}"; do
  IFS='|' read -r TR_IDX DS_ID CAT STEM CSV_FILE STEPS <<< "${entry}"
  TRAJ_CSV="${DATA_DIR}/${CSV_FILE}"

  for mode in "${MODE_ARR[@]}"; do
    MODE_DIR="${OUT_ROOT}/${mode}/${STEM}"
    mkdir -p "${MODE_DIR}"

    for rep in $(seq -w 1 "${REPEATS}"); do
      OUT_CSV="${MODE_DIR}/rep_${rep}.csv"
      DONE_COUNT=$(( DONE_COUNT + 1 ))

      if [[ "${OVERWRITE}" -eq 0 && -f "${OUT_CSV}" ]]; then
        LINES=$(wc -l < "${OUT_CSV}")
        if [[ "${LINES}" -ge "${STEPS}" ]]; then
          SKIP_COUNT=$(( SKIP_COUNT + 1 ))
          echo "[${DONE_COUNT}/${TOTAL_RUNS}] SKIP: ${mode} / ${STEM} / rep_${rep}"
          continue
        fi
      fi

      # Map high-level collection mode -> rl_runner CLI flags
      RUN_MODE="open_loop"
      ACT_SCALE="1.0"
      NOISE_STD="0.0"
      NOISE_ALPHA="${EXPLORE_ALPHA}"
      SEED=$(( 1000 + TR_IDX * 17 + 10#${rep} * 101 ))

      case "${mode}" in
        open_loop)   RUN_MODE="open_loop"; ACT_SCALE="1.0"; NOISE_STD="0.0" ;;
        ppo)         RUN_MODE="ppo";       ACT_SCALE="1.0"; NOISE_STD="0.0" ;;
        ppo_explore) RUN_MODE="ppo";       ACT_SCALE="1.0"; NOISE_STD="${EXPLORE_STD}" ;;
        ppo_boost)   RUN_MODE="ppo";       ACT_SCALE="1.25"; NOISE_STD="0.06"; NOISE_ALPHA="0.80" ;;
        ol_explore)  RUN_MODE="open_loop"; ACT_SCALE="1.0"; NOISE_STD="0.16"; NOISE_ALPHA="0.78" ;;
        *) echo "[ERROR] Unknown collection mode: ${mode}"; exit 1 ;;
      esac

      echo ""
      echo "------------------------------------------------------------------------"
      echo "[${DONE_COUNT}/${TOTAL_RUNS}] RUNNING: mode=${mode} (cli=${RUN_MODE}, scale=${ACT_SCALE}, noise=${NOISE_STD}) | tr_${TR_IDX} (${CAT}) | rep ${rep}/${REPEATS}"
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
          --action-scale "${ACT_SCALE}" \
          --explore-noise "${NOISE_STD}" \
          --explore-alpha "${NOISE_ALPHA}" \
          --seed "${SEED}" \
          --out "${OUT_CSV}"
      else
        printf "ENABLE_REAL_ROBOT\n" | "${RUNNER}" \
          --mode "${RUN_MODE}" \
          --read-mode "${READ_MODE}" \
          --policy "${POLICY_BIN}" \
          --traj "${TRAJ_CSV}" \
          --calib "${CALIB_JSON}" \
          --hz 50 \
          --settle-us "${SETTLE_US}" \
          --move-time-ms "${MOVE_TIME_MS}" \
          --action-scale "${ACT_SCALE}" \
          --explore-noise "${NOISE_STD}" \
          --explore-alpha "${NOISE_ALPHA}" \
          --seed "${SEED}" \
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

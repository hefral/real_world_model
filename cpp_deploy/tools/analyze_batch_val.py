#!/usr/bin/env python3
"""
Analyze a multi-repeat 23-trajectory real-robot batch collected by run_val23_batch.sh.

For each trajectory and mode (open_loop / ppo):
  1. Converts every rep_XX.csv -> rep_XX.npz (DEPLOY.md §7.3 format)
  2. Averages across repeats (mean trajectory + per-repeat mean ± std metrics) to
     suppress random sensor/servo noise, saving `<stem>_avg.npz`
  3. Compares Real Open-Loop vs Real PPO vs Matched-Delay Sim PPO across all 23 trajectories
  4. Exports summary_23val.csv + high-res 23-trajectory comparison chart PNG
"""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def convert_csv_to_npz(csv_path: Path, npz_path: Path, val_idx: int, dataset_id: int, category: str, move_time_ms: int):
    tool = Path(__file__).resolve().parent / "csv_to_npz.py"
    subprocess.run(
        [
            sys.executable, str(tool), str(csv_path), str(npz_path),
            "--val-idx", str(val_idx),
            "--dataset-id", str(dataset_id),
            "--category", str(category),
            "--move-time-ms", str(move_time_ms),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )


def aggregate_repeats(rep_npzs: list[Path], out_avg_npz: Path, meta_item: dict, move_time_ms: int):
    runs = [np.load(p) for p in rep_npzs]
    T = min(len(r["t"]) for r in runs)

    def stack_mean(key):
        return np.mean(np.stack([r[key][:T] for r in runs], axis=0), axis=0)

    def stack_std(key):
        return np.std(np.stack([r[key][:T] for r in runs], axis=0), axis=0)

    q_des_deg = runs[0]["q_des_deg"][:T].astype(np.float32)
    q_act_mean = stack_mean("q_actual_deg").astype(np.float32)
    q_act_std = stack_std("q_actual_deg").astype(np.float32)
    q_cmd_mean = stack_mean("q_cmd_deg").astype(np.float32)
    ee_des = runs[0]["ee_pos_des"][:T].astype(np.float32)
    ee_act_mean = stack_mean("ee_pos_actual").astype(np.float32)
    ee_quat_des = runs[0]["ee_quat_des"][:T].astype(np.float32)
    ee_quat_act = stack_mean("ee_quat_actual").astype(np.float32)
    # Re-normalize averaged quaternion
    qnorm = np.maximum(np.linalg.norm(ee_quat_act, axis=-1, keepdims=True), 1e-8)
    ee_quat_act = (ee_quat_act / qnorm).astype(np.float32)

    # Metrics from BOTH individual repeats (mean ± std) and the averaged trajectory
    rep_arm_maes = [float(r["joint_err_deg"][:T, :5].mean()) for r in runs]
    rep_ee_means = [float(r["ee_err_mm"][:T].mean()) for r in runs]
    rep_ori_means = [float(r["ori_err_deg"][:T].mean()) for r in runs]
    rep_valid_arm5 = [float(r["read_valid"][:T, :5].mean() * 100.0) for r in runs]
    rep_dt_p99 = [float(np.percentile(r["loop_dt_ms"][1:T], 99)) for r in runs]

    avg_joint_err = np.abs(q_des_deg - q_act_mean).astype(np.float32)
    avg_ee_err = (np.linalg.norm(ee_des - ee_act_mean, axis=-1) * 1000.0).astype(np.float32)
    avg_ori_err = stack_mean("ori_err_deg").astype(np.float32)

    out_avg_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_avg_npz,
        val_idx=np.int32(meta_item["val_idx"]),
        dataset_id=np.int32(meta_item["dataset_id"]),
        category=str(meta_item["category"]),
        move_time_ms=np.int32(move_time_ms),
        num_repeats=np.int32(len(runs)),
        t=runs[0]["t"][:T].astype(np.float32),
        q_des_deg=q_des_deg,
        q_actual_deg=q_act_mean,
        q_actual_deg_std=q_act_std,
        q_cmd_deg=q_cmd_mean,
        q_des_rad=np.radians(q_des_deg - 90.0).astype(np.float32),
        q_actual_rad=np.radians(q_act_mean - 90.0).astype(np.float32),
        q_cmd_rad=np.radians(q_cmd_mean - 90.0).astype(np.float32),
        ee_pos_des=ee_des,
        ee_pos_actual=ee_act_mean,
        ee_quat_des=ee_quat_des,
        ee_quat_actual=ee_quat_act,
        joint_err_deg=avg_joint_err,
        ee_err_mm=avg_ee_err,
        ori_err_deg=avg_ori_err,
        raw_action=stack_mean("raw_action").astype(np.float32),
        read_valid=np.all(np.stack([r["read_valid"][:T] for r in runs], axis=0), axis=0),
        loop_dt_ms=stack_mean("loop_dt_ms").astype(np.float32),
        t_read_ms=stack_mean("t_read_ms").astype(np.float32),
        t_infer_ms=stack_mean("t_infer_ms").astype(np.float32),
        t_write_ms=stack_mean("t_write_ms").astype(np.float32),
    )

    return {
        "n_reps": len(runs),
        "arm_mae_mean": float(np.mean(rep_arm_maes)),
        "arm_mae_std": float(np.std(rep_arm_maes)),
        "avg_traj_arm_mae": float(avg_joint_err[:, :5].mean()),
        "ee_mm_mean": float(np.mean(rep_ee_means)),
        "ee_mm_std": float(np.std(rep_ee_means)),
        "avg_traj_ee_mm": float(avg_ee_err.mean()),
        "ori_deg_mean": float(np.mean(rep_ori_means)),
        "repeatability_deg": float(q_act_std[:, :5].mean()),
        "valid_arm5_pct": float(np.mean(rep_valid_arm5)),
        "dt_p99_ms": float(np.mean(rep_dt_p99)),
    }


def main():
    parser = argparse.ArgumentParser(description="Analyze 23-trajectory multi-repeat real batch vs Sim")
    parser.add_argument("batch_dir", help="Path to runtime_data/real_logs/<batch_name>")
    parser.add_argument("--sim-dir", default=None, help="Sim eval trajectories/ dir for 1:1 comparison")
    args = parser.parse_args()

    batch_dir = Path(args.batch_dir)
    manifest = json.loads((batch_dir / "manifest.json").read_text(encoding="utf-8"))
    meta = json.loads((batch_dir / "meta.json").read_text(encoding="utf-8")) if (batch_dir / "meta.json").is_file() else {}
    move_time_ms = int(meta.get("move_time_ms", 20))
    sim_dir = Path(args.sim_dir) if args.sim_dir else None

    rows = []
    for item in manifest:
        stem = item["stem"]
        row = {
            "val_idx": item["val_idx"],
            "dataset_id": item["dataset_id"],
            "category": item["category"],
            "stem": stem,
        }

        for mode in ["open_loop", "ppo"]:
            mode_dir = batch_dir / mode / stem
            rep_csvs = sorted(mode_dir.glob("rep_*.csv")) if mode_dir.is_dir() else []
            if not rep_csvs:
                continue
            rep_npzs = []
            for c in rep_csvs:
                n = c.with_suffix(".npz")
                convert_csv_to_npz(c, n, item["val_idx"], item["dataset_id"], item["category"], move_time_ms)
                rep_npzs.append(n)
            avg_npz = batch_dir / "averaged" / mode / f"{stem}.npz"
            st = aggregate_repeats(rep_npzs, avg_npz, item, move_time_ms)
            for k, v in st.items():
                row[f"{mode}_{k}"] = v

        if sim_dir and (sim_dir / f"{stem}.npz").is_file():
            s = np.load(sim_dir / f"{stem}.npz")
            row["sim_arm_mae"] = float(s["joint_err_deg"][:, :5].mean())
            row["sim_ee_mm"] = float(s["ee_err_mm"].mean())
            row["sim_ori_deg"] = float(s["ori_err_deg"].mean())

        rows.append(row)

    # Save summary CSV
    all_keys = []
    for r in rows:
        for k in r.keys():
            if k not in all_keys:
                all_keys.append(k)
    summary_csv = batch_dir / "summary_23val.csv"
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=all_keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    # Print summary table
    print(f"\n=== 23-Trajectory Real-Robot Batch Summary ({batch_dir.name}) ===")
    ol_maes = [r["open_loop_arm_mae_mean"] for r in rows if "open_loop_arm_mae_mean" in r]
    ppo_maes = [r["ppo_arm_mae_mean"] for r in rows if "ppo_arm_mae_mean" in r]
    ol_ees = [r["open_loop_ee_mm_mean"] for r in rows if "open_loop_ee_mm_mean" in r]
    ppo_ees = [r["ppo_ee_mm_mean"] for r in rows if "ppo_ee_mm_mean" in r]
    sim_maes = [r["sim_arm_mae"] for r in rows if "sim_arm_mae" in r]
    sim_ees = [r["sim_ee_mm"] for r in rows if "sim_ee_mm" in r]

    if ol_maes:
        print(f"  Real Open-Loop ({len(ol_maes)} trajs): Arm MAE={np.mean(ol_maes):.3f}° | EE={np.mean(ol_ees):.2f} mm")
    if ppo_maes:
        print(f"  Real PPO       ({len(ppo_maes)} trajs): Arm MAE={np.mean(ppo_maes):.3f}° | EE={np.mean(ppo_ees):.2f} mm")
    if sim_maes:
        print(f"  Sim PPO        ({len(sim_maes)} trajs): Arm MAE={np.mean(sim_maes):.3f}° | EE={np.mean(sim_ees):.2f} mm")
    print(f"  Saved CSV -> {summary_csv}")

    # Plot 23-trajectory comparison bar chart
    valid_rows = [r for r in rows if "open_loop_arm_mae_mean" in r or "ppo_arm_mae_mean" in r]
    if valid_rows:
        plt.rcParams.update({
            "figure.facecolor": "#0e1116", "axes.facecolor": "#161b22",
            "axes.edgecolor": "#30363d", "axes.labelcolor": "#e6edf3",
            "text.color": "#e6edf3", "xtick.color": "#8b949e", "ytick.color": "#8b949e",
            "grid.color": "#262c36", "grid.linestyle": "--",
        })
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(18, 9.5), dpi=140, sharex=True)
        xs = np.arange(len(valid_rows))
        w = 0.27
        labels = [f"v{r['val_idx']:02d}\n{r['category'][:12]}" for r in valid_rows]

        if any("open_loop_arm_mae_mean" in r for r in valid_rows):
            y = [r.get("open_loop_arm_mae_mean", 0) for r in valid_rows]
            ye = [r.get("open_loop_arm_mae_std", 0) for r in valid_rows]
            ax1.bar(xs - w, y, width=w, yerr=ye, capsize=2, color="#f0883e", label="Real Open-Loop")
            y2 = [r.get("open_loop_ee_mm_mean", 0) for r in valid_rows]
            y2e = [r.get("open_loop_ee_mm_std", 0) for r in valid_rows]
            ax2.bar(xs - w, y2, width=w, yerr=y2e, capsize=2, color="#f0883e", label="Real Open-Loop")
        if any("ppo_arm_mae_mean" in r for r in valid_rows):
            y = [r.get("ppo_arm_mae_mean", 0) for r in valid_rows]
            ye = [r.get("ppo_arm_mae_std", 0) for r in valid_rows]
            ax1.bar(xs, y, width=w, yerr=ye, capsize=2, color="#58a6ff", label="Real PPO")
            y2 = [r.get("ppo_ee_mm_mean", 0) for r in valid_rows]
            y2e = [r.get("ppo_ee_mm_std", 0) for r in valid_rows]
            ax2.bar(xs, y2, width=w, yerr=y2e, capsize=2, color="#58a6ff", label="Real PPO")
        if any("sim_arm_mae" in r for r in valid_rows):
            ax1.bar(xs + w, [r.get("sim_arm_mae", 0) for r in valid_rows], width=w, color="#bc8cff", label="Sim PPO")
            ax2.bar(xs + w, [r.get("sim_ee_mm", 0) for r in valid_rows], width=w, color="#bc8cff", label="Sim PPO")

        ax1.set_ylabel("Arm MAE S1..S5 (deg)")
        ax1.set_title(f"DOFBOT 23-Trajectory Validation: Real Open-Loop vs Real PPO vs Sim ({batch_dir.name})", fontweight="bold")
        ax1.grid(True, axis="y")
        ax1.legend(facecolor="#0e1116")

        ax2.set_ylabel("End-Effector 3D Error (mm)")
        ax2.set_xticks(xs)
        ax2.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
        ax2.grid(True, axis="y")
        ax2.legend(facecolor="#0e1116")

        out_png = batch_dir / "summary_23val.png"
        fig.savefig(out_png, bbox_inches="tight", facecolor=fig.get_facecolor())
        print(f"  Saved Plot -> {out_png}")


if __name__ == "__main__":
    main()

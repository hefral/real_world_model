#!/usr/bin/env python3
"""
Analyze a multi-repeat 23-trajectory real-robot batch collected by run_val23_batch.sh
against 50ms-matched and 0ms-delay MuJoCo PPO simulation evaluation data.

Outputs inside <batch_dir>/:
  - averaged/ppo/val_XX_*.npz                  Multi-repeat averaged Real PPO trajectories
  - summary_23val.csv                          Per-trajectory metrics + Sim-to-Real gaps
  - val23_sim50_vs_real_bars.png               3-panel 23-trajectory grouped bar chart (Sim 0ms vs Real PPO vs Sim 50ms)
  - val23_error_histograms.png                 4-panel tracking error & Sim-to-Real difference histograms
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
    qnorm = np.maximum(np.linalg.norm(ee_quat_act, axis=-1, keepdims=True), 1e-8)
    ee_quat_act = (ee_quat_act / qnorm).astype(np.float32)

    rep_arm_maes = [float(r["joint_err_deg"][:T, :5].mean()) for r in runs]
    rep_ee_means = [float(r["ee_err_mm"][:T].mean()) for r in runs]
    rep_ori_means = [float(r["ori_err_deg"][:T].mean()) for r in runs]
    rep_valid_arm5 = [float(r["read_valid"][:T, :5].mean() * 100.0) for r in runs]
    rep_valid_s1 = [float(r["read_valid"][:T, 0].mean() * 100.0) for r in runs]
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

    stats = {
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
        "valid_s1_pct": float(np.mean(rep_valid_s1)),
        "dt_p99_ms": float(np.mean(rep_dt_p99)),
    }
    avg_arrays = {
        "q_des_deg": q_des_deg,
        "q_actual_deg": q_act_mean,
        "ee_pos_des": ee_des,
        "ee_pos_actual": ee_act_mean,
        "joint_err_deg": avg_joint_err,
        "ee_err_mm": avg_ee_err,
    }
    return stats, avg_arrays


def main():
    parser = argparse.ArgumentParser(description="Analyze 23-trajectory Real PPO vs Sim 50ms vs Sim 0ms")
    parser.add_argument("batch_dir", help="Path to runtime_data/real_logs/<batch_name>")
    parser.add_argument(
        "--sim-dir",
        default="rl/logs/rsl_rl/dofbot_track/2026-12-16_21-58-37_ppo_sim2real_v2/eval/model_1999_val_delay50ms/trajectories",
        help="50ms-matched Sim PPO eval trajectories/ dir",
    )
    parser.add_argument(
        "--sim0-dir",
        default="rl/logs/rsl_rl/dofbot_track/2026-12-16_21-58-37_ppo_sim2real_v2/eval/model_1999_val_delay0ms/trajectories",
        help="0ms-delay Sim PPO eval trajectories/ dir",
    )
    args = parser.parse_args()

    batch_dir = Path(args.batch_dir)
    manifest = json.loads((batch_dir / "manifest.json").read_text(encoding="utf-8"))
    meta = json.loads((batch_dir / "meta.json").read_text(encoding="utf-8")) if (batch_dir / "meta.json").is_file() else {}
    move_time_ms = int(meta.get("move_time_ms", 20))
    sim_dir = Path(args.sim_dir) if args.sim_dir else None
    sim0_dir = Path(args.sim0_dir) if args.sim0_dir else None

    rows = []
    # Collect per-timestep arrays across all 23 trajectories for detailed histograms
    all_sim0_jerr = []
    all_ppo_jerr = []
    all_sim50_jerr = []
    all_sim0_ee = []
    all_ppo_ee = []
    all_sim50_ee = []
    all_s2r_signed_q = []    # q_real_ppo - q_sim50 (deg, S1..S5)
    all_s2r_ee_dist = []     # ||ee_real_ppo - ee_sim50|| (mm)
    all_s2r0_ee_dist = []    # ||ee_real_ppo - ee_sim0|| (mm)

    for item in manifest:
        stem = item["stem"]
        row = {
            "val_idx": item["val_idx"],
            "dataset_id": item["dataset_id"],
            "category": item["category"],
            "stem": stem,
        }

        # Process Real PPO repeats
        ppo_avg = None
        mode_dir = batch_dir / "ppo" / stem
        rep_csvs = sorted(mode_dir.glob("rep_*.csv")) if mode_dir.is_dir() else []
        if rep_csvs:
            rep_npzs = []
            for c in rep_csvs:
                n = c.with_suffix(".npz")
                if not n.is_file():
                    convert_csv_to_npz(c, n, item["val_idx"], item["dataset_id"], item["category"], move_time_ms)
                rep_npzs.append(n)
            avg_npz = batch_dir / "averaged" / "ppo" / f"{stem}.npz"
            st, ppo_avg = aggregate_repeats(rep_npzs, avg_npz, item, move_time_ms)
            for k, v in st.items():
                row[f"ppo_{k}"] = v
            all_ppo_jerr.append(ppo_avg["joint_err_deg"][:, :5].mean(axis=1))
            all_ppo_ee.append(ppo_avg["ee_err_mm"])

        # Process Sim PPO 0ms delay
        if sim0_dir and (sim0_dir / f"{stem}.npz").is_file():
            s0 = np.load(sim0_dir / f"{stem}.npz")
            row["sim0_arm_mae"] = float(s0["joint_err_deg"][:, :5].mean())
            row["sim0_ee_mm"] = float(s0["ee_err_mm"].mean())
            row["sim0_ori_deg"] = float(s0["ori_err_deg"].mean())
            all_sim0_jerr.append(s0["joint_err_deg"][:, :5].mean(axis=1))
            all_sim0_ee.append(s0["ee_err_mm"])

            if ppo_avg is not None:
                T0 = min(len(ppo_avg["q_actual_deg"]), len(s0["q_actual_deg"]))
                dq0 = ppo_avg["q_actual_deg"][:T0, :5] - s0["q_actual_deg"][:T0, :5]
                dee0 = np.linalg.norm(ppo_avg["ee_pos_actual"][:T0] - s0["ee_pos_actual"][:T0], axis=-1) * 1000.0
                row["s2r0_curve_jmae_deg"] = float(np.abs(dq0).mean())
                row["s2r0_curve_ee_mm"] = float(dee0.mean())
                all_s2r0_ee_dist.append(dee0)

        # Process Sim PPO 50ms delay
        if sim_dir and (sim_dir / f"{stem}.npz").is_file():
            s = np.load(sim_dir / f"{stem}.npz")
            row["sim_arm_mae"] = float(s["joint_err_deg"][:, :5].mean())
            row["sim_ee_mm"] = float(s["ee_err_mm"].mean())
            row["sim_ori_deg"] = float(s["ori_err_deg"].mean())

            all_sim50_jerr.append(s["joint_err_deg"][:, :5].mean(axis=1))
            all_sim50_ee.append(s["ee_err_mm"])

            if ppo_avg is not None:
                T = min(len(ppo_avg["q_actual_deg"]), len(s["q_actual_deg"]))
                row["gap_arm_mae_deg"] = row["ppo_arm_mae_mean"] - row["sim_arm_mae"]
                row["gap_ee_mm"] = row["ppo_ee_mm_mean"] - row["sim_ee_mm"]
                row["gap_ori_deg"] = row["ppo_ori_deg_mean"] - row["sim_ori_deg"]

                dq = ppo_avg["q_actual_deg"][:T, :5] - s["q_actual_deg"][:T, :5]
                dee = np.linalg.norm(ppo_avg["ee_pos_actual"][:T] - s["ee_pos_actual"][:T], axis=-1) * 1000.0
                row["s2r_curve_jmae_deg"] = float(np.abs(dq).mean())
                row["s2r_curve_jrmse_deg"] = float(np.sqrt(np.mean(dq ** 2)))
                row["s2r_curve_ee_mm"] = float(dee.mean())

                all_s2r_signed_q.append(dq.reshape(-1))
                all_s2r_ee_dist.append(dee)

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

    # Print detailed per-trajectory table
    print(f"\n==================== 23-TRAJECTORY SIM (0ms) vs REAL PPO (3x AVG) vs SIM (50ms) ({batch_dir.name}) ====================")
    print("Idx | Category                | Sim0_Arm | PPO_Arm | Sim50_Arm | ΔArm(R-S50) | Curve_q | Sim0_EE | PPO_EE | Sim50_EE | ΔEE(R-S50) | Curve_EE | RepStd | Valid%")
    print("----+-------------------------+----------+---------+-----------+-------------+---------+---------+--------+----------+------------+----------+--------+-------")
    for r in rows:
        print(
            f"v{r['val_idx']:02d} | {r['category']:23s} | "
            f"{r.get('sim0_arm_mae', 0):7.2f}° | "
            f"{r.get('ppo_arm_mae_mean', 0):6.2f}° | "
            f"{r.get('sim_arm_mae', 0):8.2f}° | "
            f"{r.get('gap_arm_mae_deg', 0):+10.2f}° | "
            f"{r.get('s2r_curve_jmae_deg', 0):6.2f}° | "
            f"{r.get('sim0_ee_mm', 0):6.1f}m | "
            f"{r.get('ppo_ee_mm_mean', 0):5.1f}m | "
            f"{r.get('sim_ee_mm', 0):7.1f}m | "
            f"{r.get('gap_ee_mm', 0):+9.1f}m | "
            f"{r.get('s2r_curve_ee_mm', 0):7.1f}m | "
            f"{r.get('ppo_repeatability_deg', 0):5.2f}° | "
            f"{r.get('ppo_valid_arm5_pct', 0):5.1f}%"
        )

    def m(k): return float(np.mean([r[k] for r in rows if k in r]))
    def sd(k): return float(np.std([r[k] for r in rows if k in r]))

    print("----+-------------------------+----------+---------+-----------+-------------+---------+---------+--------+----------+------------+----------+--------+-------")
    print(
        f"AVG | ALL 23 VAL TRAJECTORIES | "
        f"{m('sim0_arm_mae'):7.2f}° | "
        f"{m('ppo_arm_mae_mean'):6.2f}° | "
        f"{m('sim_arm_mae'):8.2f}° | "
        f"{m('gap_arm_mae_deg'):+10.2f}° | "
        f"{m('s2r_curve_jmae_deg'):6.2f}° | "
        f"{m('sim0_ee_mm'):6.1f}m | "
        f"{m('ppo_ee_mm_mean'):5.1f}m | "
        f"{m('sim_ee_mm'):7.1f}m | "
        f"{m('gap_ee_mm'):+9.1f}m | "
        f"{m('s2r_curve_ee_mm'):7.1f}m | "
        f"{m('ppo_repeatability_deg'):5.2f}° | "
        f"{m('ppo_valid_arm5_pct'):5.1f}%"
    )
    print(f"\nOverall Summary:")
    print(f"  Sim PPO (0ms)   (23)  : Arm MAE = {m('sim0_arm_mae'):.3f} ± {sd('sim0_arm_mae'):.3f} deg | EE = {m('sim0_ee_mm'):.2f} ± {sd('sim0_ee_mm'):.2f} mm")
    print(f"  Real PPO        (23x3): Arm MAE = {m('ppo_arm_mae_mean'):.3f} ± {sd('ppo_arm_mae_mean'):.3f} deg | EE = {m('ppo_ee_mm_mean'):.2f} ± {sd('ppo_ee_mm_mean'):.2f} mm | Repeatability = {m('ppo_repeatability_deg'):.3f} deg")
    print(f"  Sim PPO (50ms)  (23)  : Arm MAE = {m('sim_arm_mae'):.3f} ± {sd('sim_arm_mae'):.3f} deg | EE = {m('sim_ee_mm'):.2f} ± {sd('sim_ee_mm'):.2f} mm")
    print(f"  Gap Real vs Sim50ms   : ΔArm = {m('gap_arm_mae_deg'):+.3f} deg | ΔEE = {m('gap_ee_mm'):+.2f} mm | Curve MAE = {m('s2r_curve_jmae_deg'):.3f} deg / {m('s2r_curve_ee_mm'):.2f} mm")
    print(f"  Gap Real vs Sim0ms    : ΔArm = {m('ppo_arm_mae_mean')-m('sim0_arm_mae'):+.3f} deg | ΔEE = {m('ppo_ee_mm_mean')-m('sim0_ee_mm'):+.2f} mm | Curve MAE = {m('s2r0_curve_jmae_deg'):.3f} deg / {m('s2r0_curve_ee_mm'):.2f} mm")
    print(f"  Hardware Health (PPO) : S1..S5 Valid = {m('ppo_valid_arm5_pct'):.2f}% (S1 = {m('ppo_valid_s1_pct'):.2f}%) | loop_dt P99 = {m('ppo_dt_p99_ms'):.3f} ms")

    # Category breakdown
    cats = sorted(set(r["category"] for r in rows))
    print("\n=== Category Breakdown ===")
    for c in cats:
        cr = [r for r in rows if r["category"] == c]
        print(
            f"  {c:24s} (n={len(cr):2d}) | "
            f"Sim0={np.mean([x['sim0_arm_mae'] for x in cr]):.2f}°/{np.mean([x['sim0_ee_mm'] for x in cr]):.1f}mm | "
            f"RealPPO={np.mean([x['ppo_arm_mae_mean'] for x in cr]):.2f}°/{np.mean([x['ppo_ee_mm_mean'] for x in cr]):.1f}mm | "
            f"Sim50={np.mean([x['sim_arm_mae'] for x in cr]):.2f}°/{np.mean([x['sim_ee_mm'] for x in cr]):.1f}mm | "
            f"Gap50={np.mean([x['gap_arm_mae_deg'] for x in cr]):+.2f}°/{np.mean([x['gap_ee_mm'] for x in cr]):+.1f}mm"
        )

    # ---------------- Plotting Style ----------------
    plt.rcParams.update({
        "figure.facecolor": "#0e1116",
        "axes.facecolor": "#161b22",
        "axes.edgecolor": "#30363d",
        "axes.labelcolor": "#e6edf3",
        "text.color": "#e6edf3",
        "xtick.color": "#8b949e",
        "ytick.color": "#8b949e",
        "grid.color": "#262c36",
        "grid.linestyle": "--",
        "grid.alpha": 0.7,
        "font.size": 10,
    })

    # ================ CHART 1: 23-Trajectory Detailed Bar Chart (Sim 0ms vs Real PPO vs Sim 50ms) ================
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(20, 14.5), dpi=140, sharex=True)
    xs = np.arange(len(rows))
    w = 0.27
    labels = [
        f"v{r['val_idx']:02d}\n{r['category'].replace('root_coupled_', 'rc_').replace('multi_full_', 'mf_').replace('multi_pick_place_like', 'pick_place')}"
        for r in rows
    ]

    # Panel 1: 5-DOF Arm MAE (deg)
    sim0_arm = [r["sim0_arm_mae"] for r in rows]
    ppo_arm = [r["ppo_arm_mae_mean"] for r in rows]
    ppo_arm_sd = [r["ppo_arm_mae_std"] for r in rows]
    sim50_arm = [r["sim_arm_mae"] for r in rows]

    ax1.bar(xs - w, sim0_arm, width=w, color="#f0883e", alpha=0.9, label=f"Sim PPO 0ms (avg={np.mean(sim0_arm):.2f}°)")
    ax1.bar(xs, ppo_arm, width=w, yerr=ppo_arm_sd, capsize=2, color="#58a6ff", alpha=0.95, label=f"Real PPO 3x avg (avg={np.mean(ppo_arm):.2f}°)")
    ax1.bar(xs + w, sim50_arm, width=w, color="#bc8cff", alpha=0.9, label=f"Sim PPO 50ms (avg={np.mean(sim50_arm):.2f}°)")
    for i in range(len(rows)):
        ax1.text(xs[i] - w, sim0_arm[i] + 0.02, f"{sim0_arm[i]:.2f}", ha="center", va="bottom", fontsize=6.5, color="#ffa657")
        ax1.text(xs[i], ppo_arm[i] + ppo_arm_sd[i] + 0.02, f"{ppo_arm[i]:.2f}", ha="center", va="bottom", fontsize=6.5, color="#79c0ff")
        ax1.text(xs[i] + w, sim50_arm[i] + 0.02, f"{sim50_arm[i]:.2f}", ha="center", va="bottom", fontsize=6.5, color="#d2a8ff")
    ax1.set_ylim(0, max(sim0_arm + ppo_arm + sim50_arm) * 1.18)
    ax1.set_ylabel("5-DOF Arm MAE (deg)")
    ax1.set_title("DOFBOT 23-Trajectory Validation: Sim PPO (0 ms Delay) vs Real PPO (3x Repeat Avg) vs Sim PPO (50 ms Matched Delay)", fontsize=13, fontweight="bold")
    ax1.grid(True, axis="y")
    ax1.legend(loc="upper left", facecolor="#0e1116")

    # Panel 2: EE 3D Error (mm)
    sim0_ee = [r["sim0_ee_mm"] for r in rows]
    ppo_ee = [r["ppo_ee_mm_mean"] for r in rows]
    ppo_ee_sd = [r["ppo_ee_mm_std"] for r in rows]
    sim50_ee = [r["sim_ee_mm"] for r in rows]

    ax2.bar(xs - w, sim0_ee, width=w, color="#f0883e", alpha=0.9, label=f"Sim PPO 0ms (avg={np.mean(sim0_ee):.1f} mm)")
    ax2.bar(xs, ppo_ee, width=w, yerr=ppo_ee_sd, capsize=2, color="#58a6ff", alpha=0.95, label=f"Real PPO 3x avg (avg={np.mean(ppo_ee):.1f} mm)")
    ax2.bar(xs + w, sim50_ee, width=w, color="#bc8cff", alpha=0.9, label=f"Sim PPO 50ms (avg={np.mean(sim50_ee):.1f} mm)")
    for i in range(len(rows)):
        ax2.text(xs[i] - w, sim0_ee[i] + 0.18, f"{sim0_ee[i]:.1f}", ha="center", va="bottom", fontsize=6.5, color="#ffa657")
        ax2.text(xs[i], ppo_ee[i] + ppo_ee_sd[i] + 0.18, f"{ppo_ee[i]:.1f}", ha="center", va="bottom", fontsize=6.5, color="#79c0ff")
        ax2.text(xs[i] + w, sim50_ee[i] + 0.18, f"{sim50_ee[i]:.1f}", ha="center", va="bottom", fontsize=6.5, color="#d2a8ff")
    ax2.set_ylim(0, max(sim0_ee + ppo_ee + sim50_ee) * 1.18)
    ax2.set_ylabel("EE 3D Error (mm)")
    ax2.set_title("End-Effector 3D Position Tracking Error (mm) Across All 23 Trajectories", fontsize=11, fontweight="bold")
    ax2.grid(True, axis="y")
    ax2.legend(loc="upper left", facecolor="#0e1116")

    # Panel 3: Sim-to-Real Difference (Real PPO vs Sim 50ms) + Direct Curve Distance vs Sim 0ms & Sim 50ms
    gap_ee = [r["gap_ee_mm"] for r in rows]
    curve_ee_50 = [r["s2r_curve_ee_mm"] for r in rows]
    curve_ee_0 = [r["s2r0_curve_ee_mm"] for r in rows]
    gap_colors = ["#3fb950" if g <= 0 else "#ff7b72" for g in gap_ee]

    ax3.bar(xs - w, gap_ee, width=w, color=gap_colors, alpha=0.9,
            label=f"Signed EE Gap (Real PPO - Sim 50ms, avg={np.mean(gap_ee):+.2f} mm; Green=Real better)")
    ax3.bar(xs, curve_ee_50, width=w, color="#d29922", alpha=0.9,
            label=f"Direct 3D Curve Dist ||ee_real - ee_sim50|| (avg={np.mean(curve_ee_50):.2f} mm)")
    ax3.bar(xs + w, curve_ee_0, width=w, color="#f0883e", alpha=0.75,
            label=f"Direct 3D Curve Dist ||ee_real - ee_sim0|| (avg={np.mean(curve_ee_0):.2f} mm)")
    ax3.axhline(0.0, color="#8b949e", lw=1.0)
    for i in range(len(rows)):
        y_pos = gap_ee[i] + (0.20 if gap_ee[i] >= 0 else -0.25)
        ax3.text(xs[i] - w, y_pos, f"{gap_ee[i]:+.1f}", ha="center", va="bottom" if gap_ee[i] >= 0 else "top", fontsize=6.5, color="#e6edf3")
        ax3.text(xs[i], curve_ee_50[i] + 0.18, f"{curve_ee_50[i]:.1f}", ha="center", va="bottom", fontsize=6.5, color="#f6d57f")
        ax3.text(xs[i] + w, curve_ee_0[i] + 0.18, f"{curve_ee_0[i]:.1f}", ha="center", va="bottom", fontsize=6.5, color="#ffa657")
    ax3.set_ylim(min(gap_ee) - 1.2, max(curve_ee_0 + curve_ee_50) * 1.25)
    ax3.set_ylabel("Sim-to-Real Gap (mm)")
    ax3.set_title("Sim-to-Real Difference: Real PPO vs 50 ms Sim (Matched) vs 0 ms Sim", fontsize=11, fontweight="bold")
    ax3.set_xticks(xs)
    ax3.set_xticklabels(labels, rotation=32, ha="right", fontsize=8.5)
    ax3.grid(True, axis="y")
    ax3.legend(loc="upper left", facecolor="#0e1116")

    out_bars = batch_dir / "val23_sim50_vs_real_bars.png"
    fig.tight_layout()
    fig.savefig(out_bars, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)

    # ================ CHART 2: Detailed Error & Sim-to-Real Gap Distribution Histograms ================
    sim0_j_all = np.concatenate(all_sim0_jerr)
    ppo_j_all = np.concatenate(all_ppo_jerr)
    sim50_j_all = np.concatenate(all_sim50_jerr)
    sim0_e_all = np.concatenate(all_sim0_ee)
    ppo_e_all = np.concatenate(all_ppo_ee)
    sim50_e_all = np.concatenate(all_sim50_ee)
    s2r_dq_all = np.concatenate(all_s2r_signed_q)
    s2r_ee_all = np.concatenate(all_s2r_ee_dist)
    s2r0_ee_all = np.concatenate(all_s2r0_ee_dist)

    fig2, axes = plt.subplots(2, 2, figsize=(16, 10.5), dpi=140)
    (h1, h2), (h3, h4) = axes

    # H1: Joint MAE distribution histogram (all 6877 timesteps)
    bins_j = np.linspace(0, max(2.2, float(np.percentile(sim0_j_all, 99.5))), 55)
    h1.hist(sim0_j_all, bins=bins_j, density=True, alpha=0.45, color="#f0883e", label=f"Sim PPO 0ms (mean={sim0_j_all.mean():.2f}°, P95={np.percentile(sim0_j_all,95):.2f}°)")
    h1.hist(ppo_j_all, bins=bins_j, density=True, alpha=0.68, color="#58a6ff", label=f"Real PPO (mean={ppo_j_all.mean():.2f}°, P95={np.percentile(ppo_j_all,95):.2f}°)")
    h1.hist(sim50_j_all, bins=bins_j, density=True, histtype="step", lw=2.2, color="#bc8cff", label=f"Sim PPO 50ms (mean={sim50_j_all.mean():.2f}°, P95={np.percentile(sim50_j_all,95):.2f}°)")
    h1.axvline(sim0_j_all.mean(), color="#f0883e", ls="-.", lw=1.3)
    h1.axvline(ppo_j_all.mean(), color="#58a6ff", ls="--", lw=1.4)
    h1.axvline(sim50_j_all.mean(), color="#bc8cff", ls=":", lw=1.6)
    h1.set_xlabel("Step 5-DOF Arm Joint Error (deg)")
    h1.set_ylabel("Density")
    h1.set_title(f"Arm Joint Error Histogram (N={len(ppo_j_all)} frames across 23 trajectories)", fontweight="bold")
    h1.grid(True)
    h1.legend(facecolor="#0e1116", fontsize=8.5)

    # H2: EE 3D error distribution histogram
    bins_e = np.linspace(0, max(22.0, float(np.percentile(sim0_e_all, 99.5))), 55)
    h2.hist(sim0_e_all, bins=bins_e, density=True, alpha=0.45, color="#f0883e", label=f"Sim PPO 0ms (mean={sim0_e_all.mean():.1f}mm, P95={np.percentile(sim0_e_all,95):.1f}mm)")
    h2.hist(ppo_e_all, bins=bins_e, density=True, alpha=0.68, color="#58a6ff", label=f"Real PPO (mean={ppo_e_all.mean():.1f}mm, P95={np.percentile(ppo_e_all,95):.1f}mm)")
    h2.hist(sim50_e_all, bins=bins_e, density=True, histtype="step", lw=2.2, color="#bc8cff", label=f"Sim PPO 50ms (mean={sim50_e_all.mean():.1f}mm, P95={np.percentile(sim50_e_all,95):.1f}mm)")
    h2.axvline(sim0_e_all.mean(), color="#f0883e", ls="-.", lw=1.3)
    h2.axvline(ppo_e_all.mean(), color="#58a6ff", ls="--", lw=1.4)
    h2.axvline(sim50_e_all.mean(), color="#bc8cff", ls=":", lw=1.6)
    h2.set_xlabel("End-Effector 3D Tracking Error (mm)")
    h2.set_ylabel("Density")
    h2.set_title(f"EE 3D Error Histogram (N={len(ppo_e_all)} frames across 23 trajectories)", fontweight="bold")
    h2.grid(True)
    h2.legend(facecolor="#0e1116", fontsize=8.5)

    # H3: Signed Sim-to-Real Joint Difference (q_real_ppo - q_sim50)
    lim_dq = max(3.0, float(np.percentile(np.abs(s2r_dq_all), 99.5)))
    bins_dq = np.linspace(-lim_dq, lim_dq, 70)
    h3.hist(s2r_dq_all, bins=bins_dq, density=True, alpha=0.78, color="#3fb950", edgecolor="#161b22", lw=0.4,
            label=f"q_real_ppo - q_sim50\nmean={s2r_dq_all.mean():+.3f}°, std={s2r_dq_all.std():.3f}°\nMAE={np.abs(s2r_dq_all).mean():.3f}°, P95(|Δ|)={np.percentile(np.abs(s2r_dq_all),95):.2f}°")
    h3.axvline(0.0, color="#f85149", ls="--", lw=1.3, label="Zero Gap (0°)")
    h3.axvline(s2r_dq_all.mean(), color="#f6d57f", ls=":", lw=1.5)
    h3.set_xlabel("Signed Joint Difference: Real PPO - Sim 50ms (deg)")
    h3.set_ylabel("Density")
    h3.set_title(f"Sim-to-Real Joint Gap Histogram (N={len(s2r_dq_all)} joint-frames)", fontweight="bold")
    h3.grid(True)
    h3.legend(facecolor="#0e1116", fontsize=8.5)

    # H4: Direct Curve-to-Curve EE 3D Distance (Real vs Sim 50ms vs Real vs Sim 0ms)
    bins_s2r_ee = np.linspace(0, max(20.0, float(np.percentile(s2r0_ee_all, 99))), 55)
    h4.hist(s2r0_ee_all, bins=bins_s2r_ee, density=True, alpha=0.40, color="#f0883e",
            label=f"||ee_real - ee_sim0|| (mean={s2r0_ee_all.mean():.2f}mm, med={np.median(s2r0_ee_all):.2f}mm, P95={np.percentile(s2r0_ee_all,95):.1f}mm)")
    h4.hist(s2r_ee_all, bins=bins_s2r_ee, density=True, alpha=0.78, color="#d29922", edgecolor="#161b22", lw=0.4,
            label=f"||ee_real - ee_sim50|| (mean={s2r_ee_all.mean():.2f}mm, med={np.median(s2r_ee_all):.2f}mm, P95={np.percentile(s2r_ee_all,95):.1f}mm)")
    h4.axvline(s2r_ee_all.mean(), color="#f6d57f", ls="--", lw=1.4)
    h4.axvline(s2r0_ee_all.mean(), color="#ffa657", ls="-.", lw=1.3)
    h4.set_xlabel("Direct 3D EE Trajectory Distance (mm)")
    h4.set_ylabel("Density")
    h4.set_title(f"Direct 3D EE Curve Gap: Real PPO vs Sim 50ms vs Sim 0ms (N={len(s2r_ee_all)} frames)", fontweight="bold")
    h4.grid(True)
    h4.legend(facecolor="#0e1116", fontsize=8.0)

    fig2.suptitle(
        f"DOFBOT 23-Trajectory Error & Sim-to-Real Gap Histograms (Sim 0ms vs Real PPO vs Sim 50ms)",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    out_hist = batch_dir / "val23_error_histograms.png"
    fig2.tight_layout(rect=[0, 0, 1, 0.96])
    fig2.savefig(out_hist, bbox_inches="tight", facecolor=fig2.get_facecolor())
    plt.close(fig2)

    print(f"\nSaved files:")
    print(f"  CSV        : {summary_csv}")
    print(f"  Bar Chart  : {out_bars}")
    print(f"  Histograms : {out_hist}")


if __name__ == "__main__":
    main()

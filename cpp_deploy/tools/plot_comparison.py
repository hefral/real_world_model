#!/usr/bin/env python3
"""
Generate comprehensive tracking error & hardware diagnostic comparison plots
for Real Open-Loop vs Real PPO vs Simulation PPO on DOFBOT.
"""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec


def main():
    parser = argparse.ArgumentParser(description="Plot Real Open-Loop vs Real PPO vs Sim PPO")
    parser.add_argument(
        "--open-loop",
        default="runtime_data/real_logs/run_01_open_loop/val_00_id011_single_sine.npz",
    )
    parser.add_argument(
        "--ppo",
        default="runtime_data/real_logs/run_01_ppo/val_00_id011_single_sine.npz",
    )
    parser.add_argument(
        "--sim",
        default="rl/logs/rsl_rl/dofbot_track/2026-12-16_21-58-37_ppo_sim2real_v2/eval/model_1999_val_delay50ms/trajectories/val_00_id011_single_sine.npz",
    )
    parser.add_argument(
        "--out",
        default="runtime_data/real_logs/run_02_vs_sim50ms_report.png",
    )
    parser.add_argument(
        "--title",
        default="DOFBOT Run #02 vs Matched-Delay Simulation (50 ms): Real Open-Loop vs Real PPO vs Sim PPO",
    )
    args = parser.parse_args()

    ol = np.load(args.open_loop)
    ppo = np.load(args.ppo)
    sim = np.load(args.sim)

    t = ol["t"]
    q_des = ol["q_des_deg"]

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

    fig = plt.figure(figsize=(18, 13.5), dpi=140)
    gs = GridSpec(4, 3, figure=fig, hspace=0.38, wspace=0.25)

    c_ref = "#3fb950"
    c_ol = "#f0883e"
    c_ppo = "#58a6ff"
    c_sim = "#bc8cff"
    c_err = "#f85149"

    joint_names = [
        "S1 Base Yaw",
        "S2 Shoulder Pitch",
        "S3 Elbow Pitch",
        "S4 Wrist Pitch",
        "S5 Wrist Roll",
        "S6 Gripper",
    ]

    sim_delay = int(round(float(sim["delay_ms"]))) if "delay_ms" in sim.files else 50
    sim_tag = f"Sim PPO ({sim_delay}ms)"

    # Row 0 & Row 1: All 6 joints tracking curves
    for j in range(6):
        ax = fig.add_subplot(gs[j // 3, j % 3])
        ax.plot(t, q_des[:, j], color=c_ref, lw=2.0, label="Ref (q_des)")
        ax.plot(t, ol["q_actual_deg"][:, j], color=c_ol, lw=1.6, ls="--", label="Real Open-Loop (actual)")
        ax.plot(t, ppo["q_actual_deg"][:, j], color=c_ppo, lw=1.6, label="Real PPO (actual)")
        ax.plot(t, ppo["q_cmd_deg"][:, j], color=c_ppo, lw=1.0, alpha=0.45, ls=":", label="Real PPO (cmd)")
        ax.plot(t, sim["q_actual_deg"][:, j], color=c_sim, lw=1.4, alpha=0.9, ls="-.", label=sim_tag)

        rv_ol = ol["read_valid"][:, j].mean() * 100.0
        rv_ppo = ppo["read_valid"][:, j].mean() * 100.0
        mae_ol = ol["joint_err_deg"][:, j].mean()
        mae_ppo = ppo["joint_err_deg"][:, j].mean()

        title_suffix = f" | OL:{mae_ol:.2f}° PPO:{mae_ppo:.2f}°"
        if j < 5 and (rv_ol < 90.0 or rv_ppo < 90.0):
            title_suffix += f"  [I2C DROP valid={rv_ppo:.1f}%]"
            ax.set_title(joint_names[j] + title_suffix, fontsize=10, color="#ff7b72", fontweight="bold")
        elif j == 5 and rv_ppo < 1.0:
            title_suffix += " (modeled)"
            ax.set_title(joint_names[j] + title_suffix, fontsize=10, fontweight="bold")
        else:
            ax.set_title(joint_names[j] + title_suffix, fontsize=10, fontweight="bold")

        ax.set_ylabel("Angle (deg)")
        ax.grid(True)
        if j == 0:
            ax.legend(loc="upper right", fontsize=8, framealpha=0.85, facecolor="#0e1116")

    # Row 2 Col 0: S1..S5 Joint Error comparison (bar chart MAE)
    ax_bar = fig.add_subplot(gs[2, 0])
    x = np.arange(6)
    w = 0.26
    ax_bar.bar(x - w, ol["joint_err_deg"].mean(axis=0), width=w, color=c_ol, label="Real Open-Loop MAE")
    ax_bar.bar(x, ppo["joint_err_deg"].mean(axis=0), width=w, color=c_ppo, label="Real PPO MAE")
    ax_bar.bar(x + w, sim["joint_err_deg"].mean(axis=0), width=w, color=c_sim, label=f"{sim_tag} MAE")
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(["S1", "S2", "S3", "S4", "S5", "S6"])
    ax_bar.set_ylabel("MAE (deg)")
    ax_bar.set_title("Per-Joint MAE: Real Open-Loop vs Real PPO vs Sim PPO", fontweight="bold")
    ax_bar.grid(True, axis="y")
    ax_bar.legend(fontsize=8, facecolor="#0e1116")

    # Row 2 Col 1: EE 3D Position Error (mm) over time
    ax_ee = fig.add_subplot(gs[2, 1])
    ax_ee.plot(t, ol["ee_err_mm"], color=c_ol, lw=1.6, ls="--",
               label=f"Real OL (mean={ol['ee_err_mm'].mean():.1f} mm)")
    ax_ee.plot(t, ppo["ee_err_mm"], color=c_ppo, lw=1.6,
               label=f"Real PPO (mean={ppo['ee_err_mm'].mean():.1f} mm)")
    ax_ee.plot(t, sim["ee_err_mm"], color=c_sim, lw=1.4, ls="-.",
               label=f"{sim_tag} (mean={sim['ee_err_mm'].mean():.1f} mm)")
    ax_ee.set_xlabel("Time (s)")
    ax_ee.set_ylabel("EE 3D Error (mm)")
    ax_ee.set_title("End-Effector 3D Position Error (FK)", fontweight="bold")
    ax_ee.grid(True)
    ax_ee.legend(fontsize=8, facecolor="#0e1116")

    # Row 2 Col 2: S2..S6 Joint Errors (zoomed without S1)
    ax_sub = fig.add_subplot(gs[2, 2])
    s26_ol = ol["joint_err_deg"][:, 1:].mean(axis=1)
    s26_ppo = ppo["joint_err_deg"][:, 1:].mean(axis=1)
    s26_sim = sim["joint_err_deg"][:, 1:].mean(axis=1)
    ax_sub.plot(t, s26_ol, color=c_ol, lw=1.6, ls="--", label=f"Real OL S2..S6 (mean={s26_ol.mean():.2f}°)")
    ax_sub.plot(t, s26_ppo, color=c_ppo, lw=1.6, label=f"Real PPO S2..S6 (mean={s26_ppo.mean():.2f}°)")
    ax_sub.plot(t, s26_sim, color=c_sim, lw=1.4, ls="-.", label=f"{sim_tag} S2..S6 (mean={s26_sim.mean():.2f}°)")
    ax_sub.set_xlabel("Time (s)")
    ax_sub.set_ylabel("Mean Error S2..S6 (deg)")
    ax_sub.set_title("Stationary Axes (S2..S6) Error Zoom", fontweight="bold")
    ax_sub.grid(True)
    ax_sub.legend(fontsize=8, facecolor="#0e1116")

    # Row 3 Col 0: Loop timing (loop_dt_ms, t_read_ms, t_write_ms)
    ax_dt = fig.add_subplot(gs[3, 0])
    ax_dt.plot(t[1:], ppo["loop_dt_ms"][1:], color=c_ppo, lw=1.3, label=f"PPO loop_dt (mean={ppo['loop_dt_ms'][1:].mean():.2f} ms)")
    ax_dt.plot(t, ppo["t_read_ms"], color=c_ol, lw=1.2, label=f"PPO t_read (mean={ppo['t_read_ms'].mean():.2f} ms)")
    ax_dt.plot(t, ppo["t_write_ms"], color=c_ref, lw=1.2, label=f"PPO t_write (mean={ppo['t_write_ms'].mean():.2f} ms)")
    ax_dt.axhline(20.0, color=c_err, ls=":", lw=1.4, label="50 Hz Target (20.0 ms)")
    ax_dt.set_xlabel("Time (s)")
    ax_dt.set_ylabel("Duration (ms)")
    ax_dt.set_title("Real-Time Loop Timing Breakdown (PPO)", fontweight="bold")
    ax_dt.grid(True)
    ax_dt.legend(fontsize=8, facecolor="#0e1116")

    # Row 3 Col 1: I2C read_valid heatmap per joint
    ax_hm = fig.add_subplot(gs[3, 1])
    rv_img = ppo["read_valid"].astype(np.float32).T  # (6, T)
    ax_hm.imshow(rv_img, aspect="auto", cmap="RdYlGn", vmin=0.0, vmax=1.0,
                 extent=[t[0], t[-1], 5.5, -0.5])
    rv_pcts = ppo["read_valid"].mean(axis=0) * 100.0
    ylabels = [
        f"S{j+1} ({rv_pcts[j]:.1f}%)" if not (j == 5 and rv_pcts[j] < 1.0) else "S6 (model)"
        for j in range(6)
    ]
    ax_hm.set_yticks(range(6))
    ax_hm.set_yticklabels(ylabels)
    ax_hm.set_xlabel("Time (s)")
    ax_hm.set_title("I2C read_valid Heatmap (PPO Run)", fontweight="bold")

    # Row 3 Col 2: PPO residual actions raw_action
    ax_act = fig.add_subplot(gs[3, 2])
    colors6 = ["#58a6ff", "#f0883e", "#3fb950", "#bc8cff", "#f778ba", "#d29922"]
    for j in range(6):
        ax_act.plot(t, ppo["raw_action"][:, j], color=colors6[j], lw=1.2, label=f"a_S{j+1}")
    ax_act.axhline(1.0, color=c_err, ls=":", lw=0.9)
    ax_act.axhline(-1.0, color=c_err, ls=":", lw=0.9)
    ax_act.set_xlabel("Time (s)")
    ax_act.set_ylabel("Clipped Residual Action [-1, 1]")
    ax_act.set_title("PPO Residual Lead-Compensation Actions [-1, 1]", fontweight="bold")
    ax_act.grid(True)
    ax_act.legend(ncol=3, fontsize=8, facecolor="#0e1116")

    fig.suptitle(
        args.title,
        fontsize=14,
        fontweight="bold",
        y=0.985,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"[plot] Saved report to {out_path}")


if __name__ == "__main__":
    main()

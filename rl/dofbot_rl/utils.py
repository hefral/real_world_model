"""Utility helpers for path resolution, YAML configs, and multi-joint/EE plotting."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import yaml

RL_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = RL_ROOT.parent
DEFAULT_SCENE_XML = PROJECT_ROOT / "mujoco_sim" / "scene.xml"
DEFAULT_CONFIG_PATH = RL_ROOT / "configs" / "world_model_track.yaml"


def deep_update(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge two dictionaries without mutating the input."""
    merged = copy.deepcopy(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_update(merged[key], val)
        else:
            merged[key] = copy.deepcopy(val)
    return merged


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load a YAML configuration file."""
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with cfg_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data


def save_config(cfg: dict[str, Any], path: str | Path) -> None:
    """Save a configuration dictionary as YAML."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)


def resolve_xml_path(xml_path: str | Path | None) -> Path:
    """Resolve MJCF XML path relative to rl/ or project root."""
    if xml_path is None:
        return DEFAULT_SCENE_XML
    p = Path(xml_path)
    if p.is_absolute():
        return p
    if (RL_ROOT / p).exists():
        return (RL_ROOT / p).resolve()
    if (PROJECT_ROOT / p).exists():
        return (PROJECT_ROOT / p).resolve()
    return p.resolve()


def plot_tracking_results(
    times: np.ndarray,
    ref_pos: np.ndarray,
    ee_pos: np.ndarray,
    save_path: str | Path,
    title: str = "DOFBOT Trajectory Tracking",
) -> Path:
    """Save a multi-panel figure comparing target vs. actual EE trajectory."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    err_mm = np.linalg.norm(ref_pos - ee_pos, axis=1) * 1000.0

    fig = plt.figure(figsize=(13, 8))
    fig.suptitle(
        f"{title} | Mean Err: {err_mm.mean():.1f} mm | RMS: {np.sqrt(np.mean(err_mm**2)):.1f} mm | Max: {err_mm.max():.1f} mm",
        fontsize=12,
        fontweight="bold",
    )

    axes_labels = ["X (m)", "Y (m)", "Z (m)"]
    for i, label in enumerate(axes_labels):
        ax = fig.add_subplot(2, 2, i + 1)
        ax.plot(times, ref_pos[:, i], "--", label="Target", linewidth=1.8, color="#2ca02c")
        ax.plot(times, ee_pos[:, i], "-", label="Actual EE", linewidth=1.6, color="#1f77b4")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.3)
        if i == 0:
            ax.legend(loc="best")

    ax_err = fig.add_subplot(2, 2, 4)
    ax_err.plot(times, err_mm, color="#d62728", linewidth=1.6, label="3D Error (mm)")
    ax_err.axhline(10.0, color="#2ca02c", linestyle=":", linewidth=1.2, label="10 mm threshold")
    ax_err.axhline(20.0, color="#ff7f0e", linestyle=":", linewidth=1.2, label="20 mm threshold")
    ax_err.set_xlabel("Time (s)")
    ax_err.set_ylabel("Euclidean Error (mm)")
    ax_err.set_ylim(bottom=0.0)
    ax_err.grid(True, alpha=0.3)
    ax_err.legend(loc="best")

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_joint_and_ee_tracking(
    times: np.ndarray,
    q_des_deg: np.ndarray,
    q_actual_deg: np.ndarray,
    q_cmd_deg: np.ndarray,
    ref_ee_pos: np.ndarray,
    actual_ee_pos: np.ndarray,
    save_path: str | Path,
    title: str = "DOFBOT 6-DOF Joint & EE Tracking",
) -> Path:
    """Save an 8-panel figure showing all 6 joints (Target/Actual/Command) + EE error."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    j_err_deg = np.abs(q_des_deg - q_actual_deg)
    arm_mae = float(j_err_deg[:, :5].mean())
    ee_err_mm = np.linalg.norm(ref_ee_pos - actual_ee_pos, axis=1) * 1000.0

    fig, axes = plt.subplots(4, 2, figsize=(14, 12), sharex=True)
    fig.suptitle(
        f"{title} | Arm Joint MAE: {arm_mae:.2f} deg | S6 MAE: {j_err_deg[:, 5].mean():.2f} deg | "
        f"EE MAE: {ee_err_mm.mean():.1f} mm",
        fontsize=12,
        fontweight="bold",
    )

    joint_names = [
        "Joint 1 (Base Yaw)",
        "Joint 2 (Shoulder)",
        "Joint 3 (Elbow)",
        "Joint 4 (Wrist Pitch)",
        "Joint 5 (Wrist Roll)",
        "Servo 6 (Gripper 20-160 deg)",
    ]
    for idx in range(6):
        ax = axes[idx // 2, idx % 2]
        ax.plot(times, q_des_deg[:, idx], "--", color="#2ca02c", linewidth=1.8, label="Target q_des")
        ax.plot(times, q_actual_deg[:, idx], "-", color="#1f77b4", linewidth=1.6, label="Actual q")
        ax.plot(times, q_cmd_deg[:, idx], ":", color="#ff7f0e", linewidth=1.2, alpha=0.85, label="Cmd q_cmd")
        ax.set_title(f"{joint_names[idx]}  (MAE={j_err_deg[:, idx].mean():.2f} deg)", fontsize=10)
        ax.set_ylabel("Angle (deg)")
        ax.grid(True, alpha=0.3)
        if idx == 0:
            ax.legend(loc="best", fontsize=8)

    ax_ee = axes[3, 0]
    ax_ee.plot(times, ee_err_mm, color="#d62728", linewidth=1.6, label="EE 3D Error (mm)")
    ax_ee.axhline(10.0, color="#2ca02c", linestyle=":", linewidth=1.2, label="10 mm")
    ax_ee.set_title(f"End-Effector 3D Error (Mean={ee_err_mm.mean():.1f} mm)", fontsize=10)
    ax_ee.set_xlabel("Time (s)")
    ax_ee.set_ylabel("Error (mm)")
    ax_ee.set_ylim(bottom=0.0)
    ax_ee.grid(True, alpha=0.3)
    ax_ee.legend(loc="best", fontsize=8)

    ax_jerr = axes[3, 1]
    for j in range(5):
        ax_jerr.plot(times, j_err_deg[:, j], linewidth=1.2, label=f"J{j+1}")
    ax_jerr.axhline(2.0, color="#2ca02c", linestyle=":", linewidth=1.2, label="2 deg")
    ax_jerr.set_title("Per-Joint Abs Tracking Error (deg)", fontsize=10)
    ax_jerr.set_xlabel("Time (s)")
    ax_jerr.set_ylabel("|q_des - q| (deg)")
    ax_jerr.set_ylim(bottom=0.0)
    ax_jerr.grid(True, alpha=0.3)
    ax_jerr.legend(loc="best", ncol=3, fontsize=8)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out

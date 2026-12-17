#!/usr/bin/env python3
"""Export a stratified real-robot training + SysID trajectory set for World Model fine-tuning.

Guarantees:
  1. Strictly disjoint from the 23 validation trajectories (uses identical stratified_split_indices).
  2. Stratified across all 9 dataset categories, all 5 arm joints, and slow/medium/fast speed tiers.
  3. Appends 8 dedicated SysID excitation trajectories (multi-amplitude steps + chirp sweeps +
     gravity-coupled multisine), each verified collision-free via MuJoCo MjModel and within
     runtime_data/calibration.json soft limits.
  4. Outputs C++ rl_runner-compatible CSVs + manifest.json under cpp_deploy/data/real_train_88/.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import mujoco
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "rl"))

from dofbot_rl.dataset_loader import (  # noqa: E402
    DEFAULT_DATASET_NPZ,
    GRIPPER_DEG_CLOSED,
    GRIPPER_DEG_SPAN,
    GRIPPER_HALF_GAP_MAX,
    stratified_split_indices,
)

# Soft limits matching runtime_data/calibration.json (with small safety buffer for SysID)
SOFT_MIN_DEG = np.array([10.0, 22.0, 18.0, 18.0, 15.0, 25.0], dtype=np.float64)
SOFT_MAX_DEG = np.array([170.0, 158.0, 162.0, 162.0, 255.0, 155.0], dtype=np.float64)


def _select_stratified_train_ids(
    manifest_trajs: list[dict],
    train_ids: np.ndarray,
    num_train: int,
    seed: int = 42,
) -> list[int]:
    """Select `num_train` trajectories from `train_ids` stratified by category, joint, and speed."""
    rng = np.random.default_rng(seed)
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for idx in train_ids:
        t = manifest_trajs[int(idx)]
        by_cat[str(t["category"])].append(t)

    total_avail = len(train_ids)
    num_train = min(num_train, total_avail)

    # Proportional quota per category (min 4 if available)
    cats = sorted(by_cat.keys())
    quotas: dict[str, int] = {}
    for c in cats:
        q = max(4, int(round(num_train * len(by_cat[c]) / total_avail)))
        quotas[c] = min(q, len(by_cat[c]))

    # Adjust rounding difference on largest categories
    diff = num_train - sum(quotas.values())
    order = sorted(cats, key=lambda c: len(by_cat[c]), reverse=True)
    i = 0
    while diff != 0:
        c = order[i % len(order)]
        if diff > 0 and quotas[c] < len(by_cat[c]):
            quotas[c] += 1
            diff -= 1
        elif diff < 0 and quotas[c] > 1:
            quotas[c] -= 1
            diff += 1
        i += 1

    selected: list[int] = []
    for c in cats:
        pool = list(by_cat[c])
        q = quotas[c]
        # Group by (active_joints_tuple, speed_tier) for maximum coverage
        buckets: dict[tuple, list[int]] = defaultdict(list)
        for t in pool:
            key = (tuple(t.get("active_joint_indices", [])), str(t.get("speed_tier", "")))
            buckets[key].append(int(t["id"]))
        for k in buckets:
            rng.shuffle(buckets[k])

        # Round-robin across buckets so every joint & speed tier is covered evenly
        bkeys = sorted(buckets.keys())
        rng.shuffle(bkeys)
        picked: list[int] = []
        while len(picked) < q:
            progressed = False
            for k in bkeys:
                if buckets[k] and len(picked) < q:
                    picked.append(buckets[k].pop())
                    progressed = True
            if not progressed:
                break
        selected.extend(picked)

    return sorted(selected)


def _servo_deg_to_mj_qpos(model: mujoco.MjModel, q_deg: np.ndarray) -> np.ndarray:
    """Convert 6-DOF servo deg [S1..S6] to MuJoCo full qpos."""
    qpos = np.zeros(model.nq, dtype=np.float64)
    for j in range(5):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"joint{j + 1}")
        qpos[model.jnt_qposadr[jid]] = np.radians(q_deg[j] - 90.0)
    frac = np.clip((GRIPPER_DEG_CLOSED - q_deg[5]) / GRIPPER_DEG_SPAN, 0.0, 1.0)
    half_gap = GRIPPER_HALF_GAP_MAX * frac
    for gname in ("gripper_left_joint", "gripper_right_joint"):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, gname)
        qpos[model.jnt_qposadr[jid]] = half_gap
    return qpos


def _verify_and_fk_sysid(
    model: mujoco.MjModel,
    q_deg_seq: np.ndarray,
    name: str,
    min_clearance_mm: float = 5.0,
) -> np.ndarray:
    """Verify zero collisions & soft limits on every frame, returning EE positions (T, 3)."""
    data = mujoco.MjData(model)
    ee_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
    q_clamped = np.clip(q_deg_seq, SOFT_MIN_DEG, SOFT_MAX_DEG)
    ee_pos = np.zeros((len(q_clamped), 3), dtype=np.float64)
    min_dist_m = 1.0

    for k in range(len(q_clamped)):
        data.qpos[:] = _servo_deg_to_mj_qpos(model, q_clamped[k])
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
        if data.ncon > 0:
            raise RuntimeError(f"SysID trajectory '{name}' has {data.ncon} contacts at step {k}!")
        for g1 in range(model.ngeom):
            if model.geom_contype[g1] == 0 and model.geom_conaffinity[g1] == 0:
                continue
            b1 = model.geom_bodyid[g1]
            for g2 in range(g1 + 1, model.ngeom):
                if model.geom_contype[g2] == 0 and model.geom_conaffinity[g2] == 0:
                    continue
                b2 = model.geom_bodyid[g2]
                if b1 == b2 or model.body_parentid[b1] == b2 or model.body_parentid[b2] == b1:
                    continue
                d = mujoco.mj_geomDistance(model, data, g1, g2, 0.05, None)
                if d < min_dist_m:
                    min_dist_m = d
        ee_pos[k] = data.site_xpos[ee_site_id].copy()

    if min_dist_m * 1000.0 < min_clearance_mm:
        raise RuntimeError(
            f"SysID trajectory '{name}' min clearance {min_dist_m * 1000.0:.2f} mm < {min_clearance_mm} mm!"
        )
    return ee_pos


def _smooth_step(t: np.ndarray, t0: float, rise_s: float) -> np.ndarray:
    """C1 raised-cosine step transition (0 -> 1 over rise_s seconds)."""
    u = np.clip((t - t0) / max(rise_s, 1e-4), 0.0, 1.0)
    return 0.5 * (1.0 - np.cos(np.pi * u))


def _build_multistep_profile(
    t: np.ndarray,
    base: float,
    jumps: list[tuple[float, float, float]],
) -> np.ndarray:
    """Build multi-amplitude step profile: list of (t_start, target_offset_deg, rise_s)."""
    y = np.full_like(t, base, dtype=np.float64)
    prev_off = 0.0
    for t0, off, rise_s in jumps:
        y = y + (off - prev_off) * _smooth_step(t, t0, rise_s)
        prev_off = off
    return y


def _generate_sysid_trajectories(
    model: mujoco.MjModel,
    dt: float = 0.02,
    num_steps: int = 300,
) -> list[dict]:
    """Generate 8 collision-verified SysID excitation trajectories (multi-step + chirp + coupled)."""
    t = np.arange(num_steps, dtype=np.float64) * dt
    # Safe high-clearance base pose (arm upright & slightly bent forward, well above ground)
    base_pose = np.array([90.0, 95.0, 75.0, 75.0, 90.0, 90.0], dtype=np.float64)

    # Window envelope that smoothly ramps in/out over 0.35s so start & end match base_pose cleanly
    env = _smooth_step(t, 0.20, 0.35) * (1.0 - _smooth_step(t, 5.45, 0.35))

    specs: list[tuple[str, str, np.ndarray]] = []

    # 1..5: Single-axis multi-amplitude steps (small deadband 3-4 deg, medium 12-18 deg, large slew 30-55 deg)
    step_configs = [
        ("sysid_00_j1_multistep", 0, [(0.4, 4.0, 0.04), (1.1, -4.0, 0.04), (1.8, 16.0, 0.08),
                                      (2.7, -20.0, 0.10), (3.7, 45.0, 0.14), (4.8, -35.0, 0.14), (5.5, 0.0, 0.25)]),
        ("sysid_01_j2_multistep", 1, [(0.4, 3.5, 0.04), (1.1, -3.5, 0.04), (1.8, 14.0, 0.08),
                                      (2.7, -14.0, 0.08), (3.6, 26.0, 0.14), (4.7, -22.0, 0.14), (5.5, 0.0, 0.25)]),
        ("sysid_02_j3_multistep", 2, [(0.4, 3.5, 0.04), (1.1, -3.5, 0.04), (1.8, 16.0, 0.08),
                                      (2.7, -16.0, 0.08), (3.6, 36.0, 0.14), (4.7, -30.0, 0.14), (5.5, 0.0, 0.25)]),
        ("sysid_03_j4_multistep", 3, [(0.4, 4.0, 0.04), (1.1, -4.0, 0.04), (1.8, 18.0, 0.08),
                                      (2.7, -18.0, 0.08), (3.6, 38.0, 0.14), (4.7, -35.0, 0.14), (5.5, 0.0, 0.25)]),
        ("sysid_04_j5_multistep", 4, [(0.4, 5.0, 0.04), (1.1, -5.0, 0.04), (1.8, 25.0, 0.08),
                                      (2.7, -25.0, 0.08), (3.6, 65.0, 0.16), (4.7, -55.0, 0.16), (5.5, 0.0, 0.25)]),
    ]
    for stem, j_idx, jumps in step_configs:
        q = np.tile(base_pose, (num_steps, 1))
        q[:, j_idx] = _build_multistep_profile(t, base_pose[j_idx], jumps)
        specs.append((stem, "sysid_multistep", q))

    # 6: Arm root chirp sweep (S1, S2, S3: 0.25 Hz -> 1.8 Hz)
    q_chirp_a = np.tile(base_pose, (num_steps, 1))
    f0, f1, T_span = 0.25, 1.80, 5.6
    phase_a = 2.0 * np.pi * (f0 * t + 0.5 * (f1 - f0) * (t**2) / T_span)
    q_chirp_a[:, 0] += 28.0 * env * np.sin(phase_a)
    q_chirp_a[:, 1] += 18.0 * env * np.sin(phase_a + 1.1)
    q_chirp_a[:, 2] += 22.0 * env * np.sin(phase_a + 2.3)
    specs.append(("sysid_05_root_chirp", "sysid_chirp", q_chirp_a))

    # 7: Upper-arm & wrist chirp sweep (S2, S4, S5: 0.25 Hz -> 2.0 Hz)
    q_chirp_b = np.tile(base_pose, (num_steps, 1))
    f0_b, f1_b = 0.25, 2.00
    phase_b = 2.0 * np.pi * (f0_b * t + 0.5 * (f1_b - f0_b) * (t**2) / T_span)
    q_chirp_b[:, 1] += 15.0 * env * np.sin(phase_b)
    q_chirp_b[:, 3] += 25.0 * env * np.sin(phase_b + 0.9)
    q_chirp_b[:, 4] += 42.0 * env * np.sin(phase_b + 2.0)
    specs.append(("sysid_06_wrist_chirp", "sysid_chirp", q_chirp_b))

    # 8: Full 5-DOF gravity-coupled rich multisine + gripper sweep
    q_multi = np.tile(base_pose, (num_steps, 1))
    q_multi[:, 0] += env * (22.0 * np.sin(2 * np.pi * 0.35 * t) + 12.0 * np.sin(2 * np.pi * 1.15 * t + 0.7))
    q_multi[:, 1] += env * (16.0 * np.sin(2 * np.pi * 0.45 * t + 0.4) + 8.0 * np.sin(2 * np.pi * 1.35 * t + 1.9))
    q_multi[:, 2] += env * (20.0 * np.sin(2 * np.pi * 0.55 * t + 1.2) + 10.0 * np.sin(2 * np.pi * 1.50 * t + 0.3))
    q_multi[:, 3] += env * (22.0 * np.sin(2 * np.pi * 0.65 * t + 2.1) + 11.0 * np.sin(2 * np.pi * 1.65 * t + 1.1))
    q_multi[:, 4] += env * (38.0 * np.sin(2 * np.pi * 0.50 * t + 0.8) + 18.0 * np.sin(2 * np.pi * 1.40 * t + 2.4))
    q_multi[:, 5] += env * (40.0 * np.sin(2 * np.pi * 0.40 * t))
    specs.append(("sysid_07_coupled_multisine", "sysid_coupled", q_multi))

    results: list[dict] = []
    for stem, cat, q_deg in specs:
        q_safe = np.clip(q_deg, SOFT_MIN_DEG, SOFT_MAX_DEG)
        ee_pos = _verify_and_fk_sysid(model, q_safe, stem)
        results.append({
            "stem": stem,
            "category": cat,
            "t": t,
            "q_des_deg": q_safe,
            "ee_pos_des": ee_pos,
        })
    return results


def _write_traj_csv(csv_path: Path, t: np.ndarray, q_des_deg: np.ndarray, ee_pos_des: np.ndarray) -> None:
    header = (
        ["step", "t"]
        + [f"q_des_deg_{i}" for i in range(6)]
        + ["ee_des_x", "ee_des_y", "ee_des_z"]
    )
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for k in range(len(t)):
            w.writerow(
                [k, f"{float(t[k]):.6f}"]
                + [f"{float(v):.6f}" for v in q_des_deg[k]]
                + [f"{float(v):.6f}" for v in ee_pos_des[k]]
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Export stratified real-robot training + SysID trajectories")
    parser.add_argument("--num-train", type=int, default=80, help="Number of trajectories to pick from 177 train split")
    parser.add_argument("--no-sysid", action="store_true", help="Disable appending the 8 SysID excitation trajectories")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "cpp_deploy" / "data" / "real_train_88",
    )
    args = parser.parse_args()

    manifest_path = PROJECT_ROOT / "mujoco_sim" / "dataset" / "manifest.json"
    scene_xml = PROJECT_ROOT / "mujoco_sim" / "scene.xml"

    with open(manifest_path, "r", encoding="utf-8") as f:
        ds_manifest = json.load(f)
    trajs_meta = ds_manifest["trajectories"]

    with np.load(DEFAULT_DATASET_NPZ, allow_pickle=True) as f:
        t_all = f["t"].astype(np.float64)
        servo_des_deg_all = f["servo_des_deg"].astype(np.float64)
        ee_pos_des_all = f["ee_pos_des"].astype(np.float64)
        categories_all = f["categories"]

    train_idx, val_idx = stratified_split_indices(categories_all, val_ratio=0.10, seed=42)
    val_set = set(int(x) for x in val_idx)

    picked_ids = _select_stratified_train_ids(trajs_meta, train_idx, num_train=args.num_train, seed=args.seed)
    assert len(set(picked_ids) & val_set) == 0, "LEAKAGE ERROR: validation trajectory picked into train export!"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    # Remove stale CSVs if regenerating
    for old_csv in args.out_dir.glob("*.csv"):
        old_csv.unlink()

    out_manifest: list[dict] = []
    # Match val_23 length (skip t=0 or keep 300 steps at 50 Hz; dataset has 301 steps [0..6.0s],
    # rl_runner pre-positions to row 0 and steps through all rows cleanly).
    # Using rows [1:] (299 steps? or [0:300] = 300 steps): keep [0:300] (6.00 s at 50 Hz).
    for local_idx, ds_id in enumerate(picked_ids):
        cat = str(categories_all[ds_id])
        stem = f"tr_{local_idx:02d}_id{ds_id:03d}_{cat}"
        csv_name = f"{stem}.csv"
        t_seq = t_all[:300]
        q_seq = servo_des_deg_all[ds_id, :300]
        ee_seq = ee_pos_des_all[ds_id, :300]
        _write_traj_csv(args.out_dir / csv_name, t_seq, q_seq, ee_seq)

        out_manifest.append({
            "train_idx": local_idx,
            "dataset_id": int(ds_id),
            "category": cat,
            "speed_tier": str(trajs_meta[ds_id].get("speed_tier", "")),
            "active_joints": list(trajs_meta[ds_id].get("active_joints", [])),
            "is_sysid": False,
            "stem": stem,
            "csv": csv_name,
            "steps": int(len(t_seq)),
            "start_q_des_deg": [round(float(x), 2) for x in q_seq[0]],
        })

    if not args.no_sysid:
        model = mujoco.MjModel.from_xml_path(str(scene_xml))
        sysid_list = _generate_sysid_trajectories(model, dt=0.02, num_steps=300)
        for s_item in sysid_list:
            local_idx = len(out_manifest)
            stem = s_item["stem"]
            csv_name = f"{stem}.csv"
            _write_traj_csv(args.out_dir / csv_name, s_item["t"], s_item["q_des_deg"], s_item["ee_pos_des"])
            out_manifest.append({
                "train_idx": local_idx,
                "dataset_id": -1,
                "category": s_item["category"],
                "speed_tier": "sysid",
                "active_joints": ["sysid"],
                "is_sysid": True,
                "stem": stem,
                "csv": csv_name,
                "steps": int(len(s_item["t"])),
                "start_q_des_deg": [round(float(x), 2) for x in s_item["q_des_deg"][0]],
            })

    with open(args.out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(out_manifest, f, ensure_ascii=False, indent=2)

    # Summary print
    cat_counts: dict[str, int] = defaultdict(int)
    for item in out_manifest:
        cat_counts[item["category"]] += 1
    print(f"[export_real_train_set] Exported {len(out_manifest)} trajectories -> {args.out_dir}")
    print(f"  Verified 0 overlap with 23 validation IDs ({sorted(val_set)[:5]}...)")
    for c in sorted(cat_counts):
        print(f"  - {c:26s}: {cat_counts[c]}")


if __name__ == "__main__":
    main()

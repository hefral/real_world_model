#!/usr/bin/env python3
"""
Convert a C++ recorded real-robot trajectory CSV (from TrajectoryLogger)
into the exact compressed .npz schema specified in rl/DEPLOY.md Section 7.3
for 1:1 Sim-to-Real comparison.
"""
import argparse
import csv
from pathlib import Path
import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Convert C++ logger CSV to DEPLOY.md .npz")
    parser.add_argument("csv_path", help="Input C++ log CSV")
    parser.add_argument("npz_path", help="Output .npz path")
    parser.add_argument("--val-idx", type=int, default=-1)
    parser.add_argument("--dataset-id", type=int, default=-1)
    parser.add_argument("--category", default="custom")
    parser.add_argument("--move-time-ms", type=int, default=20)
    args = parser.parse_args()

    with open(args.csv_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise RuntimeError("Empty CSV file")

    m = len(rows)
    def col(name, dtype=np.float32):
        return np.array([dtype(r[name]) for r in rows], dtype=dtype)

    def mat6(prefix, dtype=np.float32):
        return np.stack([col(f"{prefix}_{i}", dtype) for i in range(6)], axis=1)

    def mat3(prefix):
        return np.stack([col(f"{prefix}_{i}", np.float32) for i in range(3)], axis=1)

    def mat4(prefix):
        return np.stack([col(f"{prefix}_{i}", np.float32) for i in range(4)], axis=1)

    q_des_deg = mat6("q_des_deg")
    q_act_deg = mat6("q_actual_deg")
    q_cmd_deg = mat6("q_cmd_deg")
    ee_pos_des = mat3("ee_pos_des")
    ee_pos_act = mat3("ee_pos_actual")

    joint_err_deg = np.abs(q_des_deg - q_act_deg).astype(np.float32)
    ee_err_mm = (np.linalg.norm(ee_pos_des - ee_pos_act, axis=-1) * 1000.0).astype(np.float32)

    out = Path(args.npz_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        val_idx=np.int32(args.val_idx),
        dataset_id=np.int32(args.dataset_id),
        category=str(args.category),
        move_time_ms=np.int32(args.move_time_ms),
        t=col("t", np.float32),
        t_wall_s=col("t_wall_s", np.float64),
        loop_dt_ms=col("loop_dt_ms", np.float32),
        t_read_ms=col("t_read_ms", np.float32),
        t_infer_ms=col("t_infer_ms", np.float32),
        t_write_ms=col("t_write_ms", np.float32),
        q_des_deg=q_des_deg,
        q_actual_deg=q_act_deg,
        q_cmd_deg=q_cmd_deg,
        q_des_rad=np.radians(q_des_deg - 90.0).astype(np.float32),
        q_actual_rad=np.radians(q_act_deg - 90.0).astype(np.float32),
        q_cmd_rad=np.radians(q_cmd_deg - 90.0).astype(np.float32),
        raw_action=mat6("raw_action", np.float32),
        raw_pos_meas=mat6("raw_pos_meas", np.int32),
        raw_pos_cmd=mat6("raw_pos_cmd", np.int32),
        read_valid=mat6("read_valid", np.int32).astype(bool),
        clamped_flag=col("clamped_flag", np.int32).astype(bool),
        ee_pos_des=ee_pos_des,
        ee_pos_actual=ee_pos_act,
        ee_quat_des=mat4("ee_quat_des"),
        ee_quat_actual=mat4("ee_quat_actual"),
        joint_err_deg=joint_err_deg,
        ee_err_mm=ee_err_mm,
        ori_err_deg=col("ori_err_deg", np.float32),
    )
    print(f"[csv_to_npz] Converted {m} steps -> {out}")


if __name__ == "__main__":
    main()

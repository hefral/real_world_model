#!/usr/bin/env python3
"""
Export all 23 validation trajectories from an eval trajectories/ directory
into cpp_deploy/data/val_23/ CSVs + manifest.json for Jetson batch real-robot collection.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Export all 23 val .npz trajectories to CSV + manifest")
    parser.add_argument(
        "--eval-dir",
        default="rl/logs/rsl_rl/dofbot_track/2026-12-16_21-58-37_ppo_sim2real_v2/eval/model_1999_val_delay80ms/trajectories",
        help="Directory containing val_00..val_22*.npz",
    )
    parser.add_argument(
        "--out-dir",
        default="cpp_deploy/data/val_23",
        help="Output directory for CSV files and manifest.json",
    )
    args = parser.parse_args()

    eval_dir = Path(args.eval_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    npz_files = sorted(eval_dir.glob("val_*.npz"))
    if not npz_files:
        raise RuntimeError(f"No val_*.npz files found in {eval_dir}")

    manifest = []
    header = (
        ["step", "t"]
        + [f"q_des_deg_{i}" for i in range(6)]
        + [f"q_actual_deg_{i}" for i in range(6)]
        + [f"q_cmd_deg_{i}" for i in range(6)]
        + ["ee_des_x", "ee_des_y", "ee_des_z", "ee_act_x", "ee_act_y", "ee_act_z"]
    )

    for npz_path in npz_files:
        d = np.load(npz_path)
        stem = npz_path.stem
        csv_name = stem + ".csv"
        csv_path = out_dir / csv_name

        t = d["t"]
        q_des = d["q_des_deg"]
        q_act = d["q_actual_deg"]
        q_cmd = d["q_cmd_deg"]
        ee_des = d["ee_pos_des"]
        ee_act = d["ee_pos_actual"]

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(header)
            for k in range(len(t)):
                w.writerow(
                    [k, f"{float(t[k]):.6f}"]
                    + [f"{float(v):.6f}" for v in q_des[k]]
                    + [f"{float(v):.6f}" for v in q_act[k]]
                    + [f"{float(v):.6f}" for v in q_cmd[k]]
                    + [f"{float(v):.6f}" for v in ee_des[k]]
                    + [f"{float(v):.6f}" for v in ee_act[k]]
                )

        manifest.append({
            "val_idx": int(d["val_idx"]),
            "dataset_id": int(d["dataset_id"]),
            "category": str(d["category"]),
            "stem": stem,
            "csv": csv_name,
            "steps": int(len(t)),
            "start_q_des_deg": [round(float(x), 2) for x in q_des[0]],
        })

    manifest.sort(key=lambda x: x["val_idx"])
    manifest_path = out_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"[export_all_val_23] Exported {len(manifest)} trajectories to {out_dir}")


if __name__ == "__main__":
    main()

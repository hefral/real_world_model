#!/usr/bin/env python3
"""Interactive 3D MuJoCo player & CLI inspector for the 200-trajectory DOFBOT dataset.

Usage examples:
  # 1. Print summary table of all 200 trajectories
  .venv/bin/python mujoco_sim/inspect_trajectories.py --list

  # 2. Launch 3D interactive MuJoCo player starting from trajectory #0
  .venv/bin/python mujoco_sim/inspect_trajectories.py

  # 3. Jump to a specific trajectory ID (with collision bodies shown)
  .venv/bin/python mujoco_sim/inspect_trajectories.py --id 15 --collision

  # 4. Browse only a specific category or joint
  .venv/bin/python mujoco_sim/inspect_trajectories.py --category single_step
  .venv/bin/python mujoco_sim/inspect_trajectories.py --category single_sine --joint joint1
  .venv/bin/python mujoco_sim/inspect_trajectories.py --category multi_pick_place_like

Hotkeys inside the 3D MuJoCo window:
  N / Right Arrow : Next trajectory
  P / Left Arrow  : Previous trajectory
  R               : Replay current trajectory from t = 0
  M               : Toggle playback mode (Closed-Loop PD Tracking vs Pure Reference q_des)
  Space           : Pause / Resume playback
  2 / 3           : Toggle visual meshes / simplified box-cylinder collision bodies
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np


SIM_DIR = Path(__file__).resolve().parent
DEFAULT_SCENE = SIM_DIR / "scene.xml"
DEFAULT_DATASET = SIM_DIR / "dataset"

# GLFW key codes for key_callback
KEY_SPACE = 32
KEY_RIGHT = 262
KEY_LEFT = 263
KEY_M = ord("M")
KEY_N = ord("N")
KEY_P = ord("P")
KEY_R = ord("R")


def _mj_qpos_from_q6(q6: np.ndarray) -> np.ndarray:
    q7 = np.empty(7, dtype=np.float64)
    q7[:5] = q6[:5]
    q7[5] = q6[5]
    q7[6] = q6[5]
    return q7


def _draw_paths(
    viewer: mujoco.viewer.Handle,
    ee_des: np.ndarray,
    ee_actual_pts: list[np.ndarray],
) -> None:
    """Draw planned EE path (cyan) and live tracked EE path (green) in user_scn."""
    scn = viewer.user_scn
    scn.ngeom = 0
    identity = np.eye(3, dtype=np.float64).ravel()

    # Subsample planned curve cleanly (~75 points)
    step = max(1, len(ee_des) // 75)
    for p in ee_des[::step]:
        if scn.ngeom >= scn.maxgeom - 1:
            break
        mujoco.mjv_initGeom(
            scn.geoms[scn.ngeom],
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=np.array([0.0028, 0.0, 0.0], dtype=np.float64),
            pos=p.astype(np.float64),
            mat=identity,
            rgba=np.array([0.2, 0.78, 1.0, 0.35], dtype=np.float32),
        )
        scn.ngeom += 1

    # Live tracked trail (green)
    max_trail = min(len(ee_actual_pts), max(0, scn.maxgeom - scn.ngeom))
    if max_trail > 0:
        stride = max(1, len(ee_actual_pts) // max(1, max_trail))
        for p in ee_actual_pts[::stride]:
            if scn.ngeom >= scn.maxgeom:
                break
            mujoco.mjv_initGeom(
                scn.geoms[scn.ngeom],
                type=mujoco.mjtGeom.mjGEOM_SPHERE,
                size=np.array([0.0038, 0.0, 0.0], dtype=np.float64),
                pos=p.astype(np.float64),
                mat=identity,
                rgba=np.array([0.15, 0.95, 0.45, 0.85], dtype=np.float32),
            )
            scn.ngeom += 1


def print_summary_list(manifest: dict, items: list[dict]) -> None:
    print(f"=== DOFBOT Trajectory Dataset ({len(items)} / {manifest['num_trajectories']} shown) ===")
    print(f"Sample rate: {manifest['sample_rate_hz']} Hz | Duration: {manifest['duration_s']} s | "
          f"Collisions: {manifest['collision_count']} | Global min clearance: {manifest['min_clearance_mm_global']:.2f} mm")
    print(f"Root-joint participation: {manifest['root_joint_participation']['count']}/{manifest['num_trajectories']} "
          f"({manifest['root_joint_participation']['ratio_pct']}%)")
    print("\nCategory counts:")
    for k, v in manifest["category_counts"].items():
        print(f"  {k:26s}: {v:3d}")
    print("\n ID | Category                  | Subcategory      | Active Joints            | MinClr | MaxErr | Description")
    print("-" * 116)
    for it in items:
        aj = ",".join(j.replace("joint", "J").replace("gripper", "G") for j in it["active_joints"])
        print(
            f"{it['id']:3d} | {it['category']:25s} | {it['subcategory']:16s} | "
            f"{aj:24s} | {it['min_clearance_mm']:5.1f}m | {it['max_track_err_deg']:5.1f}° | {it['description']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect and replay DOFBOT 200-trajectory dataset")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE)
    parser.add_argument("--id", type=int, default=None, help="Start at specific trajectory ID (0..199)")
    parser.add_argument("--category", type=str, default=None, help="Filter by trajectory category")
    parser.add_argument("--joint", type=str, default=None, help="Filter by active joint name (e.g. joint1, gripper)")
    parser.add_argument("--list", action="store_true", help="Print formatted table and exit")
    parser.add_argument("--collision", action="store_true", help="Show simplified box/cylinder colliders on startup")
    parser.add_argument("--kinematic", action="store_true", help="Start in pure kinematic q_des replay mode")
    parser.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier (default: 1.0)")
    args = parser.parse_args()

    manifest_path = args.dataset / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Dataset manifest not found at {manifest_path}. Run generate_trajectories.py first."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    items = manifest["trajectories"]

    if args.category:
        items = [it for it in items if it["category"] == args.category]
    if args.joint:
        items = [it for it in items if args.joint in it["active_joints"]]

    if not items:
        print("No trajectories matched the given filter.")
        return

    if args.list:
        print_summary_list(manifest, items)
        return

    # Find initial playlist index
    play_idx = 0
    if args.id is not None:
        matches = [i for i, it in enumerate(items) if it["id"] == args.id]
        if matches:
            play_idx = matches[0]
        else:
            print(f"[warn] Trajectory ID {args.id} not in filtered list; starting at #{items[0]['id']}.")

    model = mujoco.MjModel.from_xml_path(str(args.scene))
    data = mujoco.MjData(model)
    ee_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
    dt_ctrl = float(manifest["dt"])
    substeps = int(round(dt_ctrl / model.opt.timestep))

    state = {
        "play_idx": play_idx,
        "step_k": 0,
        "paused": False,
        "kinematic": bool(args.kinematic),
        "need_load": True,
        "traj": None,
        "meta": None,
        "trail": [],
    }

    def load_current() -> None:
        meta = items[state["play_idx"]]
        npz_path = args.dataset / meta["file"]
        traj = dict(np.load(npz_path))
        state["traj"] = traj
        state["meta"] = meta
        state["step_k"] = 0
        state["trail"] = []
        state["need_load"] = False

        q0 = traj["q_des"][0]
        mujoco.mj_resetData(model, data)
        data.qpos[:] = _mj_qpos_from_q6(q0)
        data.qvel[:] = 0.0
        data.ctrl[:] = q0
        mujoco.mj_forward(model, data)

        mode_str = "KINEMATIC (q_des)" if state["kinematic"] else "CLOSED-LOOP TRACKING (PD -> q_sim)"
        print(
            f"\n[Playing {state['play_idx'] + 1}/{len(items)}] "
            f"#{meta['id']:03d} | {meta['category']} ({meta['subcategory']}) | "
            f"active={meta['active_joints']} | min_clr={meta['min_clearance_mm']:.1f}mm | "
            f"mode={mode_str}"
        )
        print(f"   {meta['description']}")

    def on_key(keycode: int) -> None:
        if keycode in (KEY_RIGHT, KEY_N):
            state["play_idx"] = (state["play_idx"] + 1) % len(items)
            state["need_load"] = True
        elif keycode in (KEY_LEFT, KEY_P):
            state["play_idx"] = (state["play_idx"] - 1) % len(items)
            state["need_load"] = True
        elif keycode == KEY_R:
            state["need_load"] = True
        elif keycode == KEY_M:
            state["kinematic"] = not state["kinematic"]
            state["need_load"] = True
        elif keycode == KEY_SPACE:
            state["paused"] = not state["paused"]
            print(f"[Player] {'PAUSED' if state['paused'] else 'RESUMED'}")

    print("============================================================")
    print(f" DOFBOT 3D Trajectory Player | {len(items)} trajectories loaded")
    print("------------------------------------------------------------")
    print(" Hotkeys inside the MuJoCo window:")
    print("   [N / Right] Next traj      [P / Left] Previous traj")
    print("   [R]         Replay         [M] Toggle Closed-Loop / Kinematic")
    print("   [Space]     Pause/Resume   [2 / 3] Visual / Colliders")
    print("   Cyan dots = Planned EE path | Green dots = Live tracked EE")
    print("============================================================")

    with mujoco.viewer.launch_passive(model, data, key_callback=on_key) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        viewer.cam.lookat[:] = [0.0, -0.02, 0.16]
        viewer.cam.distance = 0.72
        viewer.cam.azimuth = 135.0
        viewer.cam.elevation = -22.0
        viewer.opt.geomgroup[0] = 1
        viewer.opt.geomgroup[2] = 1
        viewer.opt.geomgroup[3] = 1 if args.collision else 0
        if args.collision:
            viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True

        while viewer.is_running():
            t_frame0 = time.perf_counter()

            with viewer.lock():
                if state["need_load"]:
                    load_current()
                    _draw_paths(viewer, state["traj"]["ee_pos_des"], state["trail"])

                if not state["paused"]:
                    traj = state["traj"]
                    k = state["step_k"]
                    n_steps = len(traj["q_des"])

                    if state["kinematic"]:
                        data.qpos[:] = _mj_qpos_from_q6(traj["q_des"][k])
                        data.qvel[:] = 0.0
                        mujoco.mj_forward(model, data)
                    else:
                        data.ctrl[:] = traj["q_des"][k]
                        for _ in range(substeps):
                            mujoco.mj_step(model, data)

                    if k % 3 == 0:
                        state["trail"].append(data.site_xpos[ee_site_id].copy())
                        _draw_paths(viewer, traj["ee_pos_des"], state["trail"])

                    state["step_k"] = k + 1
                    if state["step_k"] >= n_steps:
                        # Loop current trajectory after a brief visual hold
                        state["need_load"] = True

            viewer.sync()

            target_dt = dt_ctrl / max(args.speed, 0.1)
            sleep_s = target_dt - (time.perf_counter() - t_frame0)
            if sleep_s > 0:
                time.sleep(sleep_s)


if __name__ == "__main__":
    main()

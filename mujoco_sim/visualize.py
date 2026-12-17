#!/usr/bin/env python3
"""Interactive MuJoCo visualizer for the Yahboom DOFBOT arm (5-DOF + Gripper).

Usage examples:
  # 1. Interactive mode (drag right-panel Control sliders: joint1..joint5 + gripper)
  .venv/bin/python mujoco_sim/visualize.py

  # 2. Inspect simplified primitive collision bodies (box & cylinder + contact points)
  .venv/bin/python mujoco_sim/visualize.py --collision

  # 3. Collision-only mode (hide visual meshes, show only box/cylinder colliders)
  .venv/bin/python mujoco_sim/visualize.py --collision --hide-visual

  # 4. Smooth trajectory + gripper open/close tracking demo with EE trail
  .venv/bin/python mujoco_sim/visualize.py --demo

Useful MuJoCo Viewer shortcuts:
  2          Toggle visual meshes (group 2)
  3          Toggle simplified primitive collision geoms (group 3)
  C          Toggle contact points
  F          Toggle contact forces
  [ / ]      Cycle camera presets (overview / front / side / top)
  Space      Pause / Resume simulation
  Backspace  Reset simulation
"""

from __future__ import annotations

import argparse
import time
from collections import deque
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np


DEFAULT_SCENE = Path(__file__).resolve().parent / "scene.xml"


def _apply_initial_view(
    viewer: mujoco.viewer.Handle,
    show_collision: bool,
    hide_visual: bool,
    show_contacts: bool,
) -> None:
    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    viewer.cam.lookat[:] = [0.0, -0.02, 0.16]
    viewer.cam.distance = 0.68
    viewer.cam.azimuth = 135.0
    viewer.cam.elevation = -22.0

    viewer.opt.geomgroup[0] = 1  # floor / environment
    viewer.opt.geomgroup[2] = 0 if hide_visual else 1  # visual meshes
    viewer.opt.geomgroup[3] = 1 if show_collision else 0  # box/cylinder colliders

    if show_contacts or show_collision:
        viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
        viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = True


def _draw_ee_trail(viewer: mujoco.viewer.Handle, trail: deque[np.ndarray]) -> None:
    """Render a fading trail of the end-effector trajectory in user_scn."""
    scn = viewer.user_scn
    scn.ngeom = 0
    if len(trail) < 2:
        return
    max_geoms = min(len(trail), scn.maxgeom)
    identity = np.eye(3, dtype=np.float64).ravel()
    pts = list(trail)[-max_geoms:]
    n = len(pts)
    for i, p in enumerate(pts):
        alpha = 0.15 + 0.75 * (i / max(1, n - 1))
        mujoco.mjv_initGeom(
            scn.geoms[scn.ngeom],
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=np.array([0.0035, 0.0, 0.0], dtype=np.float64),
            pos=p.astype(np.float64),
            mat=identity,
            rgba=np.array([0.2, 0.85, 1.0, alpha], dtype=np.float32),
        )
        scn.ngeom += 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize DOFBOT in MuJoCo")
    parser.add_argument(
        "--xml",
        type=Path,
        default=DEFAULT_SCENE,
        help="Path to MJCF scene/model XML (default: mujoco_sim/scene.xml)",
    )
    parser.add_argument(
        "--keyframe",
        type=str,
        default="ready",
        choices=["home", "ready"],
        help="Initial keyframe pose (default: ready)",
    )
    parser.add_argument(
        "--collision",
        action="store_true",
        help="Show simplified box/cylinder collision geoms (group 3) and contact points on startup",
    )
    parser.add_argument(
        "--hide-visual",
        action="store_true",
        help="Hide visual meshes (group 2) on startup (useful with --collision)",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run a smooth joint-space + gripper open/close tracking demo with EE trail",
    )
    parser.add_argument(
        "--native",
        action="store_true",
        help="Launch MuJoCo built-in blocking viewer (full native Simulate UI)",
    )
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_path(str(args.xml))
    data = mujoco.MjData(model)

    kid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, args.keyframe)
    if kid >= 0:
        mujoco.mj_resetDataKeyframe(model, data, kid)
    mujoco.mj_forward(model, data)

    print("============================================================")
    print(f" DOFBOT MuJoCo Viewer | XML: {args.xml.name}")
    print("------------------------------------------------------------")
    print(" Shortcuts inside the MuJoCo window:")
    print("   [2]  Toggle visual meshes     [3]  Toggle box/cylinder colliders")
    print("   [C]  Toggle contact points    [F]  Toggle contact forces")
    print("   [Space] Pause / Resume        [Backspace] Reset")
    print("   Right Panel -> Control: drag joint1..joint5 + act_gripper")
    print("============================================================")

    if args.native:
        mujoco.viewer.launch(model, data)
        return

    ee_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
    trail: deque[np.ndarray] = deque(maxlen=180)
    last_contact_print = 0.0
    step_count = 0

    with mujoco.viewer.launch_passive(model, data) as viewer:
        _apply_initial_view(
            viewer=viewer,
            show_collision=args.collision,
            hide_visual=args.hide_visual,
            show_contacts=args.collision,
        )

        t0 = time.perf_counter()
        while viewer.is_running():
            step_start = time.perf_counter()

            with viewer.lock():
                if args.demo:
                    t = time.perf_counter() - t0
                    # Smooth multi-frequency arm + periodic gripper open/close trajectory
                    q_ref = np.array(
                        [
                            0.85 * np.sin(0.55 * t),
                            0.35 + 0.40 * np.sin(0.45 * t + 0.3),
                            -0.55 + 0.45 * np.sin(0.65 * t + 1.0),
                            -0.45 + 0.40 * np.sin(0.75 * t + 1.8),
                            0.90 * np.sin(0.85 * t),
                            0.015 + 0.014 * np.sin(1.4 * t),  # gripper half-gap [0.001..0.029] m
                        ]
                    )
                    q_ref = np.clip(
                        q_ref,
                        model.actuator_ctrlrange[:, 0],
                        model.actuator_ctrlrange[:, 1],
                    )
                    data.ctrl[:] = q_ref

                mujoco.mj_step(model, data)
                step_count += 1

                if args.demo and ee_site_id >= 0 and step_count % 10 == 0:
                    trail.append(data.site_xpos[ee_site_id].copy())
                    _draw_ee_trail(viewer, trail)

                if data.ncon > 0 and (step_start - last_contact_print) > 1.0:
                    pairs = set()
                    for c in range(data.ncon):
                        con = data.contact[c]
                        g1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, con.geom1)
                        g2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, con.geom2)
                        pairs.add((g1, g2))
                    print(f"[Contact t={data.time:6.2f}s] {sorted(pairs)}")
                    last_contact_print = step_start

            viewer.sync()

            elapsed = time.perf_counter() - step_start
            sleep_dt = model.opt.timestep - elapsed
            if sleep_dt > 0:
                time.sleep(sleep_dt)


if __name__ == "__main__":
    main()

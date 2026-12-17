#!/usr/bin/env python3
"""
Interactive MuJoCo Multi-Trajectory Comparison Viewer for DOFBOT.

Overlays up to 4 DOFBOT arms and their 3D end-effector trails in MuJoCo:
  [Key 1 / Geom Group 1]  Ref (q_des)            — Translucent Green
  [Key 2 / Geom Group 2]  Sim PPO (80ms)         — Translucent Purple
  [Key 3 / Geom Group 3]  Real Open-Loop         — Orange
  [Key 4 / Geom Group 4]  Real PPO Closed-Loop   — Bright Blue

Each trajectory (both its 3D robot model AND its 3D EE trail) can be toggled
ON/OFF independently at any time via keyboard keys `1`, `2`, `3`, `4` OR via
MuJoCo's left sidebar: `Rendering -> Geom Groups -> 1 / 2 / 3 / 4`.

Playback shortcuts:
  1 / 2 / 3 / 4   Toggle each trajectory (arm + EE trail) ON/OFF independently
  Space           Pause / Resume playback
  Backspace       Restart from t = 0
  Left / Right    Step backward / forward 1 frame (when paused or playing)
  - / =           Slow down / speed up (0.25x, 0.5x, 1.0x, 2.0x)
  T               Toggle 3D end-effector trails ON/OFF
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import mujoco
import mujoco.viewer
import numpy as np

MUJOCO_DIR = Path(__file__).resolve().parent
DOFBOT_XML = MUJOCO_DIR / "dofbot.xml"


def _servo_deg_to_qpos7(servo_deg: np.ndarray) -> np.ndarray:
    """Convert 6-DOF servo degrees [S1..S6] to MuJoCo 7-DOF qpos [j1..j5, grip_L, grip_R]."""
    qpos = np.zeros(7, dtype=np.float64)
    qpos[:5] = np.radians(servo_deg[:5] - 90.0)
    # S6: 160 deg = closed (0.000 m), 20 deg = 60mm full open (0.030 m half-gap)
    frac = np.clip((160.0 - float(servo_deg[5])) / 140.0, 0.0, 1.0)
    half_gap = 0.030 * frac
    qpos[5] = half_gap
    qpos[6] = half_gap
    return qpos


def _build_multi_robot_xml(tracks: list[dict], side_by_side: bool = False) -> str:
    """Build a multi-robot kinematic-overlay MJCF scene from dofbot.xml."""
    src_root = ET.parse(DOFBOT_XML).getroot()
    src_asset = src_root.find("asset")
    src_worldbody = src_root.find("worldbody")
    src_base = src_worldbody.find("body[@name='base_link']")
    if src_asset is None or src_base is None:
        raise RuntimeError("Invalid dofbot.xml structure")

    meshdir = (MUJOCO_DIR.parent / "assets" / "meshes").resolve()

    root = ET.Element("mujoco", {"model": "dofbot_multi_compare"})
    ET.SubElement(root, "compiler", {
        "angle": "radian",
        "meshdir": str(meshdir),
        "autolimits": "true",
    })
    ET.SubElement(root, "option", {"timestep": "0.02", "gravity": "0 0 0"})

    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "headlight", {
        "diffuse": "0.65 0.65 0.65",
        "ambient": "0.35 0.35 0.35",
        "specular": "0.15 0.15 0.15",
    })
    ET.SubElement(visual, "rgba", {"haze": "0.08 0.10 0.14 1"})
    ET.SubElement(visual, "global", {"azimuth": "135", "elevation": "-22"})

    asset = ET.SubElement(root, "asset")
    ET.SubElement(asset, "texture", {
        "type": "skybox", "builtin": "gradient",
        "rgb1": "0.10 0.13 0.18", "rgb2": "0.04 0.05 0.08",
        "width": "512", "height": "512",
    })
    ET.SubElement(asset, "texture", {
        "type": "2d", "name": "groundplane", "builtin": "checker",
        "mark": "edge", "rgb1": "0.16 0.19 0.24", "rgb2": "0.12 0.15 0.19",
        "markrgb": "0.35 0.42 0.50", "width": "300", "height": "300",
    })
    ET.SubElement(asset, "material", {
        "name": "groundplane", "texture": "groundplane",
        "texuniform": "true", "texrepeat": "5 5", "reflectance": "0.08",
    })

    # Copy meshes with resolved absolute paths
    for mesh in src_asset.findall("mesh"):
        m_copy = copy.deepcopy(mesh)
        rel_file = m_copy.attrib["file"]
        resolved = (meshdir / rel_file).resolve()
        m_copy.attrib["file"] = str(resolved)
        asset.append(m_copy)

    # Create one distinct material per trajectory
    for tr in tracks:
        rgba_str = " ".join(f"{c:.3f}" for c in tr["rgba"])
        ET.SubElement(asset, "material", {
            "name": f"mat_{tr['key']}",
            "rgba": rgba_str,
            "specular": "0.35",
            "shininess": "0.35",
        })

    worldbody = ET.SubElement(root, "worldbody")
    ET.SubElement(worldbody, "light", {
        "pos": "0.5 0.5 1.5", "dir": "-0.3 -0.3 -1", "directional": "true",
    })
    ET.SubElement(worldbody, "geom", {
        "name": "floor", "type": "plane", "size": "1.2 1.2 0.05",
        "material": "groundplane", "group": "0", "contype": "0", "conaffinity": "0",
    })

    n = len(tracks)
    for idx, tr in enumerate(tracks):
        prefix = tr["key"] + "_"
        grp = str(tr["group"])
        mat_name = f"mat_{tr['key']}"

        body_copy = copy.deepcopy(src_base)
        if side_by_side:
            x_off = (idx - 0.5 * (n - 1)) * 0.34
            body_copy.attrib["pos"] = f"{x_off:.4f} 0 0.0005"

        # Strip collision geoms & rename all bodies/joints/geoms/sites cleanly
        for parent in body_copy.iter():
            to_remove = []
            for child in list(parent):
                if child.tag == "geom" and child.attrib.get("class") == "collision":
                    to_remove.append(child)
            for child in to_remove:
                parent.remove(child)

        for elem in body_copy.iter():
            if "name" in elem.attrib:
                elem.attrib["name"] = prefix + elem.attrib["name"]
            if elem.tag == "joint":
                elem.attrib.pop("class", None)
                if "gripper" in elem.attrib.get("name", ""):
                    elem.attrib["type"] = "slide"
                else:
                    elem.attrib["type"] = "hinge"
            elif elem.tag == "geom":
                elem.attrib.pop("class", None)
                if "mesh" in elem.attrib:
                    elem.attrib["type"] = "mesh"
                elem.attrib["contype"] = "0"
                elem.attrib["conaffinity"] = "0"
                elem.attrib["group"] = grp
                elem.attrib["material"] = mat_name
                elem.attrib.pop("rgba", None)
            elif elem.tag == "site":
                elem.attrib["group"] = grp
                rgba_opaque = list(tr["rgba"][:3]) + [0.95]
                elem.attrib["rgba"] = " ".join(f"{c:.3f}" for c in rgba_opaque)

        worldbody.append(body_copy)

    return ET.tostring(root, encoding="unicode")


def _draw_trails(
    viewer: mujoco.viewer.Handle,
    tracks: list[dict],
    step_idx: int,
    show_trails: bool,
) -> None:
    scn = viewer.user_scn
    scn.ngeom = 0
    if not show_trails:
        return

    for tr in tracks:
        if not viewer.opt.geomgroup[tr["group"]]:
            continue
        pts = tr["ee_pts"]
        rgba = np.array([tr["rgba"][0], tr["rgba"][1], tr["rgba"][2], 0.92], dtype=np.float32)

        # Draw faint full-path guide (sampled every 4 steps) + bright active trail up to step_idx
        max_geoms = scn.maxgeom - 2
        if step_idx >= 1:
            stride = 2 if step_idx > 120 else 1
            indices = list(range(0, step_idx + 1, stride))
            if indices[-1] != step_idx:
                indices.append(step_idx)
            for a, b in zip(indices[:-1], indices[1:]):
                if scn.ngeom >= max_geoms:
                    break
                p0 = pts[a]
                p1 = pts[b]
                if np.linalg.norm(p1 - p0) < 1e-6:
                    continue
                g = scn.geoms[scn.ngeom]
                mujoco.mjv_initGeom(
                    g,
                    type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                    size=np.zeros(3),
                    pos=np.zeros(3),
                    mat=np.eye(3).flatten(),
                    rgba=rgba,
                )
                mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.0022, p0, p1)
                scn.ngeom += 1

        # Highlight current EE sphere
        if scn.ngeom < scn.maxgeom:
            g = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(
                g,
                type=mujoco.mjtGeom.mjGEOM_SPHERE,
                size=np.array([0.007, 0.0, 0.0]),
                pos=pts[step_idx],
                mat=np.eye(3).flatten(),
                rgba=rgba,
            )
            scn.ngeom += 1


def main() -> None:
    parser = argparse.ArgumentParser(description="MuJoCo 3-Trajectory Comparison Viewer (Toggleable)")
    parser.add_argument(
        "--open-loop",
        default="runtime_data/real_logs/run_02_open_loop/val_00_id011_single_sine.npz",
        help="Real Open-Loop .npz path",
    )
    parser.add_argument(
        "--ppo",
        default="runtime_data/real_logs/run_02_ppo/val_00_id011_single_sine.npz",
        help="Real PPO .npz path",
    )
    parser.add_argument(
        "--sim",
        default="rl/logs/rsl_rl/dofbot_track/2026-12-16_21-58-37_ppo_sim2real_v2/eval/model_1999_val_delay50ms/trajectories/val_00_id011_single_sine.npz",
        help="Optional Sim PPO .npz path (pass empty string to disable 4th robot)",
    )
    parser.add_argument(
        "--side-by-side",
        action="store_true",
        help="Place robots side-by-side instead of overlaid at origin",
    )
    parser.add_argument(
        "--headless-test",
        action="store_true",
        help="Verify XML generation and kinematics forward pass without opening GUI window",
    )
    args = parser.parse_args()

    ol = np.load(args.open_loop)
    ppo = np.load(args.ppo)
    has_sim = bool(args.sim and Path(args.sim).is_file())
    sim = np.load(args.sim) if has_sim else None

    T = min(len(ol["t"]), len(ppo["t"]))
    if sim is not None:
        T = min(T, len(sim["t"]))
    times = ol["t"][:T]

    # Fixed key/group mapping:
    #   1 = Ref (目标轨迹)
    #   2 = Sim (仿真轨迹)
    #   3 = Open-Loop (真机开环)
    #   4 = PPO (真机闭环)
    tracks = [
        {
            "key": "ref",
            "label": "1: Ref 参考目标轨迹 (绿)",
            "group": 1,
            "rgba": [0.18, 0.86, 0.45, 0.55],
            "q_deg": ol["q_des_deg"][:T],
            "default_on": True,
        },
    ]
    if sim is not None:
        tracks.append({
            "key": "sim",
            "label": "2: Sim 仿真轨迹 (紫)",
            "group": 2,
            "rgba": [0.76, 0.40, 1.00, 0.58],
            "q_deg": sim["q_actual_deg"][:T],
            "default_on": True,
        })
    tracks.extend([
        {
            "key": "ol",
            "label": "3: Real Open-Loop 真机开环 (橙)",
            "group": 3,
            "rgba": [1.00, 0.55, 0.14, 0.78],
            "q_deg": ol["q_actual_deg"][:T],
            "default_on": True,
        },
        {
            "key": "ppo",
            "label": "4: Real PPO 真机闭环 (蓝)",
            "group": 4,
            "rgba": [0.24, 0.62, 1.00, 0.88],
            "q_deg": ppo["q_actual_deg"][:T],
            "default_on": True,
        },
    ])

    xml_str = _build_multi_robot_xml(tracks, side_by_side=args.side_by_side)
    model = mujoco.MjModel.from_xml_string(xml_str)
    data = mujoco.MjData(model)

    # Precompute qpos arrays and world-frame EE site positions for each track
    for tr in tracks:
        prefix = tr["key"] + "_"
        j_names = [
            f"{prefix}joint1", f"{prefix}joint2", f"{prefix}joint3",
            f"{prefix}joint4", f"{prefix}joint5",
            f"{prefix}gripper_left_joint", f"{prefix}gripper_right_joint",
        ]
        tr["qpos_adr"] = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in j_names]
        tr["ee_site_id"] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{prefix}ee_site")
        tr["qpos_seq"] = np.array([_servo_deg_to_qpos7(tr["q_deg"][k]) for k in range(T)], dtype=np.float64)
        tr["ee_pts"] = np.zeros((T, 3), dtype=np.float64)

    for k in range(T):
        for tr in tracks:
            for i, adr in enumerate(tr["qpos_adr"]):
                data.qpos[adr] = tr["qpos_seq"][k, i]
        mujoco.mj_forward(model, data)
        for tr in tracks:
            tr["ee_pts"][k] = data.site_xpos[tr["ee_site_id"]].copy()

    if args.headless_test:
        print(f"[headless-test] Loaded {len(tracks)} robots ({T} frames), nq={model.nq}, ngeom={model.ngeom}")
        for tr in tracks:
            print(f"  Group {tr['group']} | {tr['label']} | EE[0]={np.round(tr['ee_pts'][0]*1000, 1)} mm")
        return

    state = {
        "paused": False,
        "step": 0,
        "speed_idx": 2,  # 1.0x
        "speeds": [0.25, 0.5, 1.0, 2.0],
        "show_trails": True,
    }

    print("=" * 72)
    print(" DOFBOT MuJoCo 多轨迹对比查看器 (支持单独开关每条轨迹)")
    print("=" * 72)
    for tr in tracks:
        init_tag = "ON" if tr["default_on"] else "OFF (按数字键开启)"
        print(f"  [按键 {tr['group']}]  {tr['label']:34s} -> 初始 {init_tag}")
    print("-" * 72)
    print("  快捷键: [1/2/3/4] 独立开关对应轨迹 | [Space] 暂停/继续 | [Backspace] 重播")
    print("          [Left/Right] 单步微调      | [- / =] 调速      | [T] 开关末端轨迹线")
    print("  提示: 也可在 MuJoCo 左侧面板 Rendering -> Geom Groups 中勾选 1/2/3/4")
    print("=" * 72)

    def on_key(keycode: int) -> None:
        if keycode == 32:  # Space
            state["paused"] = not state["paused"]
        elif keycode == 259:  # Backspace
            state["step"] = 0
        elif keycode == 263:  # Left arrow
            state["paused"] = True
            state["step"] = max(0, state["step"] - 1)
        elif keycode == 262:  # Right arrow
            state["paused"] = True
            state["step"] = min(T - 1, state["step"] + 1)
        elif keycode in (45, 95):  # -
            state["speed_idx"] = max(0, state["speed_idx"] - 1)
        elif keycode in (61, 43):  # = / +
            state["speed_idx"] = min(len(state["speeds"]) - 1, state["speed_idx"] + 1)
        elif keycode in (84, 116):  # T / t
            state["show_trails"] = not state["show_trails"]

    with mujoco.viewer.launch_passive(model, data, key_callback=on_key) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        viewer.cam.lookat[:] = [0.0, 0.0, 0.16]
        viewer.cam.distance = 0.72 if not args.side_by_side else 1.15
        viewer.cam.azimuth = 135.0
        viewer.cam.elevation = -24.0

        viewer.opt.geomgroup[0] = 1  # Floor
        for tr in tracks:
            viewer.opt.geomgroup[tr["group"]] = 1 if tr["default_on"] else 0

        last_advance = time.perf_counter()
        dt_base = 0.02

        while viewer.is_running():
            now = time.perf_counter()
            speed = state["speeds"][state["speed_idx"]]
            if not state["paused"] and (now - last_advance) >= (dt_base / speed):
                state["step"] = (state["step"] + 1) % T
                last_advance = now

            k = state["step"]
            with viewer.lock():
                for tr in tracks:
                    for i, adr in enumerate(tr["qpos_adr"]):
                        data.qpos[adr] = tr["qpos_seq"][k, i]
                mujoco.mj_forward(model, data)
                _draw_trails(viewer, tracks, k, state["show_trails"])

            viewer.sync()
            time.sleep(0.008)


if __name__ == "__main__":
    main()

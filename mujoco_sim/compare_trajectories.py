#!/usr/bin/env python3
"""
Interactive MuJoCo Multi-Trajectory Comparison Viewer for DOFBOT.

Overlays up to 4 DOFBOT arms and their 3D end-effector trails in MuJoCo:
  [Key 1 / Geom Group 1]  Ref (q_des)            — Translucent Green
  [Key 2 / Geom Group 2]  Sim PPO (50ms delay)   — Translucent Purple
  [Key 3 / Geom Group 3]  Sim PPO (0ms delay)    — Orange
  [Key 4 / Geom Group 4]  Real PPO Closed-Loop   — Bright Blue

Supports loading all 23 validation trajectories at once (default) and switching
between them live via PgUp / PgDn (or B / N / , / .).

Playback shortcuts:
  1 / 2 / 3 / 4           Toggle each trajectory (arm + EE trail) ON/OFF independently
  PgUp / B / ,            Previous trajectory (wraps around)
  PgDn / N / .            Next trajectory (wraps around)
  Space                   Pause / Resume playback
  Enter / Backspace       Restart current trajectory from t = 0
  Left / Right            Step backward / forward 1 frame
  - / =                   Slow down / speed up (0.25x, 0.5x, 1.0x, 2.0x)
  T                       Toggle 3D end-effector trails ON/OFF
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path
from threading import Lock
import time
import xml.etree.ElementTree as ET

import mujoco
import mujoco.viewer
import numpy as np

MUJOCO_DIR = Path(__file__).resolve().parent
DOFBOT_XML = MUJOCO_DIR / "dofbot.xml"

DEFAULT_REAL_DIR = "runtime_data/real_logs/val23_real_rep3/averaged"
DEFAULT_SIM50_DIR = (
    "rl/logs/rsl_rl/dofbot_track/2026-12-16_21-58-37_ppo_sim2real_v2/"
    "eval/model_1999_val_delay50ms/trajectories"
)
DEFAULT_SIM0_DIR = (
    "rl/logs/rsl_rl/dofbot_track/2026-12-16_21-58-37_ppo_sim2real_v2/"
    "eval/model_1999_val_delay0ms/trajectories"
)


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


def _build_multi_robot_xml(track_specs: list[dict], side_by_side: bool = False) -> str:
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

    for mesh in src_asset.findall("mesh"):
        m_copy = copy.deepcopy(mesh)
        rel_file = m_copy.attrib["file"]
        resolved = (meshdir / rel_file).resolve()
        m_copy.attrib["file"] = str(resolved)
        asset.append(m_copy)

    for tr in track_specs:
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

    n = len(track_specs)
    for idx, tr in enumerate(track_specs):
        prefix = tr["key"] + "_"
        grp = str(tr["group"])
        mat_name = f"mat_{tr['key']}"

        body_copy = copy.deepcopy(src_base)
        if side_by_side:
            x_off = (idx - 0.5 * (n - 1)) * 0.34
            body_copy.attrib["pos"] = f"{x_off:.4f} 0 0.0005"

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


def _discover_episodes(args: argparse.Namespace) -> list[dict]:
    """Discover either a single trajectory tuple or a full batch of 23 trajectories."""
    episodes: list[dict] = []

    if args.ppo:
        ppo_path = Path(args.ppo)
        sim50_path = Path(args.sim) if args.sim else None
        sim0_path = Path(args.sim0) if args.sim0 else None

        if ppo_path.is_dir():
            for ppo_f in sorted(ppo_path.glob("*.npz")):
                sim50_f = (sim50_path / ppo_f.name) if (sim50_path and sim50_path.is_dir()) else None
                sim0_f = (sim0_path / ppo_f.name) if (sim0_path and sim0_path.is_dir()) else None
                if sim50_f is not None and not sim50_f.is_file():
                    sim50_f = None
                if sim0_f is not None and not sim0_f.is_file():
                    sim0_f = None
                episodes.append({
                    "name": ppo_f.stem,
                    "ppo": ppo_f,
                    "sim50": sim50_f,
                    "sim0": sim0_f,
                })
        else:
            if not ppo_path.is_file():
                raise FileNotFoundError(f"Real PPO npz not found: {ppo_path}")
            sim50_f = sim50_path if (sim50_path and sim50_path.is_file()) else None
            sim0_f = sim0_path if (sim0_path and sim0_path.is_file()) else None
            episodes.append({
                "name": ppo_path.stem,
                "ppo": ppo_path,
                "sim50": sim50_f,
                "sim0": sim0_f,
            })
        return episodes

    # Default batch directory mode: <real_dir>/ppo/*.npz + <sim_dir>/*.npz + <sim0_dir>/*.npz
    real_dir = Path(args.real_dir)
    ppo_dir = real_dir / "ppo" if (real_dir / "ppo").is_dir() else real_dir
    sim50_dir = Path(args.sim_dir) if args.sim_dir else None
    sim0_dir = Path(args.sim0_dir) if args.sim0_dir else None

    if not ppo_dir.is_dir():
        raise FileNotFoundError(f"Real PPO directory not found: {ppo_dir}")

    for ppo_f in sorted(ppo_dir.glob("*.npz")):
        sim50_f = (sim50_dir / ppo_f.name) if (sim50_dir and sim50_dir.is_dir()) else None
        sim0_f = (sim0_dir / ppo_f.name) if (sim0_dir and sim0_dir.is_dir()) else None
        if sim50_f is not None and not sim50_f.is_file():
            sim50_f = None
        if sim0_f is not None and not sim0_f.is_file():
            sim0_f = None
        episodes.append({
            "name": ppo_f.stem,
            "ppo": ppo_f,
            "sim50": sim50_f,
            "sim0": sim0_f,
        })

    if not episodes:
        raise RuntimeError(f"No .npz trajectories found under {ppo_dir}")
    return episodes


def _load_episode_data(
    ep_meta: dict,
    track_specs: list[dict],
    model: mujoco.MjModel,
    data: mujoco.MjData,
    has_sim50_robot: bool,
    has_sim0_robot: bool,
) -> dict:
    """Load one episode's .npz arrays and precompute MuJoCo qpos + 3D EE trails."""
    ppo = np.load(ep_meta["ppo"])
    sim50 = np.load(ep_meta["sim50"]) if (has_sim50_robot and ep_meta["sim50"] is not None) else None
    sim0 = np.load(ep_meta["sim0"]) if (has_sim0_robot and ep_meta["sim0"] is not None) else None

    T = len(ppo["t"])
    if sim50 is not None:
        T = min(T, len(sim50["t"]))
    if sim0 is not None:
        T = min(T, len(sim0["t"]))
    times = np.asarray(ppo["t"][:T], dtype=np.float64)

    q_ref = np.asarray(ppo["q_des_deg"][:T], dtype=np.float64)
    q_ppo = np.asarray(ppo["q_actual_deg"][:T], dtype=np.float64)
    q_sim50 = np.asarray(sim50["q_actual_deg"][:T], dtype=np.float64) if sim50 is not None else q_ref.copy()
    q_sim0 = np.asarray(sim0["q_actual_deg"][:T], dtype=np.float64) if sim0 is not None else q_ref.copy()

    q_map = {
        "ref": q_ref,
        "sim50": q_sim50,
        "sim0": q_sim0,
        "ppo": q_ppo,
    }

    qpos_seqs: dict[str, np.ndarray] = {}
    ee_pts: dict[str, np.ndarray] = {}
    for tr in track_specs:
        key = tr["key"]
        q_deg = q_map[key]
        qpos_seqs[key] = np.array([_servo_deg_to_qpos7(q_deg[k]) for k in range(T)], dtype=np.float64)
        ee_pts[key] = np.zeros((T, 3), dtype=np.float64)

    for k in range(T):
        for tr in track_specs:
            key = tr["key"]
            for i, adr in enumerate(tr["qpos_adr"]):
                data.qpos[adr] = qpos_seqs[key][k, i]
        mujoco.mj_forward(model, data)
        for tr in track_specs:
            key = tr["key"]
            ee_pts[key][k] = data.site_xpos[tr["ee_site_id"]].copy()

    metrics: dict[str, dict[str, float]] = {}
    for key, npz_obj in (("sim50", sim50), ("sim0", sim0), ("ppo", ppo)):
        if npz_obj is None:
            continue
        q_err = np.abs(q_map[key][:, :5] - q_ref[:, :5])
        arm_mae = float(np.mean(q_err))
        if "ee_err_mm" in npz_obj:
            ee_mean_mm = float(np.mean(npz_obj["ee_err_mm"][:T]))
        elif "ee_pos_err_mm" in npz_obj:
            ee_mean_mm = float(np.mean(npz_obj["ee_pos_err_mm"][:T]))
        elif key in ee_pts and "ref" in ee_pts:
            ee_mean_mm = float(np.mean(np.linalg.norm(ee_pts[key] - ee_pts["ref"], axis=1) * 1000.0))
        else:
            ee_mean_mm = 0.0
        metrics[key] = {
            "arm_mae_deg": arm_mae,
            "ee_mm": ee_mean_mm,
        }

    return {
        "name": ep_meta["name"],
        "T": T,
        "times": times,
        "qpos_seqs": qpos_seqs,
        "ee_pts": ee_pts,
        "metrics": metrics,
        "has_sim50": sim50 is not None,
        "has_sim0": sim0 is not None,
    }


def _draw_trails(
    viewer: mujoco.viewer.Handle,
    track_specs: list[dict],
    ep_data: dict,
    step_idx: int,
    show_trails: bool,
) -> None:
    scn = viewer.user_scn
    scn.ngeom = 0
    if not show_trails:
        return

    for tr in track_specs:
        if tr["key"] == "sim50" and not ep_data["has_sim50"]:
            continue
        if tr["key"] == "sim0" and not ep_data["has_sim0"]:
            continue
        if not viewer.opt.geomgroup[tr["group"]]:
            continue
        pts = ep_data["ee_pts"][tr["key"]]
        rgba = np.array([tr["rgba"][0], tr["rgba"][1], tr["rgba"][2], 0.92], dtype=np.float32)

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


def _build_hud_texts(
    ep_idx: int,
    n_eps: int,
    ep_data: dict,
    step_idx: int,
    speed: float,
    paused: bool,
    show_trails: bool,
    track_specs: list[dict],
    vis_flags: tuple[bool, ...],
) -> list[tuple[int, int, str, str]]:
    """Build ASCII telemetry overlay payload for viewer.set_texts()."""
    T = ep_data["T"]
    t_sec = ep_data["times"][step_idx]
    t_end = ep_data["times"][-1]
    play_tag = "PAUSED" if paused else f"{speed:.2g}x PLAY"

    m = ep_data["metrics"]
    left_lines = [
        f"Trajectory [{ep_idx + 1:02d}/{n_eps:02d}]",
        "Playback",
    ]
    right_lines = [
        ep_data["name"],
        f"step {step_idx + 1:03d}/{T:03d} ({t_sec:.2f}/{t_end:.2f}s) | {play_tag}",
    ]
    if ep_data["has_sim50"] and "sim50" in m:
        left_lines.append("2: Sim PPO (50ms)")
        right_lines.append(f"{m['sim50']['arm_mae_deg']:5.2f} deg | {m['sim50']['ee_mm']:5.1f} mm")
    if ep_data["has_sim0"] and "sim0" in m:
        left_lines.append("3: Sim PPO (0ms)")
        right_lines.append(f"{m['sim0']['arm_mae_deg']:5.2f} deg | {m['sim0']['ee_mm']:5.1f} mm")
    left_lines.append("4: Real PPO")
    right_lines.append(f"{m['ppo']['arm_mae_deg']:5.2f} deg | {m['ppo']['ee_mm']:5.1f} mm")

    vis_tags = []
    for tr, on in zip(track_specs, vis_flags):
        if tr["key"] == "sim50" and not ep_data["has_sim50"]:
            continue
        if tr["key"] == "sim0" and not ep_data["has_sim0"]:
            continue
        vis_tags.append(f"[{tr['group']}:{tr['short']}:{'ON' if on else 'off'}]")
    left_lines.append("Visible Tracks")
    right_lines.append(" ".join(vis_tags) + f" | Trails:{'ON' if show_trails else 'off'}")

    help_l = "Hotkeys"
    help_r = (
        "PgUp/PgDn (B/N): Prev/Next Traj | 1-4: Toggle | "
        "Space: Pause | Left/Right: Step | -/=: Speed | T: Trails"
    )

    return [
        (
            mujoco.mjtFontScale.mjFONTSCALE_150.value,
            mujoco.mjtGridPos.mjGRID_TOPLEFT.value,
            "\n".join(left_lines),
            "\n".join(right_lines),
        ),
        (
            mujoco.mjtFontScale.mjFONTSCALE_100.value,
            mujoco.mjtGridPos.mjGRID_BOTTOMLEFT.value,
            help_l,
            help_r,
        ),
    ]


def _print_episode_banner(ep_idx: int, n_eps: int, ep_data: dict) -> None:
    m = ep_data["metrics"]
    parts = [f"[{ep_idx + 1:02d}/{n_eps:02d}] {ep_data['name']} (T={ep_data['T']})"]
    if ep_data["has_sim0"] and "sim0" in m:
        parts.append(f"Sim0: {m['sim0']['arm_mae_deg']:.2f}° / {m['sim0']['ee_mm']:.1f} mm")
    if ep_data["has_sim50"] and "sim50" in m:
        parts.append(f"Sim50: {m['sim50']['arm_mae_deg']:.2f}° / {m['sim50']['ee_mm']:.1f} mm")
    parts.append(f"Real PPO: {m['ppo']['arm_mae_deg']:.2f}° / {m['ppo']['ee_mm']:.1f} mm")
    print(" | ".join(parts), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="MuJoCo 4-Trajectory Comparison Viewer (Ref vs Sim50ms vs Sim0ms vs Real PPO)"
    )
    parser.add_argument(
        "--real-dir",
        default=DEFAULT_REAL_DIR,
        help="Directory containing ppo/*.npz (default: 23-val averaged logs)",
    )
    parser.add_argument(
        "--sim-dir",
        default=DEFAULT_SIM50_DIR,
        help="Directory of 50ms-delay Sim PPO .npz trajectories (pass '' to disable)",
    )
    parser.add_argument(
        "--sim0-dir",
        default=DEFAULT_SIM0_DIR,
        help="Directory of 0ms-delay Sim PPO .npz trajectories (pass '' to disable)",
    )
    parser.add_argument(
        "--ppo",
        default=None,
        help="Optional explicit Real PPO .npz file (or directory) to override --real-dir",
    )
    parser.add_argument(
        "--sim",
        default=None,
        help="Optional explicit 50ms Sim PPO .npz file (or directory) when using --ppo",
    )
    parser.add_argument(
        "--sim0",
        default=None,
        help="Optional explicit 0ms Sim PPO .npz file (or directory) when using --ppo",
    )
    parser.add_argument(
        "--start-idx",
        type=int,
        default=0,
        help="Initial trajectory index (0-based, default: 0)",
    )
    parser.add_argument(
        "--side-by-side",
        action="store_true",
        help="Place robots side-by-side instead of overlaid at origin",
    )
    parser.add_argument(
        "--headless-test",
        action="store_true",
        help="Verify XML generation and kinematics forward pass across all episodes without GUI",
    )
    args = parser.parse_args()

    episodes = _discover_episodes(args)
    n_eps = len(episodes)
    has_sim50_robot = any(ep["sim50"] is not None for ep in episodes)
    has_sim0_robot = any(ep["sim0"] is not None for ep in episodes)

    # Fixed key/group mapping:
    #   1 = Ref (参考目标轨迹)
    #   2 = Sim PPO 50ms (50ms 延迟仿真)
    #   3 = Sim PPO 0ms  (0ms 零延迟仿真)
    #   4 = Real PPO     (真机闭环)
    track_specs = [
        {
            "key": "ref",
            "short": "Ref",
            "label": "1: Ref 参考目标轨迹 (绿)",
            "group": 1,
            "rgba": [0.18, 0.86, 0.45, 0.55],
            "default_on": True,
        },
    ]
    if has_sim50_robot:
        track_specs.append({
            "key": "sim50",
            "short": "Sim50",
            "label": "2: Sim PPO 50ms 仿真轨迹 (紫)",
            "group": 2,
            "rgba": [0.76, 0.40, 1.00, 0.58],
            "default_on": True,
        })
    if has_sim0_robot:
        track_specs.append({
            "key": "sim0",
            "short": "Sim0",
            "label": "3: Sim PPO 0ms 零延迟仿真 (橙)",
            "group": 3,
            "rgba": [1.00, 0.55, 0.14, 0.78],
            "default_on": True,
        })
    track_specs.append({
        "key": "ppo",
        "short": "RealPPO",
        "label": "4: Real PPO 真机闭环 (蓝)",
        "group": 4,
        "rgba": [0.24, 0.62, 1.00, 0.88],
        "default_on": True,
    })

    xml_str = _build_multi_robot_xml(track_specs, side_by_side=args.side_by_side)
    model = mujoco.MjModel.from_xml_string(xml_str)
    data = mujoco.MjData(model)
    precomp_data = mujoco.MjData(model)

    for tr in track_specs:
        prefix = tr["key"] + "_"
        j_names = [
            f"{prefix}joint1", f"{prefix}joint2", f"{prefix}joint3",
            f"{prefix}joint4", f"{prefix}joint5",
            f"{prefix}gripper_left_joint", f"{prefix}gripper_right_joint",
        ]
        tr["qpos_adr"] = [
            model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]
            for n in j_names
        ]
        tr["ee_site_id"] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{prefix}ee_site")

    ep_cache: dict[int, dict] = {}

    def get_episode(idx: int) -> dict:
        if idx not in ep_cache:
            ep_cache[idx] = _load_episode_data(
                episodes[idx], track_specs, model, precomp_data, has_sim50_robot, has_sim0_robot
            )
        return ep_cache[idx]

    if args.headless_test:
        print(f"[headless-test] Discovered {n_eps} trajectories, {len(track_specs)} robots, nq={model.nq}")
        for idx in range(n_eps):
            ep = get_episode(idx)
            _print_episode_banner(idx, n_eps, ep)
        return

    cur_idx = args.start_idx % n_eps
    cur_ep = get_episode(cur_idx)

    state_lock = Lock()
    state = {
        "paused": False,
        "step": 0,
        "speed_idx": 2,  # 1.0x
        "speeds": [0.25, 0.5, 1.0, 2.0],
        "show_trails": True,
        "pending_traj_delta": 0,
        "cur_T": cur_ep["T"],
    }

    print("=" * 80)
    print(f" DOFBOT MuJoCo 多轨迹对比查看器 (共加载 {n_eps} 条轨迹 | 支持 PgUp/PgDn 切换)")
    print("=" * 80)
    for tr in track_specs:
        init_tag = "ON" if tr["default_on"] else "OFF (按数字键开启)"
        print(f"  [按键 {tr['group']}]  {tr['label']:36s} -> 初始 {init_tag}")
    print("-" * 80)
    print("  切换轨迹: [PgUp / B / ,] 上一条轨迹   | [PgDn / N / .] 下一条轨迹")
    print("  播放控制: [1/2/3/4] 独立开关对应轨迹  | [Space] 暂停/继续 | [Enter/Backspace] 重播")
    print("            [Left/Right] 单步微调       | [- / =] 调速      | [T] 开关末端轨迹线")
    print("=" * 80)
    _print_episode_banner(cur_idx, n_eps, cur_ep)

    def on_key(keycode: int) -> None:
        with state_lock:
            if keycode in (266, 66, 98, 44):  # PageUp, B, b, ','
                state["pending_traj_delta"] -= 1
            elif keycode in (267, 78, 110, 46):  # PageDown, N, n, '.'
                state["pending_traj_delta"] += 1
            elif keycode == 32:  # Space
                state["paused"] = not state["paused"]
            elif keycode in (257, 259):  # Enter / Backspace
                state["step"] = 0
            elif keycode == 263:  # Left arrow
                state["paused"] = True
                state["step"] = max(0, state["step"] - 1)
            elif keycode == 262:  # Right arrow
                state["paused"] = True
                state["step"] = min(state["cur_T"] - 1, state["step"] + 1)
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
        for tr in track_specs:
            viewer.opt.geomgroup[tr["group"]] = 1 if tr["default_on"] else 0

        last_advance = time.perf_counter()
        dt_base = 0.02
        last_hud_key = None

        while viewer.is_running():
            with state_lock:
                delta = state["pending_traj_delta"]
                state["pending_traj_delta"] = 0

            if delta != 0 and n_eps > 1:
                cur_idx = (cur_idx + delta) % n_eps
                cur_ep = get_episode(cur_idx)
                with state_lock:
                    state["step"] = 0
                    state["cur_T"] = cur_ep["T"]
                last_advance = time.perf_counter()
                _print_episode_banner(cur_idx, n_eps, cur_ep)

            now = time.perf_counter()
            with state_lock:
                paused = state["paused"]
                speed = state["speeds"][state["speed_idx"]]
                show_trails = state["show_trails"]
                if not paused and (now - last_advance) >= (dt_base / speed):
                    state["step"] = (state["step"] + 1) % cur_ep["T"]
                    last_advance = now
                k = min(state["step"], cur_ep["T"] - 1)

            with viewer.lock():
                for tr in track_specs:
                    key = tr["key"]
                    for i, adr in enumerate(tr["qpos_adr"]):
                        data.qpos[adr] = cur_ep["qpos_seqs"][key][k, i]
                mujoco.mj_forward(model, data)
                _draw_trails(viewer, track_specs, cur_ep, k, show_trails)
                vis_flags = tuple(bool(viewer.opt.geomgroup[tr["group"]]) for tr in track_specs)

            hud_key = (cur_idx, k, paused, speed, show_trails, vis_flags)
            if hud_key != last_hud_key and hasattr(viewer, "set_texts") and viewer.is_running():
                viewer.set_texts(
                    _build_hud_texts(cur_idx, n_eps, cur_ep, k, speed, paused, show_trails, track_specs, vis_flags)
                )
                last_hud_key = hud_key

            viewer.sync()
            time.sleep(0.008)


if __name__ == "__main__":
    main()

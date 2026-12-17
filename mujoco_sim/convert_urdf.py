#!/usr/bin/env python3
"""Convert assets/urdf/dofbot.urdf into an RL/trajectory-ready MuJoCo MJCF model.

Features:
- Exact kinematic fidelity for joint1..joint5 extracted via MuJoCo's native URDF compiler.
- Automatically splits `assets/meshes/link5.STL` into stationary palm (`link5_base.STL`)
  and two controllable parallel fingers (`gripper_left.STL`, `gripper_right.STL`) saved
  under `mujoco_sim/meshes/`, without modifying the original `assets/` directory.
- Symmetric controllable gripper: `gripper_left_joint` + `gripper_right_joint` coupled
  via `<equality>` and driven by a single `<position name="act_gripper">` tendon actuator
  (`ctrl` in [0.0, 0.030] m = half-opening; 0 = closed, 0.030 = 60 mm full opening).
- Simplified primitive collision geoms (ONLY `box` and `cylinder`) across all links for
  fast, tight collision checking during RL training and trajectory sampling.
- Explicit inertial parameters derived from the original STL meshes so modifying
  collision primitives never disturbs link mass/CoM/inertia.
"""

from __future__ import annotations

import argparse
import os
import struct
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_URDF = PROJECT_ROOT / "assets" / "urdf" / "dofbot.urdf"
DEFAULT_MESH_DIR = PROJECT_ROOT / "assets" / "meshes"
DEFAULT_GEN_MESH_DIR = Path(__file__).resolve().parent / "meshes"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "dofbot.xml"

# Finger inner-face X offset in original link5.STL (meters)
GRIPPER_STL_HALF_GAP = 0.0206

# Simplified primitive collision geometry per body (ONLY box & cylinder).
# Each entry is a list of XML attribute strings for `<geom class="collision" .../>`.
PRIMITIVE_COLLIDERS: dict[str, list[str]] = {
    "base_link": [
        # Flat base plate (covers Jetson/controller deck + front base)
        'name="base_plate_col" type="box" pos="0 -0.070 0.005" size="0.060 0.130 0.005"',
        # Central cylindrical servo turret (z: 0.010 ~ 0.080 m)
        'name="base_turret_col" type="cylinder" pos="0 0 0.045" size="0.040 0.035"',
        # Rear controller board / Jetson Nano keep-out box (z: 0.000 ~ 0.080 m, flush with turret height)
        'name="base_controller_col" type="box" pos="0 -0.120 0.040" size="0.060 0.080 0.040"',
    ],
    "link1": [
        # Shoulder rotary turret & U-bracket
        'name="link1_col" type="cylinder" pos="0 0 0.026" size="0.028 0.026"',
    ],
    "link2": [
        # Upper arm link
        'name="link2_col" type="box" pos="-0.040 -0.003 0" size="0.0535 0.015 0.021"',
    ],
    "link3": [
        # Forearm link
        'name="link3_col" type="box" pos="-0.040 -0.003 -0.0006" size="0.0535 0.015 0.021"',
    ],
    "link4": [
        # Wrist main body
        'name="link4_wrist_col" type="box" pos="-0.0315 -0.0025 -0.0005" size="0.0455 0.0175 0.019"',
        # Lower servo housing protrusion
        'name="link4_servo_col" type="box" pos="-0.060 0.024 -0.0005" size="0.015 0.009 0.0155"',
        # Vertical camera mounting plate
        'name="link4_cam_plate_col" type="box" pos="-0.0385 -0.050 -0.0005" size="0.005 0.030 0.0155"',
        # Forward-facing camera lens barrel (cylinder axis along local X)
        'name="link4_cam_lens_col" type="cylinder" pos="-0.0545 -0.0575 -0.0005" quat="0.707107 0 0.707107 0" size="0.0105 0.0115"',
    ],
    "link5": [
        # Stationary gripper palm & S6 servo block
        'name="link5_palm_col" type="box" pos="0 0.0045 0.0265" size="0.024 0.0155 0.0265"',
    ],
    "gripper_left": [
        # Left moving finger (full width enclosure, 1mm clearance from center at q=0)
        'name="gripper_left_col" type="box" pos="-0.0108 -0.0015 0.0635" size="0.0108 0.0035 0.024"',
    ],
    "gripper_right": [
        # Right moving finger (full width enclosure, 1mm clearance from center at q=0)
        'name="gripper_right_col" type="box" pos="0.0108 -0.0015 0.0635" size="0.0108 0.0035 0.024"',
    ],
}


def _fmt_vec(vals, precision: int = 6) -> str:
    return " ".join(f"{float(v):.{precision}g}" for v in vals)


def _read_binary_stl(path: Path) -> np.ndarray:
    with open(path, "rb") as f:
        f.read(80)
        n_tri = struct.unpack("<I", f.read(4))[0]
        raw = f.read(n_tri * 50)
    dtype = np.dtype(
        [
            ("normal", "<f4", 3),
            ("v0", "<f4", 3),
            ("v1", "<f4", 3),
            ("v2", "<f4", 3),
            ("attr", "<u2"),
        ]
    )
    return np.frombuffer(raw, dtype=dtype).copy()


def _write_binary_stl(path: Path, data: np.ndarray, header_text: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = header_text.encode("ascii", errors="ignore")[:80].ljust(80, b"\x00")
    with open(path, "wb") as f:
        f.write(header)
        f.write(struct.pack("<I", len(data)))
        f.write(data.tobytes())


def _split_link5_gripper_meshes(link5_stl: Path, out_dir: Path) -> None:
    """Split link5.STL connected components into palm + left/right fingers.

    - Left/right fingers are identified geometrically by their bounding boxes
      (extending to z > 0.080 m on the -X / +X sides).
    - The 4-bar linkage struts (which only fit the fixed baked angle in link5.STL)
      are excluded from the palm so the parallel-slide jaws look clean across the
      entire opening range.
    - Left/right finger vertices are shifted in X by +/- GRIPPER_STL_HALF_GAP so
      that q=0 corresponds to closed tips meeting cleanly at x=0.
    """
    data = _read_binary_stl(link5_stl)
    tris = np.stack([data["v0"], data["v1"], data["v2"]], axis=1)  # (N, 3, 3)

    # Connected components via quantized vertex welding (1e-5 m)
    q = np.round(tris * 1e5).astype(np.int64)
    uniq, inv = np.unique(q.reshape(-1, 3), axis=0, return_inverse=True)
    tri_vids = inv.reshape(-1, 3)

    parent = np.arange(len(uniq))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, c in tri_vids:
        ra, rb, rc = find(int(a)), find(int(b)), find(int(c))
        parent[rb] = ra
        parent[rc] = ra

    roots = np.array([find(int(v)) for v in tri_vids[:, 0]])
    uniq_roots = np.unique(roots)

    left_mask = np.zeros(len(data), dtype=bool)
    right_mask = np.zeros(len(data), dtype=bool)
    linkage_mask = np.zeros(len(data), dtype=bool)

    for r in uniq_roots:
        m = roots == r
        pts = tris[m].reshape(-1, 3)
        mn, mx = pts.min(axis=0), pts.max(axis=0)
        # Fingers reach z > 0.080 m and stay strictly on one side of X=0
        if mx[2] > 0.080 and mx[0] < -0.015:
            left_mask |= m
        elif mx[2] > 0.080 and mn[0] > 0.015:
            right_mask |= m
        # 4-bar linkage struts extend wide in X (|x| > 0.030) and lie in the thin Y linkage plane
        elif (mx[0] > 0.030 or mn[0] < -0.030) and mn[2] > 0.020:
            linkage_mask |= m

    if not left_mask.any() or not right_mask.any():
        raise RuntimeError("Failed to identify left/right gripper fingers in link5.STL")

    palm_mask = ~(left_mask | right_mask | linkage_mask)

    palm_data = data[palm_mask].copy()
    left_data = data[left_mask].copy()
    right_data = data[right_mask].copy()

    # Shift fingers so inner gripping tip sits at x=0 in each finger's local frame
    for field in ("v0", "v1", "v2"):
        left_data[field][:, 0] += GRIPPER_STL_HALF_GAP
        right_data[field][:, 0] -= GRIPPER_STL_HALF_GAP

    _write_binary_stl(out_dir / "link5_base.STL", palm_data, "DOFBOT link5 palm")
    _write_binary_stl(out_dir / "gripper_left.STL", left_data, "DOFBOT gripper left jaw")
    _write_binary_stl(out_dir / "gripper_right.STL", right_data, "DOFBOT gripper right jaw")


def _extract_urdf_metadata(urdf_path: Path) -> dict:
    """Parse visual colors, mesh filenames, and joint order from the URDF."""
    tree = ET.parse(urdf_path)
    root = tree.getroot()

    links = {}
    for link in root.findall("link"):
        name = link.attrib["name"]
        vis = link.find("visual")
        rgba = [0.7, 0.7, 0.7, 1.0]
        mesh_file = f"{name}.STL"
        if vis is not None:
            mesh_el = vis.find("geometry/mesh")
            if mesh_el is not None and "filename" in mesh_el.attrib:
                mesh_file = Path(mesh_el.attrib["filename"]).name
            color_el = vis.find("material/color")
            if color_el is not None and "rgba" in color_el.attrib:
                rgba = [float(x) for x in color_el.attrib["rgba"].split()]
        links[name] = {
            "mesh_file": mesh_file,
            "rgba": rgba,
        }

    joints = []
    for joint in root.findall("joint"):
        lim = joint.find("limit")
        axis_el = joint.find("axis")
        joints.append(
            {
                "name": joint.attrib["name"],
                "type": joint.attrib.get("type", "revolute"),
                "parent": joint.find("parent").attrib["link"],
                "child": joint.find("child").attrib["link"],
                "axis": [float(x) for x in axis_el.attrib["xyz"].split()]
                if axis_el is not None
                else [0.0, 0.0, 1.0],
                "lower": float(lim.attrib["lower"]) if lim is not None else -1.5708,
                "upper": float(lim.attrib["upper"]) if lim is not None else 1.5708,
                "effort": float(lim.attrib.get("effort", "30"))
                if lim is not None
                else 30.0,
                "velocity": float(lim.attrib.get("velocity", "1.0"))
                if lim is not None
                else 1.0,
            }
        )

    return {
        "robot_name": root.attrib.get("name", "dofbot"),
        "links": links,
        "joints": joints,
    }


def _probe_single_mesh_inertia(mesh_path: Path, density: float = 1000.0) -> dict:
    probe_xml = f"""
    <mujoco model="inertia_probe">
      <compiler angle="radian" meshdir="{mesh_path.parent}"/>
      <asset>
        <mesh name="part" content_type="model/stl" file="{mesh_path.name}"/>
      </asset>
      <worldbody>
        <body name="part">
          <geom type="mesh" mesh="part" density="{density}"/>
        </body>
      </worldbody>
    </mujoco>
    """
    m = mujoco.MjModel.from_xml_string(probe_xml)
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "part")
    return {
        "mass": float(m.body_mass[bid]),
        "ipos": m.body_ipos[bid].copy(),
        "iquat": m.body_iquat[bid].copy(),
        "inertia": m.body_inertia[bid].copy(),
    }


def _compile_urdf_for_kinematics_and_inertia(
    urdf_path: Path, mesh_dir: Path, gen_mesh_dir: Path, density: float = 1000.0
) -> tuple[mujoco.MjModel, dict[str, dict]]:
    """Compile the URDF via MuJoCo to extract exact quaternions and mesh inertia."""
    urdf_text = urdf_path.read_text(encoding="utf-8")
    compiler_block = (
        f'\n  <mujoco>\n'
        f'    <compiler meshdir="{mesh_dir}" balanceinertia="true" '
        f'discardvisual="false" strippath="true"/>\n'
        f'  </mujoco>\n'
    )
    open_end = urdf_text.find(">", urdf_text.find("<robot"))
    urdf_mod = urdf_text[: open_end + 1] + compiler_block + urdf_text[open_end + 1 :]

    with tempfile.TemporaryDirectory() as td:
        tmp_urdf = Path(td) / "temp_dofbot.urdf"
        tmp_urdf.write_text(urdf_mod, encoding="utf-8")
        model = mujoco.MjModel.from_xml_path(str(tmp_urdf))

    extra_inertias = {
        "base_link": _probe_single_mesh_inertia(mesh_dir / "base_link.STL", density),
        "link5_base": _probe_single_mesh_inertia(gen_mesh_dir / "link5_base.STL", density),
        "gripper_left": _probe_single_mesh_inertia(gen_mesh_dir / "gripper_left.STL", density),
        "gripper_right": _probe_single_mesh_inertia(gen_mesh_dir / "gripper_right.STL", density),
    }

    return model, extra_inertias


def build_mjcf(
    urdf_path: Path, mesh_dir: Path, gen_mesh_dir: Path, output_path: Path
) -> str:
    # Step 1: Split link5.STL into palm + left/right moving jaws
    _split_link5_gripper_meshes(mesh_dir / "link5.STL", gen_mesh_dir)

    meta = _extract_urdf_metadata(urdf_path)
    model, extra_inertias = _compile_urdf_for_kinematics_and_inertia(
        urdf_path, mesh_dir, gen_mesh_dir
    )

    rel_meshdir = os.path.relpath(mesh_dir, output_path.parent)
    rel_gen_dir = os.path.relpath(gen_mesh_dir, output_path.parent)
    links = meta["links"]
    joints = meta["joints"]

    joint_by_child = {j["child"]: j for j in joints}
    children_of: dict[str, list[str]] = {}
    for j in joints:
        children_of.setdefault(j["parent"], []).append(j["child"])

    def _inertial_tag(pad: str, info: dict) -> str:
        # Clamp tiny diagonal inertias to avoid numerical instability on small plastic jaws
        mass = max(float(info["mass"]), 0.008)
        inertia = np.maximum(np.asarray(info["inertia"], dtype=float), 1e-6)
        return (
            f'{pad}<inertial pos="{_fmt_vec(info["ipos"])}" '
            f'quat="{_fmt_vec(info["iquat"])}" '
            f'mass="{mass:.6g}" '
            f'diaginertia="{_fmt_vec(inertia)}"/>'
        )

    def body_xml(link_name: str, indent: int) -> list[str]:
        pad = "  " * indent
        lines: list[str] = []

        if link_name == "base_link":
            # Offset by +0.0005 m in Z because base_link.STL min Z is -0.0005 m
            lines.append(f'{pad}<body name="base_link" pos="0 0 0.0005">')
            lines.append(_inertial_tag(pad + "  ", extra_inertias["base_link"]))
            lines.append(
                f'{pad}  <site name="base_site" pos="0 0 0" size="0.005" '
                f'rgba="0.2 0.6 1 0.8" group="4"/>'
            )
        else:
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, link_name)
            pos = model.body_pos[bid]
            quat = model.body_quat[bid]

            quat_attr = (
                ""
                if np.allclose(quat, [1.0, 0.0, 0.0, 0.0], atol=1e-7)
                else f' quat="{_fmt_vec(quat)}"'
            )
            lines.append(f'{pad}<body name="{link_name}" pos="{_fmt_vec(pos)}"{quat_attr}>')

            if link_name == "link5":
                lines.append(_inertial_tag(pad + "  ", extra_inertias["link5_base"]))
            else:
                link_in = {
                    "mass": float(model.body_mass[bid]),
                    "ipos": model.body_ipos[bid],
                    "iquat": model.body_iquat[bid],
                    "inertia": model.body_inertia[bid],
                }
                lines.append(_inertial_tag(pad + "  ", link_in))

            j = joint_by_child[link_name]
            lines.append(
                f'{pad}  <joint name="{j["name"]}" class="dofbot_joint" '
                f'axis="{_fmt_vec(j["axis"])}" '
                f'range="{j["lower"]:.6g} {j["upper"]:.6g}"/>'
            )

        # Visual geom (group 2, non-colliding)
        vis_mesh = "link5_base" if link_name == "link5" else link_name
        lines.append(
            f'{pad}  <geom name="{link_name}_visual" class="visual" '
            f'mesh="{vis_mesh}" material="{link_name}_mat"/>'
        )
        if link_name == "link5":
            # Slim guide rail visually supporting the parallel sliding jaws across full stroke
            lines.append(
                f'{pad}  <geom name="link5_rail_visual" type="box" contype="0" conaffinity="0" '
                f'group="2" density="0" pos="0 -0.0015 0.044" size="0.042 0.0028 0.0035" '
                f'rgba="0.82 0.85 0.88 1"/>'
            )

        # Simplified primitive collision geoms (group 3, box & cylinder ONLY)
        for col_attrs in PRIMITIVE_COLLIDERS[link_name]:
            lines.append(f'{pad}  <geom class="collision" {col_attrs}/>')

        # Attach controllable parallel-jaw fingers + end-effector site on link5
        if link_name == "link5":
            lines.append(
                f'{pad}  <site name="ee_site" pos="0 0 0.0875" size="0.005" '
                f'rgba="1 0.2 0.2 0.9"/>'
            )

            # Left moving finger (slides along -X: q=0 closed, q=0.030 open)
            lines.append(f'{pad}  <body name="gripper_left" pos="-0.0005 0 0">')
            lines.append(_inertial_tag(pad + "    ", extra_inertias["gripper_left"]))
            lines.append(
                f'{pad}    <joint name="gripper_left_joint" class="gripper_joint" '
                f'axis="-1 0 0" range="0 0.03"/>'
            )
            lines.append(
                f'{pad}    <geom name="gripper_left_visual" class="visual" '
                f'mesh="gripper_left" material="gripper_mat"/>'
            )
            for col_attrs in PRIMITIVE_COLLIDERS["gripper_left"]:
                lines.append(f'{pad}    <geom class="collision" {col_attrs}/>')
            lines.append(f"{pad}  </body>")

            # Right moving finger (slides along +X: coupled to left finger via equality)
            lines.append(f'{pad}  <body name="gripper_right" pos="0.0005 0 0">')
            lines.append(_inertial_tag(pad + "    ", extra_inertias["gripper_right"]))
            lines.append(
                f'{pad}    <joint name="gripper_right_joint" class="gripper_joint" '
                f'axis="1 0 0" range="0 0.03"/>'
            )
            lines.append(
                f'{pad}    <geom name="gripper_right_visual" class="visual" '
                f'mesh="gripper_right" material="gripper_mat"/>'
            )
            for col_attrs in PRIMITIVE_COLLIDERS["gripper_right"]:
                lines.append(f'{pad}    <geom class="collision" {col_attrs}/>')
            lines.append(f"{pad}  </body>")

        for child in children_of.get(link_name, []):
            lines.extend(body_xml(child, indent + 1))

        lines.append(f"{pad}</body>")
        return lines

    # Build asset section
    asset_lines: list[str] = []
    for lname, linfo in links.items():
        asset_lines.append(
            f'    <material name="{lname}_mat" rgba="{_fmt_vec(linfo["rgba"], 4)}" '
            f'specular="0.35" shininess="0.3"/>'
        )
    asset_lines.append(
        '    <material name="gripper_mat" rgba="0.92 0.95 0.98 1" specular="0.35" shininess="0.3"/>'
    )
    asset_lines.append("")
    for lname, linfo in links.items():
        if lname == "link5":
            continue
        asset_lines.append(
            f'    <mesh name="{lname}" content_type="model/stl" file="{linfo["mesh_file"]}"/>'
        )
    # Split gripper meshes stored in mujoco_sim/meshes/
    gen_rel_from_meshdir = os.path.relpath(gen_mesh_dir, mesh_dir)
    for gname in ("link5_base", "gripper_left", "gripper_right"):
        asset_lines.append(
            f'    <mesh name="{gname}" content_type="model/stl" '
            f'file="{gen_rel_from_meshdir}/{gname}.STL"/>'
        )

    # Build actuator section (calibrated to 7.4V 15-20 kgf.cm bus servo datasheet:
    # rated >= 1.47 N.m, max stall >= 1.96 N.m, no-load speed <= 0.24 s / 60 deg = 4.36 rad/s)
    kp_map = {
        "joint1": 30.0,
        "joint2": 38.0,
        "joint3": 34.0,
        "joint4": 26.0,
        "joint5": 22.0,
    }
    kv_map = {
        "joint1": 0.6,
        "joint2": 0.8,
        "joint3": 0.7,
        "joint4": 0.5,
        "joint5": 0.4,
    }
    max_stall_torque = 1.96
    actuator_lines: list[str] = []
    for j in joints:
        jname = j["name"]
        kp = kp_map.get(jname, 26.0)
        kv = kv_map.get(jname, 0.5)
        eff = min(float(j["effort"]), max_stall_torque)
        actuator_lines.append(
            f'    <position name="act_{jname}" joint="{jname}" '
            f'kp="{kp:g}" kv="{kv:g}" '
            f'ctrlrange="{j["lower"]:.6g} {j["upper"]:.6g}" '
            f'forcerange="{-eff:g} {eff:g}"/>'
        )
    # Single symmetric gripper position actuator via fixed tendon (ctrl in [0, 0.030] m half-opening <-> 160..20 deg)
    actuator_lines.append(
        '    <position name="act_gripper" tendon="gripper_tendon" '
        'kp="80" kv="2.0" ctrlrange="0 0.03" forcerange="-20 20"/>'
    )

    # Build sensor section
    sensor_lines: list[str] = []
    for j in joints:
        jname = j["name"]
        sensor_lines.append(f'    <jointpos name="pos_{jname}" joint="{jname}"/>')
    sensor_lines.append('    <tendonpos name="pos_gripper" tendon="gripper_tendon"/>')
    for j in joints:
        jname = j["name"]
        sensor_lines.append(f'    <jointvel name="vel_{jname}" joint="{jname}"/>')
    sensor_lines.append('    <tendonvel name="vel_gripper" tendon="gripper_tendon"/>')
    sensor_lines.append('    <framepos name="ee_pos" objtype="site" objname="ee_site"/>')
    sensor_lines.append('    <framequat name="ee_quat" objtype="site" objname="ee_site"/>')

    # Adjacent link contact exclusions
    exclude_lines = [
        '    <exclude body1="world" body2="base_link"/>',
        '    <exclude body1="base_link" body2="link1"/>',
        '    <exclude body1="link1" body2="link2"/>',
        '    <exclude body1="link2" body2="link3"/>',
        '    <exclude body1="link3" body2="link4"/>',
        '    <exclude body1="link4" body2="link5"/>',
        '    <exclude body1="link5" body2="gripper_left"/>',
        '    <exclude body1="link5" body2="gripper_right"/>',
        '    <exclude body1="gripper_left" body2="gripper_right"/>',
    ]

    xml_parts = [
        '<?xml version="1.0" encoding="utf-8"?>',
        '<!--',
        '  Yahboom DOFBOT 5-DOF Arm + Controllable Parallel Gripper (S6) MuJoCo MJCF model',
        '  Auto-generated from assets/urdf/dofbot.urdf via mujoco_sim/convert_urdf.py',
        '',
        '  Geom groups (toggle with keys 0-5 in MuJoCo viewer):',
        '    group 2: High-detail visual meshes (contype=0, conaffinity=0)',
        '    group 3: Simplified primitive collision geoms (box & cylinder ONLY, fast for RL/training)',
        '',
        '  Control convention (6 actuators: act_joint1..act_joint5, act_gripper):',
        '    Arm joints (rad):  q_rad = (servo_deg - 90) * pi / 180',
        '    Gripper (meters):  ctrl in [0.0, 0.030] m half-gap (0=closed, 0.030=60mm open)',
        '                       mapping to S6 servo [160..20 deg]: S6 = 160 - 140 * (ctrl / 0.030)',
        '-->',
        '<mujoco model="dofbot">',
        f'  <compiler angle="radian" meshdir="{rel_meshdir}" autolimits="true"/>',
        '',
        '  <option integrator="implicitfast" timestep="0.002" gravity="0 0 -9.81"/>',
        '',
        '  <default>',
        '    <default class="dofbot_joint">',
        '      <joint type="hinge" damping="0.41" armature="0.010" frictionloss="0.04"/>',
        '    </default>',
        '    <default class="gripper_joint">',
        '      <joint type="slide" damping="0.8" armature="0.004" frictionloss="0.02"/>',
        '    </default>',
        '    <default class="visual">',
        '      <geom type="mesh" contype="0" conaffinity="0" group="2" density="0"/>',
        '    </default>',
        '    <default class="collision">',
        '      <geom contype="1" conaffinity="1" group="3" density="0" '
        'rgba="1.0 0.45 0.1 0.45" solimp="0.9 0.95 0.001" solref="0.02 1"/>',
        '    </default>',
        '  </default>',
        '',
        '  <asset>',
        *asset_lines,
        '  </asset>',
        '',
        '  <worldbody>',
        *body_xml("base_link", indent=2),
        '  </worldbody>',
        '',
        '  <contact>',
        *exclude_lines,
        '  </contact>',
        '',
        '  <tendon>',
        '    <!-- Average opening of left & right jaws (0.0 = closed, 0.030 = 60mm full open) -->',
        '    <fixed name="gripper_tendon">',
        '      <joint joint="gripper_left_joint" coef="0.5"/>',
        '      <joint joint="gripper_right_joint" coef="0.5"/>',
        '    </fixed>',
        '  </tendon>',
        '',
        '  <equality>',
        '    <!-- Enforce symmetric opening/closing of both gripper jaws -->',
        '    <joint joint1="gripper_left_joint" joint2="gripper_right_joint" '
        'solimp="0.95 0.99 0.001" solref="0.005 1"/>',
        '  </equality>',
        '',
        '  <actuator>',
        *actuator_lines,
        '  </actuator>',
        '',
        '  <sensor>',
        *sensor_lines,
        '  </sensor>',
        '',
        '  <keyframe>',
        '    <!-- home: all arm joints at 0 rad (90 deg), gripper half-open (0.020 m -> 40mm gap) -->',
        '    <key name="home" qpos="0 0 0 0 0 0.02 0.02" ctrl="0 0 0 0 0 0.02"/>',
        '    <!-- ready: folded standby pose [90,135,20,25,90] deg + gripper open 0.022 m -->',
        '    <key name="ready" qpos="0 0.785398 -1.22173 -1.13446 0 0.022 0.022" '
        'ctrl="0 0.785398 -1.22173 -1.13446 0 0.022"/>',
        '  </keyframe>',
        '</mujoco>',
        '',
    ]

    xml_str = "\n".join(xml_parts)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(xml_str, encoding="utf-8")
    return xml_str


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert DOFBOT URDF to MuJoCo MJCF")
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    parser.add_argument("--mesh-dir", type=Path, default=DEFAULT_MESH_DIR)
    parser.add_argument("--gen-mesh-dir", type=Path, default=DEFAULT_GEN_MESH_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    build_mjcf(args.urdf, args.mesh_dir, args.gen_mesh_dir, args.output)
    print(f"[convert_urdf] Generated MJCF: {args.output}")
    print(f"[convert_urdf] Generated split gripper meshes in: {args.gen_mesh_dir}")

    m = mujoco.MjModel.from_xml_path(str(args.output))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    col_types = []
    for gid in range(m.ngeom):
        if m.geom_contype[gid] > 0:
            tname = mujoco.mjtGeom(m.geom_type[gid]).name
            col_types.append(f"{mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gid)}({tname})")
    print(
        f"[convert_urdf] Verified load OK: nbody={m.nbody}, njnt={m.njnt}, "
        f"nu={m.nu}, nsensor={m.nsensor}, ncon(home)={d.ncon}"
    )
    print(f"[convert_urdf] Primitive colliders ({len(col_types)}): {', '.join(col_types)}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Build the self-contained offline 3D Web Dashboard for the DOFBOT trajectory dataset.

Generates (inside `mujoco_sim/dataset/`):
  - viewer_meshes.js : Compact quantized CAD meshes + exact MJCF kinematics & 12 primitive
                       colliders parsed directly from `mujoco_sim/dofbot.xml`.
  - viewer_data.js   : 200-trajectory curves + end-effector 3D paths (25 Hz, smoothly
                       interpolated to 60 FPS in browser).
  - viewer.html      : Zero-dependency offline web app featuring:
                         * Real-time 3D WebGL DOFBOT arm + controllable 2-jaw gripper
                         * Synced playhead across 3D viewport & all 4 telemetry charts
                         * Click/drag any chart to scrub the 3D robot pose live
                         * Toggle simplified box/cylinder colliders, ghost reference arm,
                           3D EE path, camera presets, playback speed, & auto-advance
                       Works BOTH via direct `file://` open (zero server) AND local HTTP!
"""

from __future__ import annotations

import argparse
import base64
import json
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


SIM_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SIM_DIR.parent
DEFAULT_MJCF = SIM_DIR / "dofbot.xml"
DEFAULT_DATASET = SIM_DIR / "dataset"


def _read_binary_stl(path: Path) -> np.ndarray:
    with open(path, "rb") as f:
        f.read(80)
        n = struct.unpack("<I", f.read(4))[0]
        raw = f.read(n * 50)
    dt = np.dtype(
        [
            ("normal", "<f4", 3),
            ("v0", "<f4", 3),
            ("v1", "<f4", 3),
            ("v2", "<f4", 3),
            ("attr", "<u2"),
        ]
    )
    d = np.frombuffer(raw, dtype=dt)
    return np.stack([d["v0"], d["v1"], d["v2"]], axis=1).astype(np.float32)  # (N, 3, 3)


def _pack_mesh(stl_path: Path, grid_m: float | None = 0.0014) -> dict:
    """Cluster-decimate & quantize an STL into compact base64 Int16 verts + Uint16 indices."""
    tris = _read_binary_stl(stl_path)  # (N, 3, 3)
    if grid_m is not None and len(tris) > 2500:
        cell = np.round(tris / grid_m).astype(np.int32)
        keep = (
            np.any(cell[:, 0] != cell[:, 1], axis=1)
            & np.any(cell[:, 1] != cell[:, 2], axis=1)
            & np.any(cell[:, 0] != cell[:, 2], axis=1)
        )
        tris = tris[keep]
        cell = cell[keep]
        # Map each occupied cell to a unique vertex id and compute averaged vertex pos
        flat_cells = cell.reshape(-1, 3)
        uniq_cells, inv = np.unique(flat_cells, axis=0, return_inverse=True)
        flat_pts = tris.reshape(-1, 3)
        n_v = len(uniq_cells)
        v_sum = np.zeros((n_v, 3), dtype=np.float64)
        v_cnt = np.zeros(n_v, dtype=np.int64)
        np.add.at(v_sum, inv, flat_pts)
        np.add.at(v_cnt, inv, 1)
        verts = (v_sum / v_cnt[:, None]).astype(np.float32)
        idx = inv.reshape(-1, 3)
        # Deduplicate identical triangles
        _, uidx = np.unique(idx, axis=0, return_index=True)
        idx = idx[np.sort(uidx)]
    else:
        flat_pts = tris.reshape(-1, 3)
        q = np.round(flat_pts * 1e5).astype(np.int64)
        _, first_i, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
        verts = flat_pts[first_i].astype(np.float32)
        idx = inv.reshape(-1, 3)

    # Ensure Uint16 compatibility (< 65535 vertices)
    if len(verts) >= 65535:
        return _pack_mesh(stl_path, grid_m=(grid_m or 0.0014) * 1.4)

    # Quantize vertices to Int16 within bounding box for tiny size (~0.004mm precision!)
    vmin = verts.min(axis=0).astype(np.float64)
    vmax = verts.max(axis=0).astype(np.float64)
    span = np.maximum(vmax - vmin, 1e-6)
    v_norm = (verts.astype(np.float64) - vmin[None, :]) / span[None, :]
    v_u16 = np.clip(np.round(v_norm * 65535.0), 0, 65535).astype("<u2")
    idx_u16 = idx.astype("<u2")

    return {
        "nv": int(len(verts)),
        "nt": int(len(idx)),
        "min": [round(float(x), 6) for x in vmin],
        "span": [round(float(x), 6) for x in span],
        "v_b64": base64.b64encode(v_u16.tobytes()).decode("ascii"),
        "i_b64": base64.b64encode(idx_u16.tobytes()).decode("ascii"),
    }


def _parse_mjcf_scene_spec(mjcf_path: Path) -> dict:
    """Parse exact body hierarchy, transforms, materials, and primitive colliders from dofbot.xml."""
    tree = ET.parse(mjcf_path)
    root = tree.getroot()

    compiler = root.find("compiler")
    meshdir = (mjcf_path.parent / compiler.attrib.get("meshdir", ".")).resolve()

    materials: dict[str, list[float]] = {}
    mesh_files: dict[str, Path] = {}
    asset = root.find("asset")
    if asset is not None:
        for mat in asset.findall("material"):
            if "rgba" in mat.attrib:
                materials[mat.attrib["name"]] = [float(x) for x in mat.attrib["rgba"].split()]
        for mesh in asset.findall("mesh"):
            mesh_files[mesh.attrib["name"]] = (meshdir / mesh.attrib["file"]).resolve()

    def parse_vec(s: str | None, default: list[float]) -> list[float]:
        return [float(x) for x in s.split()] if s else list(default)

    bodies: list[dict] = []

    def walk(body_el: ET.Element, parent_name: str | None) -> None:
        bname = body_el.attrib["name"]
        pos = parse_vec(body_el.attrib.get("pos"), [0.0, 0.0, 0.0])
        quat = parse_vec(body_el.attrib.get("quat"), [1.0, 0.0, 0.0, 0.0])

        j_el = body_el.find("joint")
        joint = None
        if j_el is not None:
            jcls = j_el.attrib.get("class", "")
            jtype = "slide" if "gripper" in jcls or j_el.attrib.get("type") == "slide" else "hinge"
            joint = {
                "name": j_el.attrib["name"],
                "type": jtype,
                "axis": parse_vec(j_el.attrib.get("axis"), [0.0, 0.0, 1.0]),
            }

        visuals = []
        colliders = []
        for g in body_el.findall("geom"):
            cls = g.attrib.get("class", "")
            gtype = g.attrib.get("type", "mesh" if cls == "visual" else "sphere")
            gpos = parse_vec(g.attrib.get("pos"), [0.0, 0.0, 0.0])
            gquat = parse_vec(g.attrib.get("quat"), [1.0, 0.0, 0.0, 0.0])
            rgba = parse_vec(g.attrib.get("rgba"), materials.get(g.attrib.get("material", ""), [0.8, 0.8, 0.8, 1.0]))
            if cls == "collision":
                colliders.append(
                    {
                        "name": g.attrib.get("name", ""),
                        "type": gtype,
                        "pos": gpos,
                        "quat": gquat,
                        "size": parse_vec(g.attrib.get("size"), [0.01, 0.01, 0.01]),
                    }
                )
            else:
                entry = {
                    "name": g.attrib.get("name", ""),
                    "type": gtype,
                    "pos": gpos,
                    "quat": gquat,
                    "rgba": rgba,
                }
                if gtype == "mesh":
                    entry["mesh"] = g.attrib["mesh"]
                else:
                    entry["size"] = parse_vec(g.attrib.get("size"), [0.01, 0.01, 0.01])
                visuals.append(entry)

        sites = []
        for s in body_el.findall("site"):
            sites.append(
                {
                    "name": s.attrib.get("name", ""),
                    "pos": parse_vec(s.attrib.get("pos"), [0.0, 0.0, 0.0]),
                    "size": parse_vec(s.attrib.get("size"), [0.005])[0],
                    "rgba": parse_vec(s.attrib.get("rgba"), [1.0, 0.2, 0.2, 0.9]),
                }
            )

        bodies.append(
            {
                "name": bname,
                "parent": parent_name,
                "pos": pos,
                "quat": quat,
                "joint": joint,
                "visuals": visuals,
                "colliders": colliders,
                "sites": sites,
            }
        )
        for child in body_el.findall("body"):
            walk(child, bname)

    wb = root.find("worldbody")
    for b in wb.findall("body"):
        walk(b, None)

    return {"bodies": bodies, "mesh_files": mesh_files}


def build_viewer_meshes_js(mjcf_path: Path, out_dir: Path) -> Path:
    spec = _parse_mjcf_scene_spec(mjcf_path)
    packed_meshes: dict[str, dict] = {}
    for mname, mpath in spec["mesh_files"].items():
        # Keep small gripper finger meshes at full resolution; lightly cluster large CAD links
        grid = None if "gripper_" in mname else 0.0014
        packed_meshes[mname] = _pack_mesh(mpath, grid_m=grid)

    payload = {
        "bodies": spec["bodies"],
        "meshes": packed_meshes,
    }
    out_path = out_dir / "viewer_meshes.js"
    out_path.write_text(
        "window.DOFBOT_WEB_MODEL = " + json.dumps(payload, separators=(",", ":")) + ";\n",
        encoding="utf-8",
    )
    return out_path


def build_viewer_data_js(dataset_dir: Path) -> Path:
    manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    arrs = dict(np.load(dataset_dir / "all_trajectories.npz"))

    # 25 Hz (151 samples over 6.0s) for compact offline load + smooth 60 FPS interpolation
    sl = slice(None, None, 2)
    t_sub = [round(float(x), 3) for x in arrs["t"][sl]]

    trajs = []
    for item in manifest["trajectories"]:
        i = item["id"]
        trajs.append(
            {
                "id": i,
                "category": item["category"],
                "subcategory": item["subcategory"],
                "speed_tier": item["speed_tier"],
                "active_joints": item["active_joints"],
                "description": item["description"],
                "min_clearance_mm": round(float(item["min_clearance_mm"]), 2),
                "max_track_err_deg": round(float(item["max_track_err_deg"]), 2),
                "max_arm_vel_rads": round(float(item["max_arm_vel_rads"]), 2),
                "q_des": [[round(float(x), 4) for x in arrs["q_des"][i, sl, j]] for j in range(6)],
                "q_sim": [[round(float(x), 4) for x in arrs["q_sim"][i, sl, j]] for j in range(6)],
                "qd_des": [[round(float(x), 3) for x in arrs["qd_des"][i, sl, j]] for j in range(6)],
                "qd_sim": [[round(float(x), 3) for x in arrs["qd_sim"][i, sl, j]] for j in range(6)],
                "tau_sim": [[round(float(x), 3) for x in arrs["tau_sim"][i, sl, j]] for j in range(6)],
                "ee_des": [[round(float(x), 4) for x in arrs["ee_pos_des"][i, sl, c]] for c in range(3)],
                "ee_sim": [[round(float(x), 4) for x in arrs["ee_pos_sim"][i, sl, c]] for c in range(3)],
                "clr_des_mm": [round(float(x) * 1000.0, 2) for x in arrs["min_clearance_des"][i, sl]],
                "clr_sim_mm": [round(float(x) * 1000.0, 2) for x in arrs["min_clearance_sim"][i, sl]],
            }
        )

    payload = {
        "meta": {
            "num_trajectories": manifest["num_trajectories"],
            "dt": manifest["dt"],
            "sample_rate_hz": manifest["sample_rate_hz"],
            "duration_s": manifest["duration_s"],
            "num_steps": manifest["num_steps"],
            "t": t_sub,
            "joint_names": manifest["joint_names"],
            "joint_units": manifest["joint_units"],
            "category_counts": manifest["category_counts"],
            "root_joint_participation": manifest["root_joint_participation"],
            "min_clearance_mm_global": manifest["min_clearance_mm_global"],
            "max_arm_vel_limit_rads": manifest.get("max_arm_vel_limit_rads", 4.0),
            "max_arm_vel_global_rads": manifest.get("max_arm_vel_global_rads", 4.0),
        },
        "trajectories": trajs,
    }
    out_path = dataset_dir / "viewer_data.js"
    out_path.write_text(
        "window.DOFBOT_TRAJ_DATASET = " + json.dumps(payload, separators=(",", ":")) + ";\n",
        encoding="utf-8",
    )
    return out_path


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>DOFBOT 离线 3D 轨迹工作台 (200 条无碰撞数据集)</title>
  <style>
    :root {
      --bg: #0b1120; --panel: #131c31; --panel2: #0a101d; --border: #26344d;
      --text: #e2e8f0; --muted: #94a3b8; --accent: #38bdf8; --ok: #22c55e;
      --warn: #f59e0b; --danger: #ef4444;
    }
    * { box-sizing: border-box; }
    html, body { height: 100%; margin: 0; overflow: hidden; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "PingFang SC", "Microsoft YaHei", sans-serif;
      background: var(--bg); color: var(--text); display: flex; flex-direction: column;
    }
    header {
      padding: 9px 16px; background: var(--panel); border-bottom: 1px solid var(--border);
      display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap;
      flex-shrink: 0;
    }
    header h1 { margin: 0; font-size: 15px; font-weight: 600; display: flex; align-items: center; gap: 8px; }
    .badge {
      font-size: 11px; padding: 2px 7px; border-radius: 999px;
      background: #0ea5e922; border: 1px solid #38bdf866; color: #7dd3fc; font-weight: 500;
    }
    .stats { display: flex; gap: 8px; flex-wrap: wrap; font-size: 12px; }
    .pill {
      background: var(--panel2); border: 1px solid var(--border); border-radius: 999px;
      padding: 3px 10px; color: var(--text);
    }
    .pill b { color: var(--accent); }
    .pill.ok b { color: var(--ok); }

    .workspace {
      flex: 1; display: grid; grid-template-columns: 330px minmax(420px, 1.05fr) minmax(420px, 1fr);
      min-height: 0;
    }

    /* Left sidebar: 200 trajectory list */
    .sidebar {
      border-right: 1px solid var(--border); display: flex; flex-direction: column; min-height: 0;
      background: var(--panel2);
    }
    .filters {
      padding: 8px; border-bottom: 1px solid var(--border); display: grid;
      grid-template-columns: 1fr 1fr; gap: 6px;
    }
    .filters input, .filters select {
      background: var(--panel); color: var(--text); border: 1px solid var(--border);
      border-radius: 6px; padding: 6px 8px; font-size: 12px; width: 100%; outline: none;
    }
    .filters input:focus, .filters select:focus { border-color: var(--accent); }
    .filters input { grid-column: 1 / -1; }
    .list-count {
      padding: 4px 10px; font-size: 11px; color: var(--muted); border-bottom: 1px solid #1b273d;
      display: flex; justify-content: space-between;
    }
    .list-wrap { flex: 1; overflow-y: auto; }
    table { width: 100%; border-collapse: collapse; font-size: 12px; }
    th, td { padding: 6px 7px; border-bottom: 1px solid #182235; text-align: left; }
    th { position: sticky; top: 0; background: var(--panel); color: var(--muted); font-weight: 600; z-index: 2; }
    tbody tr { cursor: pointer; transition: background 0.1s; }
    tbody tr:hover { background: #1e293b88; }
    tbody tr.active { background: #0284c744; }
    .tag {
      display: inline-block; padding: 1px 5px; border-radius: 4px; font-size: 10.5px;
      background: #1a253c; border: 1px solid #2d3e5e; color: #cbd5e1; white-space: nowrap;
    }

    /* Center column: 3D MuJoCo-exact WebGL Viewport + Playback Bar */
    .stage-col {
      border-right: 1px solid var(--border); display: flex; flex-direction: column; min-height: 0;
      background: #090f1c;
    }
    .stage-header {
      padding: 8px 12px; background: var(--panel); border-bottom: 1px solid var(--border);
      display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap;
    }
    .stage-title { font-size: 13.5px; font-weight: 600; }
    .stage-sub { font-size: 11.5px; color: var(--muted); margin-top: 2px; }
    .viewport-wrap { position: relative; flex: 1; min-height: 260px; overflow: hidden; }
    #glCanvas { width: 100%; height: 100%; display: block; cursor: grab; }
    #glCanvas:active { cursor: grabbing; }

    .hud-top-left {
      position: absolute; top: 10px; left: 10px; pointer-events: none;
      background: #0b1120cc; backdrop-filter: blur(6px); border: 1px solid #334155aa;
      border-radius: 8px; padding: 8px 10px; font-size: 11.5px; line-height: 1.55;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace; min-width: 215px;
    }
    .hud-row { display: flex; justify-content: space-between; gap: 12px; }
    .hud-k { color: var(--muted); }
    .hud-v { color: #f8fafc; font-weight: 600; }
    .hud-v.ok { color: var(--ok); }
    .hud-top-right {
      position: absolute; top: 10px; right: 10px; display: flex; flex-direction: column; gap: 5px;
    }
    .view-group {
      display: flex; gap: 4px; background: #0b1120cc; border: 1px solid #334155aa;
      border-radius: 7px; padding: 4px;
    }
    .hud-bottom-hint {
      position: absolute; bottom: 8px; left: 10px; pointer-events: none;
      font-size: 11px; color: #94a3b8cc; background: #0b112099; padding: 2px 7px; border-radius: 4px;
    }

    .controls-bar {
      padding: 10px 12px; background: var(--panel); border-top: 1px solid var(--border);
      display: flex; flex-direction: column; gap: 8px;
    }
    .scrubber-row { display: flex; align-items: center; gap: 10px; }
    .scrubber-row input[type=range] { flex: 1; accent-color: var(--accent); cursor: pointer; }
    .time-readout {
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px;
      color: var(--accent); min-width: 92px; text-align: right;
    }
    .btn-row { display: flex; align-items: center; justify-content: space-between; gap: 6px; flex-wrap: wrap; }
    .btn-group { display: flex; align-items: center; gap: 5px; flex-wrap: wrap; }

    button, select.ctrl-sel {
      background: #1e293b; color: var(--text); border: 1px solid var(--border);
      border-radius: 6px; padding: 5px 9px; font-size: 12px; cursor: pointer;
    }
    button:hover { background: #293852; border-color: #475569; }
    button.primary { background: #0284c7; border-color: #0ea5e9; color: #fff; font-weight: 600; }
    button.primary:hover { background: #0369a1; }
    button.toggle.on { background: #0ea5e933; border-color: var(--accent); color: #7dd3fc; }
    button.mini { padding: 3px 7px; font-size: 11px; }

    /* Right column: 4 synchronized charts */
    .charts-col {
      padding: 10px 12px; overflow-y: auto; display: flex; flex-direction: column; gap: 9px;
      background: var(--bg);
    }
    .chart-toolbar {
      display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 6px;
      font-size: 12px; color: var(--muted);
    }
    .card {
      background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px;
    }
    .card h3 {
      margin: 0 0 5px 0; font-size: 12px; color: #cbd5e1;
      display: flex; justify-content: space-between; align-items: center;
    }
    .card canvas {
      width: 100%; height: 158px; display: block; background: var(--panel2);
      border-radius: 5px; cursor: ew-resize;
    }
    .legend { display: flex; gap: 9px; flex-wrap: wrap; font-size: 11px; margin-top: 5px; color: var(--muted); }
    .dot { display: inline-block; width: 10px; height: 3px; vertical-align: middle; margin-right: 4px; }

    @media (max-width: 1280px) {
      .workspace { grid-template-columns: 280px 1fr 1fr; }
    }
    @media (max-width: 980px) {
      html, body { overflow: auto; }
      .workspace { grid-template-columns: 1fr; }
      .sidebar { height: 260px; }
      .viewport-wrap { height: 420px; }
    }
  </style>
</head>
<body>
<header>
  <h1>DOFBOT 离线 3D 轨迹工作台 <span class="badge">纯离线 WebGL · MJCF 精确运动学</span></h1>
  <div class="stats" id="globalStats"></div>
</header>

<div class="workspace">
  <!-- LEFT: 200 Trajectory Browser -->
  <aside class="sidebar">
    <div class="filters">
      <input id="searchInput" type="text" placeholder="搜索 ID / 描述 / 子类 (如 042, chirp, sharp)..." />
      <select id="catFilter"><option value="">全部类别 (200)</option></select>
      <select id="jointFilter">
        <option value="">全部关节</option>
        <option value="joint1">joint1 (底座根部)</option>
        <option value="joint2">joint2 (肩部根部)</option>
        <option value="joint3">joint3 (肘部根部)</option>
        <option value="joint4">joint4 (腕部俯仰)</option>
        <option value="joint5">joint5 (腕部滚转)</option>
        <option value="gripper">gripper (夹爪)</option>
      </select>
    </div>
    <div class="list-count">
      <span id="filterCount">显示 200 / 200</span>
      <span>↑/↓ 切换轨迹 · Space 播放/暂停</span>
    </div>
    <div class="list-wrap">
      <table>
        <thead><tr><th>ID</th><th>类别</th><th>活动关节</th><th>间隙</th></tr></thead>
        <tbody id="trajTable"></tbody>
      </table>
    </div>
  </aside>

  <!-- CENTER: Embedded 3D Robot Pose & Motion Viewer -->
  <section class="stage-col">
    <div class="stage-header">
      <div>
        <div class="stage-title" id="trajTitle">加载中...</div>
        <div class="stage-sub" id="trajMeta"></div>
      </div>
      <div class="btn-group">
        <button class="mini" id="prevBtn">← 上一条</button>
        <button class="mini" id="nextBtn">下一条 →</button>
      </div>
    </div>

    <div class="viewport-wrap">
      <canvas id="glCanvas"></canvas>

      <div class="hud-top-left" id="liveHud"></div>

      <div class="hud-top-right">
        <div class="view-group">
          <button class="mini" data-view="overview">透视</button>
          <button class="mini" data-view="front">正视</button>
          <button class="mini" data-view="side">侧视</button>
          <button class="mini" data-view="top">俯视</button>
        </div>
        <div class="view-group">
          <button class="mini toggle on" id="btnShowPath" title="显示末端 3D 轨迹">3D轨迹</button>
          <button class="mini toggle" id="btnShowCol" title="显示简化长方体/圆柱碰撞体">碰撞体</button>
          <button class="mini toggle" id="btnShowGhost" title="叠加半透明参考目标姿态 q_des">目标幽灵</button>
        </div>
      </div>

      <div class="hud-bottom-hint">左键旋转 · 右键/Shift平移 · 滚轮缩放 · 点击右侧任意曲线可实时定位机械臂姿态</div>
    </div>

    <div class="controls-bar">
      <div class="scrubber-row">
        <button class="primary" id="playBtn" style="min-width:74px;">⏸ 暂停</button>
        <button id="replayBtn" title="从头播放 (R)">↺</button>
        <input id="timeSlider" type="range" min="0" max="6" step="0.01" value="0" />
        <span class="time-readout" id="timeReadout">0.00 / 6.00 s</span>
      </div>
      <div class="btn-row">
        <div class="btn-group">
          <select class="ctrl-sel" id="poseSourceSel" title="3D 机械臂驱动数据源">
            <option value="sim">3D 驱动: MuJoCo 实测 (q_sim)</option>
            <option value="des">3D 驱动: 参考目标 (q_des)</option>
          </select>
          <select class="ctrl-sel" id="speedSel" title="播放倍速">
            <option value="0.25">0.25x 慢放</option>
            <option value="0.5">0.5x</option>
            <option value="1" selected>1.0x 原速</option>
            <option value="2">2.0x 快进</option>
          </select>
          <button class="toggle" id="autoNextBtn" title="播放完自动切换到下一条轨迹">自动连播</button>
        </div>
        <div class="btn-group">
          <button id="copyCmdBtn" title="复制本地 3D MuJoCo 播放命令">复制 MuJoCo 命令</button>
        </div>
      </div>
    </div>
  </section>

  <!-- RIGHT: 4 Synchronized Telemetry Charts -->
  <section class="charts-col">
    <div class="chart-toolbar">
      <span>拖动或点击下方任意图表，可实时拖动 3D 机械臂时间轴</span>
      <button class="mini" id="unitBtn">单位: 度 (°)</button>
    </div>

    <div class="card">
      <h3><span>关节位置：参考 q_des (实线) vs 实测 q_sim (虚线)</span><span id="posUnitLabel"></span></h3>
      <canvas id="posCanvas" width="600" height="175"></canvas>
      <div class="legend" id="jointLegend"></div>
    </div>

    <div class="card">
      <h3><span>关节速度：qd_des (实线) vs qd_sim (虚线)</span><span style="color:var(--ok)">上限 ±4.0 rad/s (夹爪×25)</span></h3>
      <canvas id="velCanvas" width="600" height="175"></canvas>
    </div>

    <div class="card">
      <h3><span>MuJoCo 执行器输出力矩 tau_sim</span><span>N·m / N</span></h3>
      <canvas id="tauCanvas" width="600" height="175"></canvas>
    </div>

    <div class="card">
      <h3><span>实时安全避碰间隙 min_clearance (mm)</span><span style="color:var(--ok)">严格 &gt; 3.0 mm</span></h3>
      <canvas id="clrCanvas" width="600" height="165"></canvas>
      <div class="legend">
        <span><i class="dot" style="background:#22c55e"></i>实测最小间隙 (mm)</span>
        <span><i class="dot" style="background:#38bdf8"></i>参考最小间隙 (mm)</span>
        <span><i class="dot" style="background:#ef4444"></i>3mm 安全红线</span>
      </div>
    </div>
  </section>
</div>

<script src="viewer_meshes.js"></script>
<script src="viewer_data.js"></script>
<script>
"use strict";

const DS = window.DOFBOT_TRAJ_DATASET;
const MODEL = window.DOFBOT_WEB_MODEL;
const COLORS = ["#38bdf8", "#22c55e", "#f59e0b", "#a78bfa", "#f43f5e", "#e2e8f0"];
const JNAMES = DS.meta.joint_names;
const DURATION = DS.meta.duration_s;

// =========================================================================
// 1. Minimal Column-Major 4x4 Matrix & Quaternion Math (Z-up right-handed)
// =========================================================================
function m4Id() {
  const m = new Float32Array(16); m[0] = m[5] = m[10] = m[15] = 1; return m;
}
function m4Mul(a, b) {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    const b0 = b[c*4], b1 = b[c*4+1], b2 = b[c*4+2], b3 = b[c*4+3];
    o[c*4]   = a[0]*b0 + a[4]*b1 + a[8]*b2  + a[12]*b3;
    o[c*4+1] = a[1]*b0 + a[5]*b1 + a[9]*b2  + a[13]*b3;
    o[c*4+2] = a[2]*b0 + a[6]*b1 + a[10]*b2 + a[14]*b3;
    o[c*4+3] = a[3]*b0 + a[7]*b1 + a[11]*b2 + a[15]*b3;
  }
  return o;
}
function m4FromPosQuat(pos, quat) {
  const [w, x, y, z] = quat;
  const m = m4Id();
  m[0] = 1 - 2*(y*y + z*z); m[4] = 2*(x*y - z*w);     m[8]  = 2*(x*z + y*w);     m[12] = pos[0];
  m[1] = 2*(x*y + z*w);     m[5] = 1 - 2*(x*x + z*z); m[9]  = 2*(y*z - x*w);     m[13] = pos[1];
  m[2] = 2*(x*z - y*w);     m[6] = 2*(y*z + x*w);     m[10] = 1 - 2*(x*x + y*y); m[14] = pos[2];
  return m;
}
function m4AxisAngle(axis, rad) {
  const l = Math.hypot(axis[0], axis[1], axis[2]) || 1;
  const x = axis[0]/l, y = axis[1]/l, z = axis[2]/l;
  const c = Math.cos(rad), s = Math.sin(rad), t = 1 - c;
  const m = m4Id();
  m[0] = t*x*x + c;   m[4] = t*x*y - s*z; m[8]  = t*x*z + s*y;
  m[1] = t*x*y + s*z; m[5] = t*y*y + c;   m[9]  = t*y*z - s*x;
  m[2] = t*x*z - s*y; m[6] = t*y*z + s*x; m[10] = t*z*z + c;
  return m;
}
function m4Translate(x, y, z) { const m = m4Id(); m[12]=x; m[13]=y; m[14]=z; return m; }
function m4Scale(sx, sy, sz) { const m = m4Id(); m[0]=sx; m[5]=sy; m[10]=sz; return m; }
function m3FromM4(m) {
  return new Float32Array([m[0],m[1],m[2], m[4],m[5],m[6], m[8],m[9],m[10]]);
}
function m4Perspective(fov, asp, near, far) {
  const f = 1 / Math.tan(fov / 2), nf = 1 / (near - far);
  const m = new Float32Array(16);
  m[0]=f/asp; m[5]=f; m[10]=(far+near)*nf; m[11]=-1; m[14]=2*far*near*nf;
  return m;
}
function m4LookAt(eye, tgt, up) {
  let zx=eye[0]-tgt[0], zy=eye[1]-tgt[1], zz=eye[2]-tgt[2];
  let zl=Math.hypot(zx,zy,zz)||1; zx/=zl; zy/=zl; zz/=zl;
  let xx=up[1]*zz-up[2]*zy, xy=up[2]*zx-up[0]*zz, xz=up[0]*zy-up[1]*zx;
  let xl=Math.hypot(xx,xy,xz)||1; xx/=xl; xy/=xl; xz/=xl;
  let yx=zy*xz-zz*xy, yy=zz*xx-zx*xz, yz=zx*xy-zy*xx;
  const m = m4Id();
  m[0]=xx; m[4]=xy; m[8]=xz;  m[12]=-(xx*eye[0]+xy*eye[1]+xz*eye[2]);
  m[1]=yx; m[5]=yy; m[9]=yz;  m[13]=-(yx*eye[0]+yy*eye[1]+yz*eye[2]);
  m[2]=zx; m[6]=zy; m[10]=zz; m[14]=-(zx*eye[0]+zy*eye[1]+zz*eye[2]);
  return m;
}

// =========================================================================
// 2. Embedded Offline WebGL 3D Engine (Exact MJCF Hierarchy + Primitives)
// =========================================================================
function b64ToU16(b64) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Uint16Array(bytes.buffer);
}

function buildBoxGeom() {
  // Unit box [-1, 1]^3 so m4Scale(sx, sy, sz) matches MuJoCo half-sizes directly!
  const faces = [
    [[ 1, 0, 0], [[ 1,-1,-1],[ 1, 1,-1],[ 1, 1, 1],[ 1,-1, 1]]],
    [[-1, 0, 0], [[-1,-1, 1],[-1, 1, 1],[-1, 1,-1],[-1,-1,-1]]],
    [[ 0, 1, 0], [[-1, 1,-1],[-1, 1, 1],[ 1, 1, 1],[ 1, 1,-1]]],
    [[ 0,-1, 0], [[-1,-1, 1],[-1,-1,-1],[ 1,-1,-1],[ 1,-1, 1]]],
    [[ 0, 0, 1], [[-1,-1, 1],[ 1,-1, 1],[ 1, 1, 1],[-1, 1, 1]]],
    [[ 0, 0,-1], [[-1, 1,-1],[ 1, 1,-1],[ 1,-1,-1],[-1,-1,-1]]],
  ];
  const pos = [], norm = [];
  for (const [n, v] of faces) {
    for (const idx of [0,1,2, 0,2,3]) { pos.push(...v[idx]); norm.push(...n); }
  }
  return { pos: new Float32Array(pos), norm: new Float32Array(norm), count: pos.length / 3 };
}

function buildCylinderGeom(segs = 28) {
  // Unit cylinder radius=1, z in [-1, 1] -> matches MuJoCo size=[r, half_h]
  const pos = [], norm = [];
  for (let i = 0; i < segs; i++) {
    const a0 = (i / segs) * Math.PI * 2, a1 = ((i + 1) / segs) * Math.PI * 2;
    const c0 = Math.cos(a0), s0 = Math.sin(a0), c1 = Math.cos(a1), s1 = Math.sin(a1);
    // Side quad
    const p00=[c0,s0,-1], p10=[c1,s1,-1], p11=[c1,s1,1], p01=[c0,s0,1];
    const n0=[c0,s0,0], n1=[c1,s1,0];
    pos.push(...p00,...p10,...p11, ...p00,...p11,...p01);
    norm.push(...n0,...n1,...n1, ...n0,...n1,...n0);
    // Top cap
    pos.push(0,0,1, ...p01, ...p11); norm.push(0,0,1, 0,0,1, 0,0,1);
    // Bottom cap
    pos.push(0,0,-1, ...p10, ...p00); norm.push(0,0,-1, 0,0,-1, 0,0,-1);
  }
  return { pos: new Float32Array(pos), norm: new Float32Array(norm), count: pos.length / 3 };
}

function buildSphereGeom(lat = 12, lon = 16) {
  const pos = [], norm = [];
  for (let i = 0; i < lat; i++) {
    const t0 = (i / lat) * Math.PI, t1 = ((i + 1) / lat) * Math.PI;
    for (let j = 0; j < lon; j++) {
      const p0 = (j / lon) * Math.PI * 2, p1 = ((j + 1) / lon) * Math.PI * 2;
      const pt = (t, p) => [Math.sin(t)*Math.cos(p), Math.sin(t)*Math.sin(p), Math.cos(t)];
      const a=pt(t0,p0), b=pt(t1,p0), c=pt(t1,p1), d=pt(t0,p1);
      pos.push(...a,...b,...c, ...a,...c,...d);
      norm.push(...a,...b,...c, ...a,...c,...d);
    }
  }
  return { pos: new Float32Array(pos), norm: new Float32Array(norm), count: pos.length / 3 };
}

function unpackMeshGeom(m) {
  const vU16 = b64ToU16(m.v_b64);
  const iU16 = b64ToU16(m.i_b64);
  const verts = new Float32Array(m.nv * 3);
  for (let i = 0; i < m.nv; i++) {
    verts[i*3]   = m.min[0] + (vU16[i*3]   / 65535.0) * m.span[0];
    verts[i*3+1] = m.min[1] + (vU16[i*3+1] / 65535.0) * m.span[1];
    verts[i*3+2] = m.min[2] + (vU16[i*3+2] / 65535.0) * m.span[2];
  }
  const nt = m.nt;
  const pos = new Float32Array(nt * 9);
  const norm = new Float32Array(nt * 9);
  for (let t = 0; t < nt; t++) {
    const i0 = iU16[t*3]*3, i1 = iU16[t*3+1]*3, i2 = iU16[t*3+2]*3;
    const x0=verts[i0], y0=verts[i0+1], z0=verts[i0+2];
    const x1=verts[i1], y1=verts[i1+1], z1=verts[i1+2];
    const x2=verts[i2], y2=verts[i2+1], z2=verts[i2+2];
    const ux=x1-x0, uy=y1-y0, uz=z1-z0;
    const vx=x2-x0, vy=y2-y0, vz=z2-z0;
    let nx=uy*vz-uz*vy, ny=uz*vx-ux*vz, nz=ux*vy-uy*vx;
    const nl = Math.hypot(nx, ny, nz) || 1;
    nx/=nl; ny/=nl; nz/=nl;
    const o = t * 9;
    pos[o]=x0; pos[o+1]=y0; pos[o+2]=z0;
    pos[o+3]=x1; pos[o+4]=y1; pos[o+5]=z1;
    pos[o+6]=x2; pos[o+7]=y2; pos[o+8]=z2;
    norm[o]=nx; norm[o+1]=ny; norm[o+2]=nz;
    norm[o+3]=nx; norm[o+4]=ny; norm[o+5]=nz;
    norm[o+6]=nx; norm[o+7]=ny; norm[o+8]=nz;
  }
  return { pos, norm, count: nt * 3 };
}

class OfflineDofbot3D {
  constructor(canvas) {
    this.canvas = canvas;
    this.gl = canvas.getContext("webgl", { antialias: true, alpha: false });
    if (!this.gl) throw new Error("WebGL unavailable");
    this.cam = { yaw: 0.78, pitch: 0.34, dist: 0.88, target: [0.0, -0.03, 0.20] };
    this._initShaders();
    this._initGeoms();
    this._initMouse();
  }

  _compile(type, src) {
    const gl = this.gl, s = gl.createShader(type);
    gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    return s;
  }

  _link(vs, fs) {
    const gl = this.gl, p = gl.createProgram();
    gl.attachShader(p, this._compile(gl.VERTEX_SHADER, vs));
    gl.attachShader(p, this._compile(gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(p);
    return p;
  }

  _initShaders() {
    this.meshProg = this._link(
      `attribute vec3 aPos; attribute vec3 aNorm;
       uniform mat4 uProj, uView, uModel; uniform mat3 uNormMat;
       varying vec3 vN, vW;
       void main() {
         vec4 wp = uModel * vec4(aPos, 1.0);
         vW = wp.xyz; vN = normalize(uNormMat * aNorm);
         gl_Position = uProj * uView * wp;
       }`,
      `precision mediump float;
       uniform vec4 uColor; uniform vec3 uEye;
       varying vec3 vN, vW;
       void main() {
         vec3 N = normalize(vN);
         vec3 L1 = normalize(vec3(0.55, 0.72, 1.0));
         vec3 L2 = normalize(vec3(-0.6, -0.45, 0.55));
         vec3 V = normalize(uEye - vW);
         vec3 H = normalize(L1 + V);
         float hemi = 0.28 + 0.15 * (N.z * 0.5 + 0.5);
         float d1 = max(dot(N, L1), 0.0) * 0.68;
         float d2 = max(dot(N, L2), 0.0) * 0.26;
         float sp = pow(max(dot(N, H), 0.0), 32.0) * 0.25;
         gl_FragColor = vec4(uColor.rgb * (hemi + d1 + d2) + vec3(sp), uColor.a);
       }`
    );
    const gl = this.gl;
    this.mloc = {
      aPos: gl.getAttribLocation(this.meshProg, "aPos"),
      aNorm: gl.getAttribLocation(this.meshProg, "aNorm"),
      uProj: gl.getUniformLocation(this.meshProg, "uProj"),
      uView: gl.getUniformLocation(this.meshProg, "uView"),
      uModel: gl.getUniformLocation(this.meshProg, "uModel"),
      uNormMat: gl.getUniformLocation(this.meshProg, "uNormMat"),
      uColor: gl.getUniformLocation(this.meshProg, "uColor"),
      uEye: gl.getUniformLocation(this.meshProg, "uEye"),
    };

    this.lineProg = this._link(
      `attribute vec3 aPos; attribute vec3 aCol;
       uniform mat4 uProj, uView; varying vec3 vC;
       void main() { vC = aCol; gl_Position = uProj * uView * vec4(aPos, 1.0); }`,
      `precision mediump float; varying vec3 vC;
       void main() { gl_FragColor = vec4(vC, 1.0); }`
    );
    this.lloc = {
      aPos: gl.getAttribLocation(this.lineProg, "aPos"),
      aCol: gl.getAttribLocation(this.lineProg, "aCol"),
      uProj: gl.getUniformLocation(this.lineProg, "uProj"),
      uView: gl.getUniformLocation(this.lineProg, "uView"),
    };
  }

  _upload(geom) {
    const gl = this.gl;
    const posBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, posBuf);
    gl.bufferData(gl.ARRAY_BUFFER, geom.pos, gl.STATIC_DRAW);
    const normBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, normBuf);
    gl.bufferData(gl.ARRAY_BUFFER, geom.norm, gl.STATIC_DRAW);
    return { posBuf, normBuf, count: geom.count };
  }

  _initGeoms() {
    this.boxGpu = this._upload(buildBoxGeom());
    this.cylGpu = this._upload(buildCylinderGeom(28));
    this.sphGpu = this._upload(buildSphereGeom(10, 14));
    this.meshes = {};
    for (const [name, m] of Object.entries(MODEL.meshes)) {
      this.meshes[name] = this._upload(unpackMeshGeom(m));
    }

    // Checkered ground plane (MuJoCo style) + world XYZ axes
    const gp = [], gn = [], gcol = [];
    const gl = this.gl;
    const lp = [], lc = [];
    const extent = 0.65, step = 0.05;
    for (let x = -extent; x <= extent + 1e-6; x += step) {
      const major = Math.abs(Math.round(x * 100) % 20) === 0;
      const c = major ? [0.24, 0.32, 0.44] : [0.14, 0.19, 0.28];
      lp.push(x, -extent, 0, x, extent, 0); lc.push(...c, ...c);
      lp.push(-extent, x, 0, extent, x, 0); lc.push(...c, ...c);
    }
    // XYZ axes (0.14m)
    lp.push(0,0,0.001, 0.14,0,0.001); lc.push(1,0.3,0.3, 1,0.3,0.3);
    lp.push(0,0,0.001, 0,0.14,0.001); lc.push(0.25,0.95,0.4, 0.25,0.95,0.4);
    lp.push(0,0,0.001, 0,0,0.141);    lc.push(0.3,0.65,1, 0.3,0.65,1);

    this.gridPosBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.gridPosBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(lp), gl.STATIC_DRAW);
    this.gridColBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.gridColBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(lc), gl.STATIC_DRAW);
    this.gridCount = lp.length / 3;

    // Dynamic path buffers
    this.pathPosBuf = gl.createBuffer();
    this.pathColBuf = gl.createBuffer();
  }

  _initMouse() {
    let drag = false, mode = "orbit", lx = 0, ly = 0;
    this.canvas.addEventListener("contextmenu", e => e.preventDefault());
    this.canvas.addEventListener("mousedown", e => {
      drag = true; mode = (e.button === 2 || e.shiftKey) ? "pan" : "orbit";
      lx = e.clientX; ly = e.clientY;
    });
    window.addEventListener("mouseup", () => drag = false);
    window.addEventListener("mousemove", e => {
      if (!drag) return;
      const dx = e.clientX - lx, dy = e.clientY - ly; lx = e.clientX; ly = e.clientY;
      if (mode === "orbit") {
        this.cam.yaw -= dx * 0.008;
        this.cam.pitch = Math.max(-1.45, Math.min(1.45, this.cam.pitch + dy * 0.008));
      } else {
        const sc = this.cam.dist * 0.0014;
        const rx = -Math.sin(this.cam.yaw), ry = Math.cos(this.cam.yaw);
        this.cam.target[0] -= rx * dx * sc;
        this.cam.target[1] -= ry * dx * sc;
        this.cam.target[2] += dy * sc;
      }
    });
    this.canvas.addEventListener("wheel", e => {
      e.preventDefault();
      this.cam.dist = Math.max(0.22, Math.min(1.8, this.cam.dist * (e.deltaY > 0 ? 1.09 : 0.92)));
    }, { passive: false });
  }

  setPreset(p) {
    this.cam.target = [0.0, -0.03, 0.20];
    if (p === "front") { this.cam.yaw = Math.PI/2; this.cam.pitch = 0.08; this.cam.dist = 0.84; }
    else if (p === "side") { this.cam.yaw = 0.0; this.cam.pitch = 0.08; this.cam.dist = 0.84; }
    else if (p === "top") { this.cam.yaw = Math.PI/2; this.cam.pitch = 1.44; this.cam.dist = 0.88; }
    else { this.cam.yaw = 0.78; this.cam.pitch = 0.34; this.cam.dist = 0.88; }
  }

  computeFK(q6) {
    // q6 = [joint1..joint5 (rad), gripper_half_gap (m)]
    const qMap = {
      joint1: q6[0], joint2: q6[1], joint3: q6[2], joint4: q6[3], joint5: q6[4],
      gripper_left_joint: q6[5], gripper_right_joint: q6[5],
    };
    const mats = {};
    for (const b of MODEL.bodies) {
      const parentMat = b.parent ? mats[b.parent] : m4Id();
      let local = m4FromPosQuat(b.pos, b.quat);
      if (b.joint) {
        const q = qMap[b.joint.name] || 0;
        if (b.joint.type === "hinge") {
          local = m4Mul(local, m4AxisAngle(b.joint.axis, q));
        } else {
          local = m4Mul(local, m4Translate(b.joint.axis[0]*q, b.joint.axis[1]*q, b.joint.axis[2]*q));
        }
      }
      mats[b.name] = m4Mul(parentMat, local);
    }
    return mats;
  }

  _drawMesh(gpu, modelMat, rgba) {
    const gl = this.gl, l = this.mloc;
    gl.uniformMatrix4fv(l.uModel, false, modelMat);
    gl.uniformMatrix3fv(l.uNormMat, false, m3FromM4(modelMat));
    gl.uniform4fv(l.uColor, rgba);
    gl.bindBuffer(gl.ARRAY_BUFFER, gpu.posBuf);
    gl.enableVertexAttribArray(l.aPos);
    gl.vertexAttribPointer(l.aPos, 3, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, gpu.normBuf);
    gl.enableVertexAttribArray(l.aNorm);
    gl.vertexAttribPointer(l.aNorm, 3, gl.FLOAT, false, 0, 0);
    gl.drawArrays(gl.TRIANGLES, 0, gpu.count);
  }

  _drawRobot(q6, opts) {
    const mats = this.computeFK(q6);
    const ghost = !!opts.ghost;
    for (const b of MODEL.bodies) {
      const bm = mats[b.name];
      if (!opts.collidersOnly) {
        for (const v of b.visuals) {
          const gm = m4Mul(bm, m4FromPosQuat(v.pos, v.quat));
          const col = ghost ? [0.22, 0.78, 1.0, 0.28] : v.rgba;
          if (v.type === "mesh" && this.meshes[v.mesh]) {
            this._drawMesh(this.meshes[v.mesh], gm, col);
          } else if (v.type === "box") {
            this._drawMesh(this.boxGpu, m4Mul(gm, m4Scale(v.size[0], v.size[1], v.size[2])), col);
          }
        }
      }
      if (!ghost) {
        for (const s of b.sites) {
          if (s.name === "ee_site") {
            const sm = m4Mul(bm, m4Mul(m4Translate(s.pos[0], s.pos[1], s.pos[2]), m4Scale(s.size, s.size, s.size)));
            this._drawMesh(this.sphGpu, sm, s.rgba);
          }
        }
      }
    }
    return mats;
  }

  _drawColliders(mats) {
    const colRgba = [1.0, 0.48, 0.12, 0.42];
    for (const b of MODEL.bodies) {
      const bm = mats[b.name];
      for (const c of b.colliders) {
        const gm = m4Mul(bm, m4FromPosQuat(c.pos, c.quat));
        if (c.type === "box") {
          this._drawMesh(this.boxGpu, m4Mul(gm, m4Scale(c.size[0], c.size[1], c.size[2])), colRgba);
        } else if (c.type === "cylinder") {
          this._drawMesh(this.cylGpu, m4Mul(gm, m4Scale(c.size[0], c.size[0], c.size[1])), colRgba);
        }
      }
    }
  }

  _drawLineStrip(ptsX, ptsY, ptsZ, maxIdx, rgb, proj, view) {
    if (maxIdx < 2) return;
    const gl = this.gl, l = this.lloc;
    const pArr = new Float32Array(maxIdx * 3);
    const cArr = new Float32Array(maxIdx * 3);
    for (let i = 0; i < maxIdx; i++) {
      pArr[i*3] = ptsX[i]; pArr[i*3+1] = ptsY[i]; pArr[i*3+2] = ptsZ[i];
      cArr[i*3] = rgb[0];  cArr[i*3+1] = rgb[1];  cArr[i*3+2] = rgb[2];
    }
    gl.useProgram(this.lineProg);
    gl.uniformMatrix4fv(l.uProj, false, proj);
    gl.uniformMatrix4fv(l.uView, false, view);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.pathPosBuf);
    gl.bufferData(gl.ARRAY_BUFFER, pArr, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(l.aPos);
    gl.vertexAttribPointer(l.aPos, 3, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.pathColBuf);
    gl.bufferData(gl.ARRAY_BUFFER, cArr, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(l.aCol);
    gl.vertexAttribPointer(l.aCol, 3, gl.FLOAT, false, 0, 0);
    gl.drawArrays(gl.LINE_STRIP, 0, maxIdx);
  }

  render(qMain, qGhost, traj, frameIdx, opts) {
    const gl = this.gl;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.floor(this.canvas.clientWidth * dpr));
    const h = Math.max(1, Math.floor(this.canvas.clientHeight * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w; this.canvas.height = h;
    }
    gl.viewport(0, 0, w, h);
    gl.clearColor(0.055, 0.085, 0.145, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);

    const cp = Math.cos(this.cam.pitch);
    const eye = [
      this.cam.target[0] + this.cam.dist * cp * Math.cos(this.cam.yaw),
      this.cam.target[1] + this.cam.dist * cp * Math.sin(this.cam.yaw),
      this.cam.target[2] + this.cam.dist * Math.sin(this.cam.pitch),
    ];
    const proj = m4Perspective(40 * Math.PI / 180, w / h, 0.01, 10.0);
    const view = m4LookAt(eye, this.cam.target, [0, 0, 1]);

    // 1. Ground slab + grid + XYZ axes
    gl.useProgram(this.meshProg);
    gl.uniformMatrix4fv(this.mloc.uProj, false, proj);
    gl.uniformMatrix4fv(this.mloc.uView, false, view);
    gl.uniform3fv(this.mloc.uEye, eye);
    gl.disable(gl.BLEND);
    this._drawMesh(this.boxGpu, m4Mul(m4Translate(0, 0, -0.004), m4Scale(0.65, 0.65, 0.003)), [0.10, 0.14, 0.21, 1.0]);

    gl.useProgram(this.lineProg);
    gl.uniformMatrix4fv(this.lloc.uProj, false, proj);
    gl.uniformMatrix4fv(this.lloc.uView, false, view);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.gridPosBuf);
    gl.enableVertexAttribArray(this.lloc.aPos);
    gl.vertexAttribPointer(this.lloc.aPos, 3, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.gridColBuf);
    gl.enableVertexAttribArray(this.lloc.aCol);
    gl.vertexAttribPointer(this.lloc.aCol, 3, gl.FLOAT, false, 0, 0);
    gl.drawArrays(gl.LINES, 0, this.gridCount);

    // 2. 3D End-effector trajectory paths (planned cyan + tracked green up to playhead)
    if (opts.showPath && traj) {
      this._drawLineStrip(traj.ee_des[0], traj.ee_des[1], traj.ee_des[2], traj.ee_des[0].length, [0.22, 0.72, 0.96], proj, view);
      this._drawLineStrip(traj.ee_sim[0], traj.ee_sim[1], traj.ee_sim[2], Math.max(2, frameIdx + 1), [0.16, 0.92, 0.45], proj, view);
    }

    // 3. Solid primary robot
    gl.useProgram(this.meshProg);
    gl.uniformMatrix4fv(this.mloc.uProj, false, proj);
    gl.uniformMatrix4fv(this.mloc.uView, false, view);
    gl.uniform3fv(this.mloc.uEye, eye);
    gl.disable(gl.BLEND);
    const mainMats = this._drawRobot(qMain, { ghost: false });

    // 4. Translucent overlays (ghost target pose & simplified primitive colliders)
    if (opts.showGhost || opts.showCol) {
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.depthMask(false);
      if (opts.showGhost && qGhost) {
        this._drawRobot(qGhost, { ghost: true });
      }
      if (opts.showCol) {
        this._drawColliders(mainMats);
      }
      gl.depthMask(true);
      gl.disable(gl.BLEND);
    }
  }
}

// =========================================================================
// 3. Dashboard State, Interpolation, Synchronized Charts & Playback Loop
// =========================================================================
let viewer3D = null;
let filtered = DS.trajectories.slice();
let currentId = 0;
let playTime = 0.0;
let isPlaying = true;
let speedMul = 1.0;
let poseSource = "sim";
let showPath = true;
let showCol = false;
let showGhost = false;
let autoNext = false;
let useDeg = true;
let lastFrameWall = performance.now();

function sampleSeries6(arr6, tSec) {
  const n = arr6[0].length;
  const f = Math.max(0, Math.min(n - 1, (tSec / DURATION) * (n - 1)));
  const i0 = Math.floor(f), i1 = Math.min(n - 1, i0 + 1), a = f - i0;
  const out = new Array(6);
  for (let j = 0; j < 6; j++) out[j] = arr6[j][i0] * (1 - a) + arr6[j][i1] * a;
  return out;
}

function sampleScalar(arr, tSec) {
  const n = arr.length;
  const f = Math.max(0, Math.min(n - 1, (tSec / DURATION) * (n - 1)));
  const i0 = Math.floor(f), i1 = Math.min(n - 1, i0 + 1), a = f - i0;
  return arr[i0] * (1 - a) + arr[i1] * a;
}

function drawPlot(canvasId, seriesList, yMin, yMax, tSec, hLine = null) {
  const cv = document.getElementById(canvasId);
  const ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height;
  const padL = 42, padR = 10, padT = 10, padB = 20;
  const pw = W - padL - padR, ph = H - padT - padB;

  ctx.clearRect(0, 0, W, H);
  ctx.strokeStyle = "#1b273d"; ctx.lineWidth = 1;
  ctx.fillStyle = "#94a3b8"; ctx.font = "10.5px monospace";
  for (let i = 0; i <= 4; i++) {
    const y = padT + ph * (i / 4);
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
    ctx.fillText((yMax - (yMax - yMin) * (i / 4)).toFixed(1), 3, y + 3.5);
  }
  for (let s = 0; s <= 6; s++) {
    const x = padL + pw * (s / 6);
    ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, H - padB); ctx.stroke();
    ctx.fillText(s + "s", x - 5, H - 5);
  }
  if (hLine !== null) {
    const lines = Array.isArray(hLine) ? hLine : [hLine];
    ctx.strokeStyle = "#ef4444"; ctx.setLineDash([4, 4]);
    for (const lv of lines) {
      const y = padT + ph * (1 - (lv - yMin) / (yMax - yMin));
      ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
    }
    ctx.setLineDash([]);
  }
  for (const { data, color, dashed, width } of seriesList) {
    ctx.strokeStyle = color; ctx.lineWidth = width || 1.5;
    ctx.setLineDash(dashed ? [4, 3] : []);
    ctx.beginPath();
    const n = data.length;
    for (let i = 0; i < n; i++) {
      const x = padL + pw * (i / (n - 1));
      const y = padT + ph * (1 - (data[i] - yMin) / Math.max(1e-6, yMax - yMin));
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }
  ctx.setLineDash([]);

  // Synchronized red vertical playhead line
  const px = padL + pw * Math.max(0, Math.min(1, tSec / DURATION));
  ctx.strokeStyle = "#f43f5e"; ctx.lineWidth = 1.6;
  ctx.beginPath(); ctx.moveTo(px, padT); ctx.lineTo(px, H - padB); ctx.stroke();
}

function renderAllCharts() {
  const tr = DS.trajectories[currentId];
  if (!tr) return;

  const scaleArm = useDeg ? (180 / Math.PI) : 1.0;
  const scaleGrip = useDeg ? 3000.0 : 50.0;
  const posS = [];
  for (let j = 0; j < 6; j++) {
    const sc = j < 5 ? scaleArm : scaleGrip;
    const act = tr.active_joints.includes(JNAMES[j]);
    posS.push({ data: tr.q_des[j].map(v => v * sc), color: COLORS[j], dashed: false, width: act ? 2.0 : 0.8 });
    posS.push({ data: tr.q_sim[j].map(v => v * sc), color: COLORS[j], dashed: true, width: act ? 1.4 : 0.6 });
  }
  drawPlot("posCanvas", posS, useDeg ? -100 : -1.8, useDeg ? 185 : 3.2, playTime);

  const velS = [];
  let vmax = 4.1;
  for (let j = 0; j < 6; j++) {
    const sc = j < 5 ? 1.0 : 25.0;
    const act = tr.active_joints.includes(JNAMES[j]);
    const d1 = tr.qd_des[j].map(v => v * sc);
    const d2 = tr.qd_sim[j].map(v => v * sc);
    for (const v of d1) vmax = Math.max(vmax, Math.abs(v));
    for (const v of d2) vmax = Math.max(vmax, Math.abs(v));
    velS.push({ data: d1, color: COLORS[j], dashed: false, width: act ? 1.9 : 0.8 });
    velS.push({ data: d2, color: COLORS[j], dashed: true, width: act ? 1.3 : 0.6 });
  }
  drawPlot("velCanvas", velS, -vmax * 1.08, vmax * 1.08, playTime, [-4.0, 4.0]);

  const tauS = [];
  let tmax = 2.0;
  for (let j = 0; j < 6; j++) {
    const act = tr.active_joints.includes(JNAMES[j]);
    for (const v of tr.tau_sim[j]) tmax = Math.max(tmax, Math.abs(v));
    tauS.push({ data: tr.tau_sim[j], color: COLORS[j], dashed: false, width: act ? 1.9 : 0.8 });
  }
  drawPlot("tauCanvas", tauS, -tmax * 1.1, tmax * 1.1, playTime);

  drawPlot("clrCanvas", [
    { data: tr.clr_des_mm, color: "#38bdf8", dashed: true, width: 1.3 },
    { data: tr.clr_sim_mm, color: "#22c55e", dashed: false, width: 2.0 },
  ], 0, 52, playTime, 3.0);
}

function updateLiveHud(tr, qSim, qDes) {
  const q = poseSource === "sim" ? qSim : qDes;
  const ee = poseSource === "sim"
    ? [sampleScalar(tr.ee_sim[0], playTime), sampleScalar(tr.ee_sim[1], playTime), sampleScalar(tr.ee_sim[2], playTime)]
    : [sampleScalar(tr.ee_des[0], playTime), sampleScalar(tr.ee_des[1], playTime), sampleScalar(tr.ee_des[2], playTime)];
  const clr = sampleScalar(poseSource === "sim" ? tr.clr_sim_mm : tr.clr_des_mm, playTime);
  const fmtJ = (j) => useDeg ? `${(q[j]*180/Math.PI).toFixed(1)}°` : `${q[j].toFixed(2)}r`;
  document.getElementById("liveHud").innerHTML = `
    <div class="hud-row"><span class="hud-k">时间 t</span><span class="hud-v">${playTime.toFixed(2)} s</span></div>
    <div class="hud-row"><span class="hud-k">J1~J3</span><span class="hud-v">${fmtJ(0)} / ${fmtJ(1)} / ${fmtJ(2)}</span></div>
    <div class="hud-row"><span class="hud-k">J4 / J5</span><span class="hud-v">${fmtJ(3)} / ${fmtJ(4)}</span></div>
    <div class="hud-row"><span class="hud-k">夹爪开口</span><span class="hud-v">${(q[5]*2000).toFixed(1)} mm</span></div>
    <div class="hud-row"><span class="hud-k">末端 XYZ</span><span class="hud-v">${(ee[0]*1000).toFixed(0)}, ${(ee[1]*1000).toFixed(0)}, ${(ee[2]*1000).toFixed(0)} mm</span></div>
    <div class="hud-row"><span class="hud-k">安全间隙</span><span class="hud-v ok">${clr >= 49.9 ? ">50.0" : clr.toFixed(1)} mm</span></div>
  `;
}

function selectTraj(id, resetTime = true) {
  currentId = id;
  if (resetTime) playTime = 0.0;
  document.querySelectorAll("#trajTable tr").forEach(r => {
    const on = Number(r.dataset.id) === id;
    r.classList.toggle("active", on);
    if (on) r.scrollIntoView({ block: "nearest" });
  });
  const tr = DS.trajectories[currentId];
  document.getElementById("trajTitle").textContent =
    `#${String(tr.id).padStart(3, "0")} · ${tr.description}`;
  document.getElementById("trajMeta").textContent =
    `${tr.category} (${tr.subcategory}) · 活动: ${tr.active_joints.join(", ")} · ` +
    `最小间隙 ${tr.min_clearance_mm.toFixed(1)}mm · 最大误差 ${tr.max_track_err_deg.toFixed(1)}° · 峰值速度 ${tr.max_arm_vel_rads.toFixed(2)} rad/s`;
  document.getElementById("posUnitLabel").textContent = useDeg ? "deg (夹爪 mm×3)" : "rad (夹爪 m×50)";
  renderAllCharts();
}

function stepSelection(delta) {
  if (!filtered.length) return;
  const idx = filtered.findIndex(t => t.id === currentId);
  const next = filtered[(idx + delta + filtered.length) % filtered.length];
  selectTraj(next.id, true);
}

function applyFilters() {
  const q = document.getElementById("searchInput").value.trim().toLowerCase();
  const cat = document.getElementById("catFilter").value;
  const jnt = document.getElementById("jointFilter").value;
  filtered = DS.trajectories.filter(tr => {
    if (cat && tr.category !== cat) return false;
    if (jnt && !tr.active_joints.includes(jnt)) return false;
    if (q) {
      const hay = `${String(tr.id).padStart(3,"0")} ${tr.category} ${tr.subcategory} ${tr.description} ${tr.active_joints.join(" ")}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });
  document.getElementById("filterCount").textContent = `显示 ${filtered.length} / ${DS.meta.num_trajectories}`;
  const tb = document.getElementById("trajTable");
  tb.innerHTML = "";
  for (const tr of filtered) {
    const row = document.createElement("tr");
    row.dataset.id = tr.id;
    if (tr.id === currentId) row.classList.add("active");
    const jshort = tr.active_joints.map(x => x.replace("joint","J").replace("gripper","G")).join(",");
    row.innerHTML = `
      <td><b>#${String(tr.id).padStart(3,"0")}</b></td>
      <td><span class="tag">${tr.category}</span></td>
      <td>${jshort}</td>
      <td style="color:var(--ok)">${tr.min_clearance_mm.toFixed(1)}mm</td>
    `;
    row.addEventListener("click", () => selectTraj(tr.id, true));
    tb.appendChild(row);
  }
}

function bindChartScrub(canvasId) {
  const cv = document.getElementById(canvasId);
  let scrubbing = false;
  const updateFromEvent = (e) => {
    const rect = cv.getBoundingClientRect();
    const xCss = e.clientX - rect.left;
    const padL = (42 / cv.width) * rect.width;
    const padR = (10 / cv.width) * rect.width;
    const frac = Math.max(0, Math.min(1, (xCss - padL) / Math.max(1, rect.width - padL - padR)));
    playTime = frac * DURATION;
    document.getElementById("timeSlider").value = playTime.toFixed(2);
    document.getElementById("timeReadout").textContent = `${playTime.toFixed(2)} / ${DURATION.toFixed(2)} s`;
    renderAllCharts();
  };
  cv.addEventListener("mousedown", e => { scrubbing = true; isPlaying = false; syncPlayBtn(); updateFromEvent(e); });
  window.addEventListener("mousemove", e => { if (scrubbing) updateFromEvent(e); });
  window.addEventListener("mouseup", () => { scrubbing = false; });
}

function syncPlayBtn() {
  document.getElementById("playBtn").textContent = isPlaying ? "⏸ 暂停" : "▶ 播放";
}

function tick(now) {
  const dt = Math.min(0.05, (now - lastFrameWall) / 1000.0);
  lastFrameWall = now;

  if (isPlaying) {
    playTime += dt * speedMul;
    if (playTime >= DURATION) {
      if (autoNext) {
        stepSelection(1);
      } else {
        playTime = playTime % DURATION;
      }
    }
    document.getElementById("timeSlider").value = playTime.toFixed(2);
    document.getElementById("timeReadout").textContent = `${playTime.toFixed(2)} / ${DURATION.toFixed(2)} s`;
  }

  const tr = DS.trajectories[currentId];
  if (tr && viewer3D) {
    const qSim = sampleSeries6(tr.q_sim, playTime);
    const qDes = sampleSeries6(tr.q_des, playTime);
    const qMain = poseSource === "sim" ? qSim : qDes;
    const qGhost = poseSource === "sim" ? qDes : qSim;
    const frameIdx = Math.floor((playTime / DURATION) * (tr.ee_sim[0].length - 1));
    viewer3D.render(qMain, qGhost, tr, frameIdx, { showPath, showCol, showGhost });
    updateLiveHud(tr, qSim, qDes);
    if (isPlaying) renderAllCharts();
  }
  requestAnimationFrame(tick);
}

function init() {
  document.getElementById("globalStats").innerHTML = `
    <span class="pill">总数 <b>${DS.meta.num_trajectories}</b> 条</span>
    <span class="pill">采样 <b>${DS.meta.sample_rate_hz} Hz</b> (${DURATION}s)</span>
    <span class="pill ok">碰撞 <b>0 / ${DS.meta.num_trajectories}</b> (最小间隙 ${DS.meta.min_clearance_mm_global.toFixed(1)} mm)</span>
    <span class="pill ok">峰值速度 <b>≤ ${DS.meta.max_arm_vel_global_rads.toFixed(2)} rad/s</b> (限速 ${DS.meta.max_arm_vel_limit_rads.toFixed(1)})</span>
    <span class="pill">根部参与 <b>${DS.meta.root_joint_participation.count}/${DS.meta.num_trajectories}</b> (${DS.meta.root_joint_participation.ratio_pct}%)</span>
  `;

  const cf = document.getElementById("catFilter");
  for (const [k, v] of Object.entries(DS.meta.category_counts)) {
    const opt = document.createElement("option");
    opt.value = k; opt.textContent = `${k} (${v})`;
    cf.appendChild(opt);
  }
  const lg = document.getElementById("jointLegend");
  JNAMES.forEach((n, i) => {
    lg.innerHTML += `<span><i class="dot" style="background:${COLORS[i]}"></i>${n}</span>`;
  });

  viewer3D = new OfflineDofbot3D(document.getElementById("glCanvas"));

  document.getElementById("searchInput").addEventListener("input", applyFilters);
  document.getElementById("catFilter").addEventListener("change", applyFilters);
  document.getElementById("jointFilter").addEventListener("change", applyFilters);
  document.getElementById("prevBtn").addEventListener("click", () => stepSelection(-1));
  document.getElementById("nextBtn").addEventListener("click", () => stepSelection(1));
  document.getElementById("playBtn").addEventListener("click", () => { isPlaying = !isPlaying; syncPlayBtn(); });
  document.getElementById("replayBtn").addEventListener("click", () => { playTime = 0; isPlaying = true; syncPlayBtn(); });
  document.getElementById("timeSlider").addEventListener("input", e => {
    playTime = parseFloat(e.target.value);
    document.getElementById("timeReadout").textContent = `${playTime.toFixed(2)} / ${DURATION.toFixed(2)} s`;
    renderAllCharts();
  });
  document.getElementById("poseSourceSel").addEventListener("change", e => { poseSource = e.target.value; });
  document.getElementById("speedSel").addEventListener("change", e => { speedMul = parseFloat(e.target.value); });
  document.getElementById("unitBtn").addEventListener("click", () => {
    useDeg = !useDeg;
    document.getElementById("unitBtn").textContent = useDeg ? "单位: 度 (°)" : "单位: 弧度 (rad)";
    document.getElementById("posUnitLabel").textContent = useDeg ? "deg (夹爪 mm×3)" : "rad (夹爪 m×50)";
    renderAllCharts();
  });

  const bindToggle = (id, getter, setter) => {
    const el = document.getElementById(id);
    el.addEventListener("click", () => { setter(!getter()); el.classList.toggle("on", getter()); });
  };
  bindToggle("btnShowPath", () => showPath, v => showPath = v);
  bindToggle("btnShowCol", () => showCol, v => showCol = v);
  bindToggle("btnShowGhost", () => showGhost, v => showGhost = v);
  bindToggle("autoNextBtn", () => autoNext, v => autoNext = v);

  document.querySelectorAll("[data-view]").forEach(btn => {
    btn.addEventListener("click", () => viewer3D.setPreset(btn.dataset.view));
  });
  document.getElementById("copyCmdBtn").addEventListener("click", () => {
    const cmd = `.venv/bin/python mujoco_sim/inspect_trajectories.py --id ${currentId}`;
    navigator.clipboard.writeText(cmd);
    const b = document.getElementById("copyCmdBtn");
    b.textContent = "已复制!"; setTimeout(() => b.textContent = "复制 MuJoCo 命令", 1200);
  });

  ["posCanvas", "velCanvas", "tauCanvas", "clrCanvas"].forEach(bindChartScrub);

  window.addEventListener("keydown", e => {
    if (document.activeElement.tagName === "INPUT" || document.activeElement.tagName === "SELECT") return;
    if (e.key === "ArrowDown" || e.key === "ArrowRight") { e.preventDefault(); stepSelection(1); }
    else if (e.key === "ArrowUp" || e.key === "ArrowLeft") { e.preventDefault(); stepSelection(-1); }
    else if (e.key === " ") { e.preventDefault(); isPlaying = !isPlaying; syncPlayBtn(); }
    else if (e.key === "r" || e.key === "R") { playTime = 0; isPlaying = true; syncPlayBtn(); }
  });

  applyFilters();
  selectTraj(0, true);
  requestAnimationFrame(tick);
}

init();
</script>
</body>
</html>
"""


def build_all(mjcf_path: Path, dataset_dir: Path) -> None:
    m_path = build_viewer_meshes_js(mjcf_path, dataset_dir)
    d_path = build_viewer_data_js(dataset_dir)
    h_path = dataset_dir / "viewer.html"
    h_path.write_text(HTML_TEMPLATE, encoding="utf-8")
    print(f"[export_web_viewer] Built offline 3D web workbench in {dataset_dir}:")
    print(f"  viewer.html      : {h_path.stat().st_size / 1024:7.1f} KB")
    print(f"  viewer_meshes.js : {m_path.stat().st_size / 1024:7.1f} KB")
    print(f"  viewer_data.js   : {d_path.stat().st_size / 1024:7.1f} KB")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build offline 3D WebGL workbench for DOFBOT trajectories")
    parser.add_argument("--mjcf", type=Path, default=DEFAULT_MJCF)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    args = parser.parse_args()
    build_all(args.mjcf, args.dataset)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Export an evaluation trajectory .npz (from rl/logs/.../eval/.../trajectories/)
to a plain CSV readable by the C++ replay verifier and C++ trajectory runner.
Optionally computes the exact rl/DEPLOY.md reference policy outputs so C++
can verify bit-exact (< 1e-4 deg) agreement against Python/ONNX.
"""
import argparse
from collections import deque
import csv
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import export_policy_bin as epb

DT = 0.02
DELTA_SCALE_RAD = 0.45
Q_LOW = np.array([-1.5708, -1.5708, -1.5708, -1.5708, -1.5708, -1.22173048], dtype=np.float32)
Q_HIGH = np.array([1.5708, 1.5708, 1.5708, 1.5708, 3.1416, 1.22173048], dtype=np.float32)
Q_MID = 0.5 * (Q_LOW + Q_HIGH)
Q_HALF = 0.5 * (Q_HIGH - Q_LOW)

_FK_CHAIN = [
    (np.array([0.0, 0.0, 0.0005]), np.array([1.0, 0.0, 0.0, 0.0]), None),
    (np.array([0.0, 0.0, 0.06605]), np.array([0.999985, -0.005402, 0.0, 0.0]), 0),
    (np.array([0.0, -0.000319, 0.04145]), np.array([0.707105, 0.0, 0.707108, 0.0]), 1),
    (np.array([-0.08285, 0.0, 0.0]), np.array([1.0, 0.0, 0.0, 0.0]), 2),
    (np.array([-0.08285, 0.0, 0.0]), np.array([0.999991, 0.0, 0.0, 0.004154]), 3),
    (np.array([-0.07385, -0.001, 0.0]), np.array([0.707388, 0.0, -0.706825, 0.0]), 4),
    (np.array([0.0, 0.0, 0.0875]), np.array([1.0, 0.0, 0.0, 0.0]), None),
]


def _quat_to_rotmat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
        [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)],
    ], dtype=np.float64)


def _rotmat_to_quat_wxyz(R):
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0.0:
        s = 2.0 * np.sqrt(tr + 1.0)
        q = np.array([0.25*s, (R[2, 1]-R[1, 2])/s, (R[0, 2]-R[2, 0])/s, (R[1, 0]-R[0, 1])/s])
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        q = np.array([(R[2, 1]-R[1, 2])/s, 0.25*s, (R[0, 1]+R[1, 0])/s, (R[0, 2]+R[2, 0])/s])
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        q = np.array([(R[0, 2]-R[2, 0])/s, (R[0, 1]+R[1, 0])/s, 0.25*s, (R[1, 2]+R[2, 1])/s])
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        q = np.array([(R[1, 0]-R[0, 1])/s, (R[0, 2]+R[2, 0])/s, (R[1, 2]+R[2, 1])/s, 0.25*s])
    return q / max(np.linalg.norm(q), 1e-12)


def dofbot_fk(q5_rad):
    p = np.zeros(3, dtype=np.float64)
    R = np.eye(3, dtype=np.float64)
    for pos, quat, j_idx in _FK_CHAIN:
        p = p + R @ pos
        R = R @ _quat_to_rotmat(quat)
        if j_idx is not None:
            c, s = np.cos(float(q5_rad[j_idx])), np.sin(float(q5_rad[j_idx]))
            R = R @ np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return p.astype(np.float32), _rotmat_to_quat_wxyz(R).astype(np.float32)


def quat_error_axis_angle(q_curr, q_des):
    w1, x1, y1, z1 = q_des
    w2, x2, y2, z2 = q_curr[0], -q_curr[1], -q_curr[2], -q_curr[3]
    qe = np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ], dtype=np.float64)
    if qe[0] < 0.0:
        qe = -qe
    sin_half = float(np.linalg.norm(qe[1:4]))
    if sin_half < 1e-6:
        return np.zeros(3, dtype=np.float32)
    angle = 2.0 * np.arctan2(sin_half, np.clip(qe[0], -1.0, 1.0))
    return (qe[1:4] * (angle / sin_half)).astype(np.float32)


def compute_ref_commands(onnx_path, q_act_deg, q_des_deg):
    _, _, mean, std, layers = epb.extract_mlp_from_onnx(onnx_path)
    q_hist, qd_hist, a_hist = deque(maxlen=4), deque(maxlen=4), deque(maxlen=4)
    prev_q = prev_qd = None
    out = np.zeros_like(q_des_deg, dtype=np.float32)
    for k in range(len(q_des_deg)):
        qm = np.radians(q_act_deg[k] - 90.0).astype(np.float32)
        qd = np.radians(q_des_deg[k] - 90.0).astype(np.float32)
        qn = (qm - Q_MID) / Q_HALF
        qdn = (qd - Q_MID) / Q_HALF
        if k == 0:
            for _ in range(4):
                q_hist.append(qn.copy())
                qd_hist.append(qdn.copy())
                a_hist.append(np.zeros(6, dtype=np.float32))
            prev_q, prev_qd = qm.copy(), qd.copy()
        else:
            q_hist.append(qn.copy())
            qd_hist.append(qdn.copy())
        qd_fd = np.clip(((qm - prev_q) / DT) / 4.0, -3.0, 3.0)
        qd_des = np.clip(((qd - prev_qd) / DT) / 4.0, -2.0, 2.0)
        prev_q, prev_qd = qm.copy(), qd.copy()
        epc, eqc = dofbot_fk(qm[:5])
        epd, eqd = dofbot_fk(qd[:5])
        obs = np.concatenate([
            np.concatenate(list(q_hist)),
            qd_fd,
            qd - qm,
            np.concatenate(list(qd_hist)),
            qd_des,
            epd - epc,
            quat_error_axis_angle(eqc, eqd),
            np.concatenate(list(a_hist)),
        ]).astype(np.float32)
        a = np.clip(epb.forward_numpy(obs, mean, std, layers), -1.0, 1.0)
        a_hist.append(a.copy())
        out[k] = (np.degrees(np.clip(qd + DELTA_SCALE_RAD * a, Q_LOW, Q_HIGH)) + 90.0).astype(np.float32)
    return out


def main():
    parser = argparse.ArgumentParser(description="Convert eval .npz trajectory to CSV for C++")
    parser.add_argument("npz_path", help="Input .npz trajectory file")
    parser.add_argument("csv_path", help="Output .csv file")
    parser.add_argument("--onnx", default=None, help="Optional policy.onnx to embed Python reference cmd columns")
    args = parser.parse_args()

    d = np.load(args.npz_path)
    t = d["t"]
    q_des = d["q_des_deg"]
    q_act = d["q_actual_deg"] if "q_actual_deg" in d.files else np.zeros_like(q_des)
    q_cmd = d["q_cmd_deg"] if "q_cmd_deg" in d.files else np.zeros_like(q_des)
    ee_des = d["ee_pos_des"] if "ee_pos_des" in d.files else np.zeros((len(t), 3), dtype=np.float32)
    ee_act = d["ee_pos_actual"] if "ee_pos_actual" in d.files else np.zeros((len(t), 3), dtype=np.float32)
    ref_cmd = compute_ref_commands(args.onnx, q_act, q_des) if args.onnx else q_cmd

    os.makedirs(os.path.dirname(os.path.abspath(args.csv_path)), exist_ok=True)
    header = (
        ["step", "t"]
        + [f"q_des_deg_{i}" for i in range(6)]
        + [f"q_actual_deg_{i}" for i in range(6)]
        + [f"q_cmd_deg_{i}" for i in range(6)]
        + ["ee_des_x", "ee_des_y", "ee_des_z", "ee_act_x", "ee_act_y", "ee_act_z"]
        + [f"ref_cmd_deg_{i}" for i in range(6)]
    )
    with open(args.csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for k in range(len(t)):
            row = (
                [k, f"{float(t[k]):.6f}"]
                + [f"{float(v):.6f}" for v in q_des[k]]
                + [f"{float(v):.6f}" for v in q_act[k]]
                + [f"{float(v):.6f}" for v in q_cmd[k]]
                + [f"{float(v):.6f}" for v in ee_des[k]]
                + [f"{float(v):.6f}" for v in ee_act[k]]
                + [f"{float(v):.6f}" for v in ref_cmd[k]]
            )
            w.writerow(row)
    print(f"[export_traj] Wrote {len(t)} steps to {args.csv_path}")


if __name__ == "__main__":
    main()

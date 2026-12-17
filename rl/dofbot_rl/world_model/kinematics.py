"""Differentiable PyTorch Forward Kinematics extracted directly from MuJoCo MjModel.

Computes exact batched end-effector position and linear velocity (ee_pos, ee_vel)
with full autograd support so gradients flow analytically from Cartesian tracking
rewards back through the learned joint-space world model to the policy.
"""

from __future__ import annotations

import mujoco
import numpy as np
import torch
import torch.nn as nn


def _quat_wxyz_to_rotmat_np(q: np.ndarray) -> np.ndarray:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )


def _axis_angle_to_rotmat(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Rodrigues rotation matrix for a fixed unit axis (3,) and batched angle (...)."""
    c = torch.cos(angle)
    s = torch.sin(angle)
    t = 1.0 - c
    ax, ay, az = axis[0], axis[1], axis[2]

    r00 = t * ax * ax + c
    r01 = t * ax * ay - s * az
    r02 = t * ax * az + s * ay

    r10 = t * ax * ay + s * az
    r11 = t * ay * ay + c
    r12 = t * ay * az - s * ax

    r20 = t * ax * az - s * ay
    r21 = t * ay * az + s * ax
    r22 = t * az * az + c

    row0 = torch.stack([r00, r01, r02], dim=-1)
    row1 = torch.stack([r10, r11, r12], dim=-1)
    row2 = torch.stack([r20, r21, r22], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def _rotmat_to_quat_wxyz(R: torch.Tensor) -> torch.Tensor:
    """Differentiable rotation matrix (..., 3, 3) -> unit quaternion (..., 4) [w, x, y, z].

    Uses Shepperd's 4-branch selection with smooth epsilon to avoid NaN gradients
    near 180-degree rotations or zero-trace configurations.
    """
    r00, r01, r02 = R[..., 0, 0], R[..., 0, 1], R[..., 0, 2]
    r10, r11, r12 = R[..., 1, 0], R[..., 1, 1], R[..., 1, 2]
    r20, r21, r22 = R[..., 2, 0], R[..., 2, 1], R[..., 2, 2]

    # Four candidate unnormalized quaternions (all valid up to sign; pick largest diagonal)
    q0 = torch.stack(
        [1.0 + r00 + r11 + r22, r21 - r12, r02 - r20, r10 - r01], dim=-1
    )
    q1 = torch.stack(
        [r21 - r12, 1.0 + r00 - r11 - r22, r01 + r10, r02 + r20], dim=-1
    )
    q2 = torch.stack(
        [r02 - r20, r01 + r10, 1.0 - r00 + r11 - r22, r12 + r21], dim=-1
    )
    q3 = torch.stack(
        [r10 - r01, r02 + r20, r12 + r21, 1.0 - r00 - r11 + r22], dim=-1
    )

    cands = torch.stack([q0, q1, q2, q3], dim=-2)  # (..., 4, 4)
    norms_sq = (cands * cands).sum(dim=-1)          # (..., 4)
    best = torch.argmax(norms_sq, dim=-1)           # (...)
    idx = best.unsqueeze(-1).unsqueeze(-1).expand(*best.shape, 1, 4)
    q_best = torch.gather(cands, dim=-2, index=idx).squeeze(-2)
    q_norm = torch.sqrt((q_best * q_best).sum(dim=-1, keepdim=True) + 1e-12)
    return q_best / q_norm


class DofbotDiffFK(nn.Module):
    """Differentiable serial-chain Forward Kinematics parsed from a MuJoCo MjModel."""

    def __init__(
        self,
        body_pos: np.ndarray,
        body_rot: np.ndarray,
        has_joint: list[bool],
        jnt_pos: np.ndarray,
        jnt_axis: np.ndarray,
        jnt_qpos_idx: list[int],
        ee_local_pos: np.ndarray,
        ee_local_rot: np.ndarray | None = None,
    ) -> None:
        super().__init__()
        self.num_links = len(has_joint)
        self.has_joint = list(has_joint)
        self.jnt_qpos_idx = list(jnt_qpos_idx)

        self.register_buffer("body_pos", torch.as_tensor(body_pos, dtype=torch.float32))
        self.register_buffer("body_rot", torch.as_tensor(body_rot, dtype=torch.float32))
        self.register_buffer("jnt_pos", torch.as_tensor(jnt_pos, dtype=torch.float32))
        self.register_buffer("jnt_axis", torch.as_tensor(jnt_axis, dtype=torch.float32))
        self.register_buffer("ee_local_pos", torch.as_tensor(ee_local_pos, dtype=torch.float32))
        rot_ee = np.eye(3, dtype=np.float32) if ee_local_rot is None else ee_local_rot
        self.register_buffer("ee_local_rot", torch.as_tensor(rot_ee, dtype=torch.float32))

    @classmethod
    def from_mjmodel(
        cls,
        model: mujoco.MjModel,
        ee_site_name: str = "ee_site",
        root_body_name: str | None = None,
    ) -> DofbotDiffFK:
        """Build exact kinematic chain from ``root_body_name`` (or worldbody) to ``ee_site_name``.

        Automatically resolves prefixed names (e.g. ``robot/ee_site`` in mjlab) when an exact
        match is not found, and assigns 0-based sequential indices to hinge joints along the chain.
        """
        site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, ee_site_name)
        if site_id < 0:
            matches = [
                i
                for i in range(model.nsite)
                if (model.site(i).name or "").endswith(f"/{ee_site_name}")
            ]
            if len(matches) == 1:
                site_id = matches[0]
            else:
                raise ValueError(
                    f"Site '{ee_site_name}' not found uniquely in MuJoCo model (matches={matches})."
                )

        stop_bid = 0
        if root_body_name is not None:
            stop_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, root_body_name)
            if stop_bid < 0:
                bmatches = [
                    i
                    for i in range(model.nbody)
                    if (model.body(i).name or "").endswith(f"/{root_body_name}")
                ]
                if len(bmatches) == 1:
                    stop_bid = bmatches[0]
                else:
                    raise ValueError(
                        f"Root body '{root_body_name}' not found uniquely in MuJoCo model."
                    )

        # Trace ancestor chain from site's body back to stop_bid (exclusive)
        chain: list[int] = []
        bid = int(model.site_bodyid[site_id])
        while bid != stop_bid and bid != 0:
            chain.append(bid)
            bid = int(model.body_parentid[bid])
        chain.reverse()

        body_pos_list: list[np.ndarray] = []
        body_rot_list: list[np.ndarray] = []
        has_joint: list[bool] = []
        jnt_pos_list: list[np.ndarray] = []
        jnt_axis_list: list[np.ndarray] = []
        jnt_qpos_idx: list[int] = []

        seq_jnt = 0
        for b in chain:
            body_pos_list.append(model.body_pos[b].astype(np.float32))
            body_rot_list.append(_quat_wxyz_to_rotmat_np(model.body_quat[b]))

            jnum = int(model.body_jntnum[b])
            if jnum == 0:
                has_joint.append(False)
                jnt_pos_list.append(np.zeros(3, dtype=np.float32))
                jnt_axis_list.append(np.array([0.0, 0.0, 1.0], dtype=np.float32))
                jnt_qpos_idx.append(-1)
            elif jnum == 1:
                jid = int(model.body_jntadr[b])
                if model.jnt_type[jid] != mujoco.mjtJoint.mjJNT_HINGE:
                    raise ValueError(
                        f"DofbotDiffFK only supports fixed-base hinge chains; "
                        f"body id {b} has joint type {model.jnt_type[jid]}."
                    )
                axis = model.jnt_axis[jid].astype(np.float32)
                axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
                has_joint.append(True)
                jnt_pos_list.append(model.jnt_pos[jid].astype(np.float32))
                jnt_axis_list.append(axis)
                jnt_qpos_idx.append(seq_jnt)
                seq_jnt += 1
            else:
                raise ValueError(f"Expected at most 1 joint per link; body id {b} has {jnum}.")

        return cls(
            body_pos=np.stack(body_pos_list, axis=0),
            body_rot=np.stack(body_rot_list, axis=0),
            has_joint=has_joint,
            jnt_pos=np.stack(jnt_pos_list, axis=0),
            jnt_axis=np.stack(jnt_axis_list, axis=0),
            jnt_qpos_idx=jnt_qpos_idx,
            ee_local_pos=model.site_pos[site_id].astype(np.float32),
            ee_local_rot=_quat_wxyz_to_rotmat_np(model.site_quat[site_id]),
        )

    def forward_pose(
        self,
        q: torch.Tensor,
        qd: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """Compute end-effector position, optional linear velocity, and unit quaternion [w,x,y,z].

        Args:
          q:  (..., >=5) arm joint angles in radians (extra trailing dims like gripper are ignored).
          qd: (..., >=5) arm joint angular velocities in rad/s (optional).

        Returns:
          (ee_pos, ee_vel, ee_quat) with shapes (..., 3), (..., 3) or None, and (..., 4).
        """
        batch_shape = q.shape[:-1]
        dtype = q.dtype
        device = q.device

        p = torch.zeros((*batch_shape, 3), dtype=dtype, device=device)
        R = torch.eye(3, dtype=dtype, device=device).expand(*batch_shape, 3, 3)

        compute_vel = qd is not None
        if compute_vel:
            v = torch.zeros((*batch_shape, 3), dtype=dtype, device=device)
            w = torch.zeros((*batch_shape, 3), dtype=dtype, device=device)

        for i in range(self.num_links):
            bpos = self.body_pos[i].to(dtype=dtype)
            brot = self.body_rot[i].to(dtype=dtype)

            offset_w = torch.matmul(R, bpos.unsqueeze(-1)).squeeze(-1)
            p_b0 = p + offset_w
            R_b0 = torch.matmul(R, brot)

            if self.has_joint[i]:
                q_idx = self.jnt_qpos_idx[i]
                jpos = self.jnt_pos[i].to(dtype=dtype)
                jaxis = self.jnt_axis[i].to(dtype=dtype)

                j_offset_w = torch.matmul(R_b0, jpos.unsqueeze(-1)).squeeze(-1)
                p_j = p_b0 + j_offset_w
                a_w = torch.matmul(R_b0, jaxis.unsqueeze(-1)).squeeze(-1)

                R_j = _axis_angle_to_rotmat(jaxis, q[..., q_idx])
                R_b = torch.matmul(R_b0, R_j)
                p_b = p_j - torch.matmul(R_b, jpos.unsqueeze(-1)).squeeze(-1)

                if compute_vel:
                    assert qd is not None
                    v_j = v + torch.linalg.cross(w, p_j - p, dim=-1)
                    w_b = w + a_w * qd[..., q_idx].unsqueeze(-1)
                    v_b = v_j + torch.linalg.cross(w_b, p_b - p_j, dim=-1)
                    v, w = v_b, w_b
            else:
                p_b, R_b = p_b0, R_b0
                if compute_vel:
                    v = v + torch.linalg.cross(w, offset_w, dim=-1)

            p, R = p_b, R_b

        r_ee = torch.matmul(R, self.ee_local_pos.to(dtype=dtype).unsqueeze(-1)).squeeze(-1)
        ee_pos = p + r_ee
        R_ee = torch.matmul(R, self.ee_local_rot.to(dtype=dtype))
        ee_quat = _rotmat_to_quat_wxyz(R_ee)
        if compute_vel:
            ee_vel = v + torch.linalg.cross(w, r_ee, dim=-1)
            return ee_pos, ee_vel, ee_quat
        return ee_pos, None, ee_quat

    def forward(
        self,
        q: torch.Tensor,
        qd: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Compute world-frame end-effector position (and velocity if ``qd`` is provided)."""
        ee_pos, ee_vel, _ = self.forward_pose(q, qd)
        return ee_pos, ee_vel

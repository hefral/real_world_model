#pragma once

#include "dofbot_rt/constants.hpp"

namespace dofbot_rt {

struct EePose {
  Vec3f pos;   // Base frame XYZ in meters
  Vec4f quat;  // Unit quaternion [w, x, y, z]
};

// Exact DOFBOT 5-DOF Forward Kinematics matching mujoco_sim/dofbot.xml & rl/DEPLOY.md §4.3
EePose compute_dofbot_fk(const Vec6f& q_rad);

// Exact 3D axis-angle rotation error taking q_curr -> q_des (rad), quaternions in [w, x, y, z]
Vec3f quat_error_axis_angle(const Vec4f& q_curr, const Vec4f& q_des);

// Scalar orientation error magnitude in degrees
float quat_error_deg(const Vec4f& q_curr, const Vec4f& q_des);

}  // namespace dofbot_rt

#include "dofbot_rt/kinematics.hpp"

#include <cmath>

namespace dofbot_rt {
namespace {

struct Mat3d {
  double m[3][3];
};

struct Vec3d {
  double x, y, z;
};

struct FkLink {
  Vec3d pos;
  double qw, qx, qy, qz;
  int joint_idx;  // -1 for fixed link/site, 0..4 for revolute joints
};

// Exact chain extracted from mujoco_sim/dofbot.xml (rl/DEPLOY.md §4.3)
constexpr FkLink kFkChain[7] = {
    {{0.0, 0.0, 0.0005}, 1.0, 0.0, 0.0, 0.0, -1},
    {{0.0, 0.0, 0.06605}, 0.999985, -0.005402, 0.0, 0.0, 0},
    {{0.0, -0.000319, 0.04145}, 0.707105, 0.0, 0.707108, 0.0, 1},
    {{-0.08285, 0.0, 0.0}, 1.0, 0.0, 0.0, 0.0, 2},
    {{-0.08285, 0.0, 0.0}, 0.999991, 0.0, 0.0, 0.004154, 3},
    {{-0.07385, -0.001, 0.0}, 0.707388, 0.0, -0.706825, 0.0, 4},
    {{0.0, 0.0, 0.0875}, 1.0, 0.0, 0.0, 0.0, -1},
};

Mat3d mat3_identity() {
  return {{{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}}};
}

Mat3d quat_to_rotmat(double w, double x, double y, double z) {
  Mat3d R;
  R.m[0][0] = 1.0 - 2.0 * (y * y + z * z);
  R.m[0][1] = 2.0 * (x * y - z * w);
  R.m[0][2] = 2.0 * (x * z + y * w);

  R.m[1][0] = 2.0 * (x * y + z * w);
  R.m[1][1] = 1.0 - 2.0 * (x * x + z * z);
  R.m[1][2] = 2.0 * (y * z - x * w);

  R.m[2][0] = 2.0 * (x * z - y * w);
  R.m[2][1] = 2.0 * (y * z + x * w);
  R.m[2][2] = 1.0 - 2.0 * (x * x + y * y);
  return R;
}

Mat3d mat3_mul(const Mat3d& A, const Mat3d& B) {
  Mat3d C{};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      C.m[i][j] = A.m[i][0] * B.m[0][j] + A.m[i][1] * B.m[1][j] + A.m[i][2] * B.m[2][j];
    }
  }
  return C;
}

Vec3d mat3_mul_vec(const Mat3d& R, const Vec3d& v) {
  return {
      R.m[0][0] * v.x + R.m[0][1] * v.y + R.m[0][2] * v.z,
      R.m[1][0] * v.x + R.m[1][1] * v.y + R.m[1][2] * v.z,
      R.m[2][0] * v.x + R.m[2][1] * v.y + R.m[2][2] * v.z,
  };
}

Vec4f rotmat_to_quat_wxyz(const Mat3d& R) {
  double qw, qx, qy, qz;
  double tr = R.m[0][0] + R.m[1][1] + R.m[2][2];
  if (tr > 0.0) {
    double s = 2.0 * std::sqrt(tr + 1.0);
    qw = 0.25 * s;
    qx = (R.m[2][1] - R.m[1][2]) / s;
    qy = (R.m[0][2] - R.m[2][0]) / s;
    qz = (R.m[1][0] - R.m[0][1]) / s;
  } else if (R.m[0][0] > R.m[1][1] && R.m[0][0] > R.m[2][2]) {
    double s = 2.0 * std::sqrt(1.0 + R.m[0][0] - R.m[1][1] - R.m[2][2]);
    qw = (R.m[2][1] - R.m[1][2]) / s;
    qx = 0.25 * s;
    qy = (R.m[0][1] + R.m[1][0]) / s;
    qz = (R.m[0][2] + R.m[2][0]) / s;
  } else if (R.m[1][1] > R.m[2][2]) {
    double s = 2.0 * std::sqrt(1.0 + R.m[1][1] - R.m[0][0] - R.m[2][2]);
    qw = (R.m[0][2] - R.m[2][0]) / s;
    qx = (R.m[0][1] + R.m[1][0]) / s;
    qy = 0.25 * s;
    qz = (R.m[1][2] + R.m[2][1]) / s;
  } else {
    double s = 2.0 * std::sqrt(1.0 + R.m[2][2] - R.m[0][0] - R.m[1][1]);
    qw = (R.m[1][0] - R.m[0][1]) / s;
    qx = (R.m[0][2] + R.m[2][0]) / s;
    qy = (R.m[1][2] + R.m[2][1]) / s;
    qz = 0.25 * s;
  }
  double norm = std::sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
  if (norm < 1e-12) norm = 1.0;
  return {
      static_cast<float>(qw / norm),
      static_cast<float>(qx / norm),
      static_cast<float>(qy / norm),
      static_cast<float>(qz / norm),
  };
}

}  // namespace

EePose compute_dofbot_fk(const Vec6f& q_rad) {
  Vec3d p{0.0, 0.0, 0.0};
  Mat3d R = mat3_identity();

  for (int i = 0; i < 7; ++i) {
    const FkLink& link = kFkChain[i];
    Vec3d dp = mat3_mul_vec(R, link.pos);
    p.x += dp.x;
    p.y += dp.y;
    p.z += dp.z;

    R = mat3_mul(R, quat_to_rotmat(link.qw, link.qx, link.qy, link.qz));

    if (link.joint_idx >= 0) {
      double angle = static_cast<double>(q_rad[link.joint_idx]);
      double c = std::cos(angle);
      double s = std::sin(angle);
      Mat3d Rz{{{c, -s, 0.0}, {s, c, 0.0}, {0.0, 0.0, 1.0}}};
      R = mat3_mul(R, Rz);
    }
  }

  EePose pose;
  pose.pos = {static_cast<float>(p.x), static_cast<float>(p.y), static_cast<float>(p.z)};
  pose.quat = rotmat_to_quat_wxyz(R);
  return pose;
}

Vec3f quat_error_axis_angle(const Vec4f& q_curr, const Vec4f& q_des) {
  double w1 = q_des[0], x1 = q_des[1], y1 = q_des[2], z1 = q_des[3];
  double w2 = q_curr[0], x2 = -q_curr[1], y2 = -q_curr[2], z2 = -q_curr[3];

  double qw = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2;
  double qx = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2;
  double qy = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2;
  double qz = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2;

  if (qw < 0.0) {
    qw = -qw;
    qx = -qx;
    qy = -qy;
    qz = -qz;
  }

  double sin_half = std::sqrt(qx * qx + qy * qy + qz * qz);
  if (sin_half < 1e-6) {
    return {0.0f, 0.0f, 0.0f};
  }
  double angle = 2.0 * std::atan2(sin_half, clampd(qw, -1.0, 1.0));
  double scale = angle / sin_half;
  return {
      static_cast<float>(qx * scale),
      static_cast<float>(qy * scale),
      static_cast<float>(qz * scale),
  };
}

float quat_error_deg(const Vec4f& q_curr, const Vec4f& q_des) {
  Vec3f aa = quat_error_axis_angle(q_curr, q_des);
  float rad = std::sqrt(aa[0] * aa[0] + aa[1] * aa[1] + aa[2] * aa[2]);
  return rad * kRad2DegF;
}

}  // namespace dofbot_rt

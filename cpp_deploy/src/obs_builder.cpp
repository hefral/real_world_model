#include "dofbot_rt/obs_builder.hpp"

#include <cmath>

namespace dofbot_rt {

ObsBuilder::ObsBuilder(float dt) : dt_(dt) {
  reset();
}

void ObsBuilder::reset() {
  initialized_ = false;
  Vec6f zero{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (int h = 0; h < kHistoryLen; ++h) {
    q_hist_[h] = zero;
    qdes_hist_[h] = zero;
    act_hist_[h] = zero;
  }
  prev_q_rad_ = zero;
  prev_qdes_rad_ = zero;
}

void ObsBuilder::build(const Vec6f& servo_meas_deg,
                       const Vec6f& servo_des_deg,
                       ObsVec& out_obs,
                       ObsStepInfo* out_info) {
  Vec6f q_meas = deg_to_unified_rad(servo_meas_deg);
  Vec6f q_des = deg_to_unified_rad(servo_des_deg);

  Vec6f q_norm{};
  Vec6f qdes_norm{};
  for (int i = 0; i < kNumJoints; ++i) {
    q_norm[i] = (q_meas[i] - kQMid[i]) / kQHalf[i];
    qdes_norm[i] = (q_des[i] - kQMid[i]) / kQHalf[i];
  }

  if (!initialized_) {
    // Cold-start fill matching mjlab CircularBuffer (rl/DEPLOY.md §4.2)
    Vec6f zero{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int h = 0; h < kHistoryLen; ++h) {
      q_hist_[h] = q_norm;
      qdes_hist_[h] = qdes_norm;
      act_hist_[h] = zero;
    }
    prev_q_rad_ = q_meas;
    prev_qdes_rad_ = q_des;
    initialized_ = true;
  } else {
    // Shift left (oldest->newest: index 0 is t-3, index 3 is t)
    for (int h = 0; h < kHistoryLen - 1; ++h) {
      q_hist_[h] = q_hist_[h + 1];
      qdes_hist_[h] = qdes_hist_[h + 1];
    }
    q_hist_[kHistoryLen - 1] = q_norm;
    qdes_hist_[kHistoryLen - 1] = qdes_norm;
  }

  // Strictly causal finite-difference velocities
  Vec6f qd_fd{};
  Vec6f qd_des_causal{};
  const float inv_dt = 1.0f / dt_;
  for (int i = 0; i < kNumJoints; ++i) {
    qd_fd[i] = clampf(((q_meas[i] - prev_q_rad_[i]) * inv_dt) / 4.0f, -3.0f, 3.0f);
    qd_des_causal[i] = clampf(((q_des[i] - prev_qdes_rad_[i]) * inv_dt) / 4.0f, -2.0f, 2.0f);
  }
  prev_q_rad_ = q_meas;
  prev_qdes_rad_ = q_des;

  // Joint error & FK-based EE pose error
  Vec6f q_err{};
  for (int i = 0; i < kNumJoints; ++i) {
    q_err[i] = q_des[i] - q_meas[i];
  }

  EePose ee_meas = compute_dofbot_fk(q_meas);
  EePose ee_des = compute_dofbot_fk(q_des);
  Vec3f ee_pos_err = {
      ee_des.pos[0] - ee_meas.pos[0],
      ee_des.pos[1] - ee_meas.pos[1],
      ee_des.pos[2] - ee_meas.pos[2],
  };
  Vec3f ee_ori_err = quat_error_axis_angle(ee_meas.quat, ee_des.quat);

  // Assemble exact 96-dim observation vector (rl/DEPLOY.md §4.1)
  int offset = 0;
  // [0:24] servo_pos_norm (t-3 .. t)
  for (int h = 0; h < kHistoryLen; ++h) {
    for (int j = 0; j < kNumJoints; ++j) {
      out_obs[offset++] = q_hist_[h][j];
    }
  }
  // [24:30] servo_vel_fd
  for (int j = 0; j < kNumJoints; ++j) {
    out_obs[offset++] = qd_fd[j];
  }
  // [30:36] servo_pos_err
  for (int j = 0; j < kNumJoints; ++j) {
    out_obs[offset++] = q_err[j];
  }
  // [36:60] servo_pos_des_norm (t-3 .. t)
  for (int h = 0; h < kHistoryLen; ++h) {
    for (int j = 0; j < kNumJoints; ++j) {
      out_obs[offset++] = qdes_hist_[h][j];
    }
  }
  // [60:66] servo_vel_des_causal
  for (int j = 0; j < kNumJoints; ++j) {
    out_obs[offset++] = qd_des_causal[j];
  }
  // [66:69] ee_pos_err
  for (int k = 0; k < 3; ++k) {
    out_obs[offset++] = ee_pos_err[k];
  }
  // [69:72] ee_ori_err
  for (int k = 0; k < 3; ++k) {
    out_obs[offset++] = ee_ori_err[k];
  }
  // [72:96] actions history (a(t-4) .. a(t-1))
  for (int h = 0; h < kHistoryLen; ++h) {
    for (int j = 0; j < kNumJoints; ++j) {
      out_obs[offset++] = act_hist_[h][j];
    }
  }

  if (out_info) {
    out_info->q_meas_rad = q_meas;
    out_info->q_des_rad = q_des;
    out_info->ee_meas = ee_meas;
    out_info->ee_des = ee_des;
    out_info->ee_pos_err = ee_pos_err;
    out_info->ee_ori_err = ee_ori_err;
    float ori_rad = std::sqrt(ee_ori_err[0] * ee_ori_err[0] +
                              ee_ori_err[1] * ee_ori_err[1] +
                              ee_ori_err[2] * ee_ori_err[2]);
    out_info->ori_err_deg = ori_rad * kRad2DegF;
  }
}

void ObsBuilder::push_action(const Vec6f& a_clipped) {
  for (int h = 0; h < kHistoryLen - 1; ++h) {
    act_hist_[h] = act_hist_[h + 1];
  }
  act_hist_[kHistoryLen - 1] = a_clipped;
}

}  // namespace dofbot_rt

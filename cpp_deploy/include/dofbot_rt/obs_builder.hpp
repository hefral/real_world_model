#pragma once

#include <array>

#include "dofbot_rt/constants.hpp"
#include "dofbot_rt/kinematics.hpp"

namespace dofbot_rt {

struct ObsStepInfo {
  Vec6f q_meas_rad{};
  Vec6f q_des_rad{};
  EePose ee_meas{};
  EePose ee_des{};
  Vec3f ee_pos_err{};
  Vec3f ee_ori_err{};
  float ori_err_deg = 0.0f;
};

// Strictly causal 96-dim observation assembler matching rl/DEPLOY.md §4.1-§4.4 bit-for-bit.
class ObsBuilder {
 public:
  explicit ObsBuilder(float dt = kDefaultDt);

  void reset();
  void set_dt(float dt) { dt_ = dt; }
  float dt() const { return dt_; }

  // Build the 96-dim observation from current measured and desired servo angles [S1..S6 deg].
  // Note: push_action(a_clipped) MUST be called right after policy inference for step t+1.
  void build(const Vec6f& servo_meas_deg,
             const Vec6f& servo_des_deg,
             ObsVec& out_obs,
             ObsStepInfo* out_info = nullptr);

  // Push clipped residual action a_t in [-1, 1] into the 4-frame action history buffer.
  void push_action(const Vec6f& a_clipped);

 private:
  float dt_ = kDefaultDt;
  bool initialized_ = false;

  // Fixed oldest->newest queues of length 4 (index 0 = oldest, index 3 = newest)
  std::array<Vec6f, kHistoryLen> q_hist_{};
  std::array<Vec6f, kHistoryLen> qdes_hist_{};
  std::array<Vec6f, kHistoryLen> act_hist_{};

  Vec6f prev_q_rad_{};
  Vec6f prev_qdes_rad_{};
};

}  // namespace dofbot_rt

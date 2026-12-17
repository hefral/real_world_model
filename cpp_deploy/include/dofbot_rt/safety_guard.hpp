#pragma once

#include <string>

#include "dofbot_rt/constants.hpp"

namespace dofbot_rt {

struct SafetyConfig {
  Vec6f soft_min_deg = {0.0f, 15.0f, 10.0f, 10.0f, 0.0f, 20.0f};
  Vec6f soft_max_deg = {180.0f, 165.0f, 170.0f, 170.0f, 270.0f, 160.0f};
  Vec6f home_deg = {90.0f, 90.0f, 90.0f, 90.0f, 90.0f, 90.0f};
  bool enforce_soft_limits = true;

  // Max allowed single-step command jump (deg) at 50 Hz before triggering hold/abort
  float max_step_jump_deg = 15.0f;
  // Max consecutive full-frame I2C read failures before aborting loop
  int max_consecutive_read_errors = 5;
};

struct GuardResult {
  Vec6f safe_cmd_deg{};
  bool clamped = false;
  bool jump_limited = false;
  bool emergency_stop = false;
  std::string reason;
};

class SafetyGuard {
 public:
  SafetyGuard() = default;
  explicit SafetyGuard(const SafetyConfig& cfg) : cfg_(cfg) {}

  // Load soft_min / soft_max / home from runtime_data/calibration.json if available.
  bool load_from_calibration_json(const std::string& json_path);

  const SafetyConfig& config() const { return cfg_; }
  void reset(const Vec6f& initial_deg);

  // Apply soft limits + single-step jump protection to candidate servo_cmd_deg.
  GuardResult filter_command(const Vec6f& candidate_cmd_deg);

  // Track I2C read health; returns true if error threshold exceeded.
  bool record_read_health(bool any_axis_failed, bool all_axes_failed);

 private:
  SafetyConfig cfg_{};
  bool has_prev_cmd_ = false;
  Vec6f prev_cmd_deg_{};
  int consecutive_all_fail_ = 0;
};

}  // namespace dofbot_rt

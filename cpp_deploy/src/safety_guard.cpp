#include "dofbot_rt/safety_guard.hpp"

#include <cmath>
#include <fstream>
#include <regex>
#include <sstream>

namespace dofbot_rt {

bool SafetyGuard::load_from_calibration_json(const std::string& json_path) {
  std::ifstream fin(json_path);
  if (!fin.is_open()) {
    return false;
  }
  std::ostringstream ss;
  ss << fin.rdbuf();
  std::string text = ss.str();

  // Lightweight parse for joints[1..6] soft_min, soft_max, home without external JSON lib
  std::regex joint_re(
      "\"id\"\\s*:\\s*([1-6])[^\\}]*?"
      "\"soft_min\"\\s*:\\s*(-?[0-9]+(?:\\.[0-9]+)?)[^\\}]*?"
      "\"soft_max\"\\s*:\\s*(-?[0-9]+(?:\\.[0-9]+)?)[^\\}]*?"
      "\"home\"\\s*:\\s*(-?[0-9]+(?:\\.[0-9]+)?)");

  auto begin = std::sregex_iterator(text.begin(), text.end(), joint_re);
  auto end = std::sregex_iterator();
  int found = 0;
  for (auto it = begin; it != end; ++it) {
    int id = std::stoi((*it)[1].str());
    if (id >= 1 && id <= 6) {
      cfg_.soft_min_deg[id - 1] = std::stof((*it)[2].str());
      cfg_.soft_max_deg[id - 1] = std::stof((*it)[3].str());
      cfg_.home_deg[id - 1] = std::stof((*it)[4].str());
      found++;
    }
  }
  return found == 6;
}

void SafetyGuard::reset(const Vec6f& initial_deg) {
  prev_cmd_deg_ = initial_deg;
  has_prev_cmd_ = true;
  consecutive_all_fail_ = 0;
}

GuardResult SafetyGuard::filter_command(const Vec6f& candidate_cmd_deg) {
  GuardResult res;
  res.safe_cmd_deg = candidate_cmd_deg;

  // 1. Hardware + Soft limits
  for (int i = 0; i < kNumJoints; ++i) {
    float hw_lo = 0.0f;
    float hw_hi = (i == 4) ? 270.0f : 180.0f;
    float lo = cfg_.enforce_soft_limits ? std::max(hw_lo, cfg_.soft_min_deg[i]) : hw_lo;
    float hi = cfg_.enforce_soft_limits ? std::min(hw_hi, cfg_.soft_max_deg[i]) : hw_hi;
    float c = clampf(res.safe_cmd_deg[i], lo, hi);
    if (std::fabs(c - res.safe_cmd_deg[i]) > 1e-4f) {
      res.clamped = true;
    }
    res.safe_cmd_deg[i] = c;
  }

  // 2. Single-step slew-rate protection (per-joint clamp, never deadlock-latches!)
  if (has_prev_cmd_ && cfg_.max_step_jump_deg > 0.0f) {
    for (int i = 0; i < kNumJoints; ++i) {
      float diff = res.safe_cmd_deg[i] - prev_cmd_deg_[i];
      if (std::fabs(diff) > cfg_.max_step_jump_deg) {
        res.jump_limited = true;
        float clamped_diff = (diff > 0.0f) ? cfg_.max_step_jump_deg : -cfg_.max_step_jump_deg;
        res.safe_cmd_deg[i] = prev_cmd_deg_[i] + clamped_diff;
        res.reason = "Single-step slew-clamped > " + std::to_string(cfg_.max_step_jump_deg) +
                     " deg on joint S" + std::to_string(i + 1) + " (delta=" +
                     std::to_string(diff) + " deg)";
      }
    }
  }

  prev_cmd_deg_ = res.safe_cmd_deg;
  has_prev_cmd_ = true;
  return res;
}

bool SafetyGuard::record_read_health(bool /*any_axis_failed*/, bool all_axes_failed) {
  if (all_axes_failed) {
    consecutive_all_fail_++;
  } else {
    consecutive_all_fail_ = 0;
  }
  return consecutive_all_fail_ >= cfg_.max_consecutive_read_errors;
}

}  // namespace dofbot_rt

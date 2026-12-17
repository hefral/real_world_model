#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "dofbot_rt/constants.hpp"

namespace dofbot_rt {

struct LogRecord {
  int step = 0;
  float t = 0.0f;
  double t_wall_s = 0.0;
  float loop_dt_ms = 0.0f;
  float t_read_ms = 0.0f;
  float t_infer_ms = 0.0f;
  float t_write_ms = 0.0f;

  Vec6f q_des_deg{};
  Vec6f q_actual_deg{};
  Vec6f q_cmd_deg{};
  Vec6f raw_action{};
  Vec6i raw_pos_meas{};
  Vec6i raw_pos_cmd{};
  Vec6b read_valid{};
  bool clamped_flag = false;

  Vec3f ee_pos_des{};
  Vec3f ee_pos_actual{};
  Vec4f ee_quat_des{};
  Vec4f ee_quat_actual{};
  float ori_err_deg = 0.0f;
};

// Zero-disk-IO preallocated in-memory logger for 50 Hz closed-loop operation.
// Flush to CSV only after control loop finishes (convert to .npz via tools/csv_to_npz.py).
class TrajectoryLogger {
 public:
  explicit TrajectoryLogger(size_t reserve_steps = 1000);

  void clear();
  void reserve(size_t steps);
  void push(const LogRecord& rec);
  size_t size() const { return records_.size(); }

  bool save_csv(const std::string& csv_path, std::string* err_msg = nullptr) const;

 private:
  std::vector<LogRecord> records_;
};

}  // namespace dofbot_rt

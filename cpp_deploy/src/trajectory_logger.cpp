#include "dofbot_rt/trajectory_logger.hpp"

#include <fstream>
#include <iomanip>

namespace dofbot_rt {

TrajectoryLogger::TrajectoryLogger(size_t reserve_steps) {
  records_.reserve(reserve_steps);
}

void TrajectoryLogger::clear() {
  records_.clear();
}

void TrajectoryLogger::reserve(size_t steps) {
  records_.reserve(steps);
}

void TrajectoryLogger::push(const LogRecord& rec) {
  records_.push_back(rec);
}

bool TrajectoryLogger::save_csv(const std::string& csv_path, std::string* err_msg) const {
  std::ofstream fout(csv_path);
  if (!fout.is_open()) {
    if (err_msg) *err_msg = "Failed to open CSV for writing: " + csv_path;
    return false;
  }

  fout << "step,t,t_wall_s,loop_dt_ms,t_read_ms,t_infer_ms,t_write_ms";
  for (int i = 0; i < 6; ++i) fout << ",q_des_deg_" << i;
  for (int i = 0; i < 6; ++i) fout << ",q_actual_deg_" << i;
  for (int i = 0; i < 6; ++i) fout << ",q_cmd_deg_" << i;
  for (int i = 0; i < 6; ++i) fout << ",raw_action_" << i;
  for (int i = 0; i < 6; ++i) fout << ",raw_pos_meas_" << i;
  for (int i = 0; i < 6; ++i) fout << ",raw_pos_cmd_" << i;
  for (int i = 0; i < 6; ++i) fout << ",read_valid_" << i;
  fout << ",clamped_flag";
  for (int i = 0; i < 3; ++i) fout << ",ee_pos_des_" << i;
  for (int i = 0; i < 3; ++i) fout << ",ee_pos_actual_" << i;
  for (int i = 0; i < 4; ++i) fout << ",ee_quat_des_" << i;
  for (int i = 0; i < 4; ++i) fout << ",ee_quat_actual_" << i;
  fout << ",ori_err_deg\n";

  fout << std::fixed << std::setprecision(6);
  for (const auto& r : records_) {
    fout << r.step << "," << r.t << "," << r.t_wall_s << ","
         << r.loop_dt_ms << "," << r.t_read_ms << "," << r.t_infer_ms << "," << r.t_write_ms;
    for (int i = 0; i < 6; ++i) fout << "," << r.q_des_deg[i];
    for (int i = 0; i < 6; ++i) fout << "," << r.q_actual_deg[i];
    for (int i = 0; i < 6; ++i) fout << "," << r.q_cmd_deg[i];
    for (int i = 0; i < 6; ++i) fout << "," << r.raw_action[i];
    for (int i = 0; i < 6; ++i) fout << "," << r.raw_pos_meas[i];
    for (int i = 0; i < 6; ++i) fout << "," << r.raw_pos_cmd[i];
    for (int i = 0; i < 6; ++i) fout << "," << (r.read_valid[i] ? 1 : 0);
    fout << "," << (r.clamped_flag ? 1 : 0);
    for (int i = 0; i < 3; ++i) fout << "," << r.ee_pos_des[i];
    for (int i = 0; i < 3; ++i) fout << "," << r.ee_pos_actual[i];
    for (int i = 0; i < 4; ++i) fout << "," << r.ee_quat_des[i];
    for (int i = 0; i < 4; ++i) fout << "," << r.ee_quat_actual[i];
    fout << "," << r.ori_err_deg << "\n";
  }

  return fout.good();
}

}  // namespace dofbot_rt

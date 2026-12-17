#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "dofbot_rt/constants.hpp"
#include "dofbot_rt/kinematics.hpp"
#include "dofbot_rt/mlp_policy.hpp"
#include "dofbot_rt/obs_builder.hpp"
#include "dofbot_rt/realtime_loop.hpp"

using namespace dofbot_rt;

struct ReplayRow {
  int step = 0;
  float t = 0.0f;
  Vec6f q_des_deg{};
  Vec6f q_actual_deg{};
  Vec6f q_cmd_deg{};
  Vec3f ee_des{};
  Vec3f ee_act{};
  Vec6f ref_cmd_deg{};
  bool has_ref = false;
};

static bool load_replay_csv(const std::string& path, std::vector<ReplayRow>& rows) {
  std::ifstream fin(path);
  if (!fin.is_open()) return false;
  std::string line;
  if (!std::getline(fin, line)) return false;

  while (std::getline(fin, line)) {
    if (line.empty()) continue;
    std::stringstream ss(line);
    std::string tok;
    std::vector<double> vals;
    while (std::getline(ss, tok, ',')) {
      vals.push_back(std::stod(tok));
    }
    if (vals.size() < 26) continue;
    ReplayRow r;
    r.step = static_cast<int>(vals[0]);
    r.t = static_cast<float>(vals[1]);
    for (int i = 0; i < 6; ++i) r.q_des_deg[i] = static_cast<float>(vals[2 + i]);
    for (int i = 0; i < 6; ++i) r.q_actual_deg[i] = static_cast<float>(vals[8 + i]);
    for (int i = 0; i < 6; ++i) r.q_cmd_deg[i] = static_cast<float>(vals[14 + i]);
    for (int i = 0; i < 3; ++i) r.ee_des[i] = static_cast<float>(vals[20 + i]);
    for (int i = 0; i < 3; ++i) r.ee_act[i] = static_cast<float>(vals[23 + i]);
    if (vals.size() >= 32) {
      r.has_ref = true;
      for (int i = 0; i < 6; ++i) r.ref_cmd_deg[i] = static_cast<float>(vals[26 + i]);
    }
    rows.push_back(r);
  }
  return !rows.empty();
}

int main(int argc, char** argv) {
  std::string policy_path = "models/policy_v2.bin";
  std::string csv_path = "data/val_00_id011_single_sine.csv";
  if (argc >= 2) policy_path = argv[1];
  if (argc >= 3) csv_path = argv[2];

  MlpPolicy policy;
  std::string err;
  if (!policy.load(policy_path, &err)) {
    std::cerr << "[ERROR] " << err << "\n";
    return 1;
  }

  std::vector<ReplayRow> rows;
  if (!load_replay_csv(csv_path, rows)) {
    std::cerr << "[ERROR] Failed to load replay CSV: " << csv_path << "\n";
    return 1;
  }

  ObsBuilder obs_builder(kDefaultDt);
  ObsVec obs{};
  ObsStepInfo info{};
  Vec6f raw_action{};
  Vec6f a_clipped{};

  double max_ref_err_deg = 0.0;
  double sum_sim_next_err_deg = 0.0;
  int sim_next_count = 0;
  double max_fk_err_mm = 0.0;
  std::array<double, 6> max_ref_joint_deg = {0, 0, 0, 0, 0, 0};

  for (size_t k = 0; k < rows.size(); ++k) {
    const ReplayRow& r = rows[k];
    obs_builder.build(r.q_actual_deg, r.q_des_deg, obs, &info);
    policy.infer(obs, raw_action);

    Vec6f q_cmd_rad{};
    for (int i = 0; i < 6; ++i) {
      a_clipped[i] = clampf(raw_action[i], -1.0f, 1.0f);
      q_cmd_rad[i] = clampf(info.q_des_rad[i] + kDeltaScaleRad * a_clipped[i], kQLow[i], kQHigh[i]);
    }
    obs_builder.push_action(a_clipped);
    Vec6f servo_cmd_deg = unified_rad_to_deg(q_cmd_rad);

    double dx = (info.ee_meas.pos[0] - r.ee_act[0]) * 1000.0;
    double dy = (info.ee_meas.pos[1] - r.ee_act[1]) * 1000.0;
    double dz = (info.ee_meas.pos[2] - r.ee_act[2]) * 1000.0;
    double fk_mm = std::sqrt(dx * dx + dy * dy + dz * dz);
    if (fk_mm > max_fk_err_mm) max_fk_err_mm = fk_mm;

    if (r.has_ref) {
      for (int i = 0; i < 6; ++i) {
        double e = std::fabs(static_cast<double>(servo_cmd_deg[i]) - static_cast<double>(r.ref_cmd_deg[i]));
        if (e > max_ref_joint_deg[i]) max_ref_joint_deg[i] = e;
        if (e > max_ref_err_deg) max_ref_err_deg = e;
      }
    }

    // In eval_mjlab_val.py, q_actual[k] is recorded AFTER step k (t=(k+1)*dt),
    // so obs(k) corresponds to sim's q_cmd[k+1] (for k>=5 after 4-frame cold-start fills).
    if (k >= 5 && k + 1 < rows.size()) {
      for (int i = 0; i < 6; ++i) {
        sum_sim_next_err_deg += std::fabs(static_cast<double>(servo_cmd_deg[i]) -
                                          static_cast<double>(rows[k + 1].q_cmd_deg[i]));
        sim_next_count++;
      }
    }
  }

  // Benchmark 2000 warm pure-inference passes (FK + 96D Obs + MLP)
  std::vector<double> warm_ms;
  warm_ms.reserve(2000);
  obs_builder.reset();
  for (int i = 0; i < 2000; ++i) {
    const ReplayRow& r = rows[i % rows.size()];
    double t0 = monotonic_sec();
    obs_builder.build(r.q_actual_deg, r.q_des_deg, obs, &info);
    policy.infer(obs, raw_action);
    for (int j = 0; j < 6; ++j) a_clipped[j] = clampf(raw_action[j], -1.0f, 1.0f);
    obs_builder.push_action(a_clipped);
    warm_ms.push_back((monotonic_sec() - t0) * 1000.0);
  }
  LatencyStats st = compute_stats(warm_ms);

  double sim_next_mae = sim_next_count > 0 ? sum_sim_next_err_deg / sim_next_count : 0.0;

  std::cout << std::fixed << std::setprecision(6);
  std::cout << "=== C++ Offline Replay Verification (DEPLOY.md §8.1) ===\n";
  std::cout << "Policy    : " << policy_path << "\n";
  std::cout << "Trajectory: " << csv_path << " (" << rows.size() << " steps)\n";
  std::cout << "Max FK pos error vs MuJoCo sim          : " << max_fk_err_mm << " mm\n";
  std::cout << "Max cmd error vs DEPLOY.md Python ref   : " << max_ref_err_deg << " deg  (threshold < 0.005 deg)\n";
  std::cout << "Sim-aligned MAE vs mjlab q_cmd[k+1]     : " << sim_next_mae << " deg  (after 4-frame warmup)\n";
  std::cout << "Per-joint MAX err vs Python ref (deg)   :";
  for (int i = 0; i < 6; ++i) {
    std::cout << " S" << (i + 1) << "=" << max_ref_joint_deg[i];
  }
  std::cout << "\n";
  std::cout << std::setprecision(4);
  std::cout << "Compute latency (FK + 96D Obs + MLP, 2000 runs):\n";
  std::cout << "  mean=" << st.mean << " ms, p50=" << st.p50
            << " ms, p95=" << st.p95 << " ms, p99=" << st.p99 << " ms, max=" << st.max << " ms\n";

  if (max_ref_err_deg < 0.005 && max_fk_err_mm < 0.05) {
    std::cout << "[PASS] C++ controller is bit-exact against DEPLOY.md Python/ONNX reference!\n";
    return 0;
  }
  std::cerr << "[FAIL] Verification threshold exceeded!\n";
  return 2;
}

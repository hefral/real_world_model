#include <atomic>
#include <cmath>
#include <csignal>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "dofbot_rt/constants.hpp"
#include "dofbot_rt/i2c_driver.hpp"
#include "dofbot_rt/mlp_policy.hpp"
#include "dofbot_rt/obs_builder.hpp"
#include "dofbot_rt/realtime_loop.hpp"
#include "dofbot_rt/safety_guard.hpp"
#include "dofbot_rt/trajectory_logger.hpp"

using namespace dofbot_rt;

namespace {
std::atomic<bool> g_stop_requested{false};
void handle_sig(int) { g_stop_requested.store(true); }
}  // namespace

static bool load_des_trajectory_csv(const std::string& path,
                                    std::vector<float>& out_t,
                                    std::vector<Vec6f>& out_q_des_deg) {
  std::ifstream fin(path);
  if (!fin.is_open()) return false;
  std::string line;
  if (!std::getline(fin, line)) return false;  // header
  while (std::getline(fin, line)) {
    if (line.empty()) continue;
    std::stringstream ss(line);
    std::string tok;
    std::vector<double> vals;
    while (std::getline(ss, tok, ',')) {
      vals.push_back(std::stod(tok));
    }
    if (vals.size() < 8) continue;
    out_t.push_back(static_cast<float>(vals[1]));
    Vec6f q{};
    for (int i = 0; i < 6; ++i) q[i] = static_cast<float>(vals[2 + i]);
    out_q_des_deg.push_back(q);
  }
  return !out_q_des_deg.empty();
}

static void print_usage(const char* prog) {
  std::cout << "Usage: " << prog << " [options]\n"
            << "  --mode <dry_run|open_loop|ppo>  Control mode (default: dry_run)\n"
            << "  --read-mode <arm5_sync|all6>    Feedback mode (default: arm5_sync for 50Hz zero-drop)\n"
            << "  --policy <path>                 Policy .bin path (default: models/policy_v2.bin)\n"
            << "  --traj <path>                   Reference trajectory .csv\n"
            << "  --calib <path>                  Calibration json (default: ../runtime_data/calibration.json)\n"
            << "  --out <path>                    Output telemetry CSV path (default: out_run.csv)\n"
            << "  --hz <rate>                     Control loop Hz (default: 50.0, must be >= 50.0)\n"
            << "  --settle-us <us>                I2C read settle delay in us (default: 1850 for 200kHz, 1600 for 100kHz)\n"
            << "  --move-time-ms <ms>             Servo interpolation move_time_ms (default: 20)\n"
            << "  --explore-noise <std>           AR(1) smooth Gaussian exploration noise std on arm action [-1,1] (default: 0.0)\n"
            << "  --explore-alpha <val>           AR(1) smoothing factor in [0, 0.98] for exploration noise (default: 0.75)\n"
            << "  --action-scale <val>            Residual action multiplier in ppo/dry_run mode (default: 1.0)\n"
            << "  --seed <int>                    RNG seed for exploration noise (default: 42)\n"
            << "  --mock                          Use mock I2C hardware\n"
            << "  --arm-actuate-real              REQUIRED flag to unlock real servo writes (plus interactive confirm)\n";
}

int main(int argc, char** argv) {
  std::signal(SIGINT, handle_sig);
  std::signal(SIGTERM, handle_sig);

  std::string mode = "dry_run";
  std::string read_mode = "all6";
  std::string policy_path = "models/policy_v2.bin";
  std::string traj_path = "data/val_00_id011_single_sine.csv";
  std::string calib_path = "../runtime_data/calibration.json";
  std::string out_csv = "out_run.csv";
  double loop_hz = 50.0;
  int settle_us = 1850;
  int move_time_ms = 20;
  float explore_noise_std = 0.0f;
  float explore_alpha = 0.75f;
  float action_scale = 1.0f;
  uint32_t rng_seed = 42;
  bool mock_mode = false;
  bool allow_real_actuation = false;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--mode" && i + 1 < argc) mode = argv[++i];
    else if (a == "--read-mode" && i + 1 < argc) read_mode = argv[++i];
    else if (a == "--policy" && i + 1 < argc) policy_path = argv[++i];
    else if (a == "--traj" && i + 1 < argc) traj_path = argv[++i];
    else if (a == "--calib" && i + 1 < argc) calib_path = argv[++i];
    else if (a == "--out" && i + 1 < argc) out_csv = argv[++i];
    else if (a == "--hz" && i + 1 < argc) loop_hz = std::stod(argv[++i]);
    else if (a == "--settle-us" && i + 1 < argc) settle_us = std::stoi(argv[++i]);
    else if (a == "--move-time-ms" && i + 1 < argc) move_time_ms = std::stoi(argv[++i]);
    else if (a == "--explore-noise" && i + 1 < argc) explore_noise_std = std::stof(argv[++i]);
    else if (a == "--explore-alpha" && i + 1 < argc) explore_alpha = std::stof(argv[++i]);
    else if (a == "--action-scale" && i + 1 < argc) action_scale = std::stof(argv[++i]);
    else if (a == "--seed" && i + 1 < argc) rng_seed = static_cast<uint32_t>(std::stoul(argv[++i]));
    else if (a == "--mock") mock_mode = true;
    else if (a == "--arm-actuate-real") allow_real_actuation = true;
    else if (a == "-h" || a == "--help") {
      print_usage(argv[0]);
      return 0;
    }
  }

  if (mode != "dry_run" && mode != "open_loop" && mode != "ppo") {
    std::cerr << "[ERROR] Unknown mode: " << mode << "\n";
    return 1;
  }
  if (read_mode != "arm5_sync" && read_mode != "all6") {
    std::cerr << "[ERROR] Unknown read-mode: " << read_mode << " (use arm5_sync or all6)\n";
    return 1;
  }
  const bool arm5_mode = (read_mode == "arm5_sync");
  const int expected_axes = arm5_mode ? kNumArmJoints : kNumJoints;
  if (loop_hz < 50.0) {
    std::cerr << "[ERROR] Control frequency (" << loop_hz
              << " Hz) must not be lower than policy inference frequency (50.0 Hz)!\n";
    return 1;
  }

  bool real_write = (mode != "dry_run") && !mock_mode;
  if (real_write) {
    if (!allow_real_actuation) {
      std::cerr << "[SAFETY BLOCK] Real robot actuation requires --arm-actuate-real.\n"
                << "Run with --mode dry_run (default) for safe shadow verification.\n";
      return 2;
    }
    std::cout << "====================================================================\n";
    std::cout << " WARNING: REAL PHYSICAL ROBOT ACTUATION REQUESTED (" << mode << ")\n";
    std::cout << " 1. Confirm Web Console (server.app) is STOPPED (no I2C conflict)\n";
    std::cout << " 2. Confirm workspace around DOFBOT is clear\n";
    std::cout << " Type ENABLE_REAL_ROBOT and press Enter to proceed: ";
    std::string confirm;
    if (!std::getline(std::cin, confirm) || confirm != "ENABLE_REAL_ROBOT") {
      std::cout << "[ABORTED] Confirmation mismatch. No motor commands sent.\n";
      return 3;
    }
  }

  MlpPolicy policy;
  std::string err;
  if (mode == "ppo" || mode == "dry_run") {
    if (!policy.load(policy_path, &err)) {
      std::cerr << "[ERROR] " << err << "\n";
      return 1;
    }
  }

  std::vector<float> traj_t;
  std::vector<Vec6f> traj_q_des;
  if (!load_des_trajectory_csv(traj_path, traj_t, traj_q_des)) {
    std::cerr << "[ERROR] Failed to load trajectory CSV: " << traj_path << "\n";
    return 1;
  }

  SafetyGuard guard;
  guard.load_from_calibration_json(calib_path);

  I2cArmDriver driver;
  bool write_enabled = (mode != "dry_run");
  if (!driver.open_bus(1, kI2cAddr, write_enabled, mock_mode, &err)) {
    std::cerr << "[ERROR] " << err << "\n";
    return 1;
  }
  driver.set_read_settle_us(settle_us);
  driver.set_max_retries(2);

  if (mock_mode) {
    driver.mock_set_angles(traj_q_des[0]);
  }

  // Initial read
  ReadFrame init_rf = driver.read_all();
  if (init_rf.valid_count < 6) {
    std::cerr << "[ERROR] Initial 6-axis read incomplete (" << init_rf.valid_count << "/6). Aborting.\n";
    return 1;
  }

  // Smooth pre-positioning to trajectory start q_des[0] (only when actuating!)
  if (write_enabled) {
    std::cout << "[Pre-position] Moving smoothly to trajectory start pose (1200 ms)...\n";
    GuardResult pre = guard.filter_command(traj_q_des[0]);
    if (!driver.write_all_servos(pre.safe_cmd_deg, 1200, nullptr, nullptr, &err)) {
      std::cerr << "[ERROR] Pre-position failed: " << err << "\n";
      return 1;
    }
    sleep_us_monotonic(1350000);
    init_rf = driver.read_all();
  }

  Vec6f last_valid_deg = init_rf.angles_deg;
  float prev_s6_cmd = last_valid_deg[5];
  guard.reset(last_valid_deg);

  ObsBuilder obs_builder(kDefaultDt);  // Policy trained strictly at dt=0.02s (50 Hz)
  TrajectoryLogger logger(traj_q_des.size());

  const int64_t period_ns = static_cast<int64_t>(std::llround(1e9 / loop_hz));
  struct timespec next_tick;
  clock_gettime(CLOCK_MONOTONIC, &next_tick);
  double t0_wall = monotonic_sec();
  double prev_start = t0_wall;

  ObsVec obs{};
  ObsStepInfo info{};
  Vec6f raw_action{};
  Vec6f a_clipped{0, 0, 0, 0, 0, 0};
  Vec6f noise_state{0, 0, 0, 0, 0, 0};
  explore_alpha = clampf(explore_alpha, 0.0f, 0.98f);
  const float noise_innov_std =
      explore_noise_std * std::sqrt(std::max(0.0f, 1.0f - explore_alpha * explore_alpha));
  std::mt19937 rng(rng_seed);
  std::normal_distribution<float> norm_dist(0.0f, 1.0f);

  std::array<int, 6> valid_counts = {0, 0, 0, 0, 0, 0};
  std::array<int, 6> glitch_streak = {0, 0, 0, 0, 0, 0};
  int total_glitches_rejected = 0;
  std::vector<double> dt_hist, read_hist, write_hist;
  dt_hist.reserve(traj_q_des.size());
  read_hist.reserve(traj_q_des.size());
  write_hist.reserve(traj_q_des.size());

  std::cout << "[Run] mode=" << mode << " read_mode=" << read_mode
            << " steps=" << traj_q_des.size()
            << " hz=" << loop_hz << " settle_us=" << settle_us
            << " move_time_ms=" << move_time_ms
            << " action_scale=" << action_scale
            << " explore_noise=" << explore_noise_std
            << " write_enabled=" << (write_enabled ? "TRUE" : "FALSE") << "\n";

  for (size_t step = 0; step < traj_q_des.size() && !g_stop_requested.load(); ++step) {
    double t_start = monotonic_sec();
    float loop_dt_ms = (step == 0) ? static_cast<float>(1000.0 / loop_hz)
                                   : static_cast<float>((t_start - prev_start) * 1000.0);
    if (step > 0) dt_hist.push_back(loop_dt_ms);
    prev_start = t_start;

    // 1. Read feedback (Option 2: arm5_sync reads S1..S5 synchronously at 50 Hz -> zero FK skew
    //    and >= 6-7 ms post-write margin so STM32 UART TX never drops S1!)
    ReadFrame rf = arm5_mode ? driver.read_arm5() : driver.read_all();
    read_hist.push_back(rf.read_ms);
    bool any_fail = (rf.valid_count < expected_axes);
    bool all_fail = (rf.valid_count == 0);
    if (guard.record_read_health(any_fail, all_fail)) {
      std::cerr << "[SAFETY ABORT] Too many consecutive full I2C read failures!\n";
      break;
    }
    for (int j = 0; j < expected_axes; ++j) {
      if (rf.valid[j]) {
        // Single-frame outlier/EMI spike rejection: a physical DOFBOT servo cannot jump >18 deg in 20 ms
        float step_jump = std::fabs(rf.angles_deg[j] - last_valid_deg[j]);
        if (!mock_mode && step > 0 && step_jump > 18.0f && glitch_streak[j] < 2) {
          glitch_streak[j]++;
          total_glitches_rejected++;
          rf.valid[j] = false;
        } else {
          glitch_streak[j] = 0;
          last_valid_deg[j] = rf.angles_deg[j];
          valid_counts[j]++;
        }
      }
    }
    if (arm5_mode) {
      // First-order gripper estimate (~80ms response time) when S6 is not polled over I2C
      last_valid_deg[5] += 0.25f * (prev_s6_cmd - last_valid_deg[5]);
    }

    // 2. Obs + Policy inference (or open-loop passthrough)
    double t_inf0 = monotonic_sec();
    obs_builder.build(last_valid_deg, traj_q_des[step], obs, &info);
    Vec6f candidate_cmd_deg = traj_q_des[step];

    if (mode == "ppo" || mode == "dry_run") {
      policy.infer(obs, raw_action);
      for (int j = 0; j < 6; ++j) {
        a_clipped[j] = clampf(raw_action[j] * action_scale, -1.0f, 1.0f);
      }
    } else {
      a_clipped.fill(0.0f);
    }

    // Optional AR(1) low-frequency smooth exploration noise on arm joints S1..S5
    // (ramps in smoothly over the first 5 steps; still strictly filtered by SafetyGuard)
    if (explore_noise_std > 0.0f) {
      const float ramp = std::min(1.0f, static_cast<float>(step) / 5.0f);
      for (int j = 0; j < kNumArmJoints; ++j) {
        noise_state[j] = explore_alpha * noise_state[j] + noise_innov_std * norm_dist(rng);
        a_clipped[j] = clampf(a_clipped[j] + ramp * noise_state[j], -1.0f, 1.0f);
      }
    }

    if (mode == "ppo" || mode == "dry_run" || explore_noise_std > 0.0f) {
      Vec6f q_cmd_rad{};
      for (int j = 0; j < 6; ++j) {
        q_cmd_rad[j] = clampf(info.q_des_rad[j] + kDeltaScaleRad * a_clipped[j], kQLow[j], kQHigh[j]);
      }
      obs_builder.push_action(a_clipped);
      candidate_cmd_deg = unified_rad_to_deg(q_cmd_rad);
    } else {
      obs_builder.push_action(a_clipped);
    }
    float t_infer_ms = static_cast<float>((monotonic_sec() - t_inf0) * 1000.0);

    // 3. Safety guardrail + I2C batch write (skipped cleanly in dry_run)
    GuardResult gres = guard.filter_command(candidate_cmd_deg);
    prev_s6_cmd = gres.safe_cmd_deg[5];
    Vec6i raw_cmd{};
    double t_write_ms = 0.0;
    if (write_enabled) {
      driver.write_all_servos(gres.safe_cmd_deg, static_cast<uint16_t>(move_time_ms),
                              &raw_cmd, &t_write_ms, &err);
    } else {
      for (int j = 0; j < 6; ++j) {
        raw_cmd[j] = deg_to_raw_pos(j + 1, gres.safe_cmd_deg[j]);
      }
    }
    write_hist.push_back(t_write_ms);

    // 4. Zero-disk-IO memory log
    LogRecord rec;
    rec.step = static_cast<int>(step);
    rec.t = traj_t[step];
    rec.t_wall_s = t_start - t0_wall;
    rec.loop_dt_ms = loop_dt_ms;
    rec.t_read_ms = static_cast<float>(rf.read_ms);
    rec.t_infer_ms = t_infer_ms;
    rec.t_write_ms = static_cast<float>(t_write_ms);
    rec.q_des_deg = traj_q_des[step];
    rec.q_actual_deg = last_valid_deg;
    rec.q_cmd_deg = gres.safe_cmd_deg;
    rec.raw_action = a_clipped;
    rec.raw_pos_meas = rf.raw_pos;
    rec.raw_pos_cmd = raw_cmd;
    rec.read_valid = rf.valid;
    rec.clamped_flag = gres.clamped || gres.jump_limited;
    rec.ee_pos_des = info.ee_des.pos;
    rec.ee_pos_actual = info.ee_meas.pos;
    rec.ee_quat_des = info.ee_des.quat;
    rec.ee_quat_actual = info.ee_meas.quat;
    rec.ori_err_deg = info.ori_err_deg;
    logger.push(rec);

    // 5. Drift-free monotonic pacing
    add_ns(next_tick, period_ns);
    sleep_until_monotonic(next_tick);
  }

  if (!logger.save_csv(out_csv, &err)) {
    std::cerr << "[ERROR] " << err << "\n";
    return 1;
  }
  LatencyStats st_dt = compute_stats(dt_hist);
  LatencyStats st_rd = compute_stats(read_hist);
  LatencyStats st_wr = compute_stats(write_hist);
  std::cout << std::fixed << std::setprecision(2);
  std::cout << "[Done] Saved " << logger.size() << " steps to " << out_csv << "\n";
  std::cout << "  loop_dt_ms : mean=" << st_dt.mean << " p99=" << st_dt.p99 << " max=" << st_dt.max << "\n";
  std::cout << "  t_read_ms  : mean=" << st_rd.mean << " p99=" << st_rd.p99
            << " | t_write_ms: mean=" << st_wr.mean << "\n";
  std::cout << "  read_valid :";
  for (int j = 0; j < expected_axes; ++j) {
    double pct = logger.size() > 0 ? (100.0 * valid_counts[j] / logger.size()) : 0.0;
    std::cout << " S" << (j + 1) << "=" << pct << "%";
  }
  if (arm5_mode) std::cout << " S6=modeled";
  if (total_glitches_rejected > 0) {
    std::cout << " | glitches_rejected=" << total_glitches_rejected;
  }
  std::cout << "\n";
  return 0;
}

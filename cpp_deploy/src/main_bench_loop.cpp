#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "dofbot_rt/constants.hpp"
#include "dofbot_rt/i2c_driver.hpp"
#include "dofbot_rt/mlp_policy.hpp"
#include "dofbot_rt/obs_builder.hpp"
#include "dofbot_rt/realtime_loop.hpp"
#include "dofbot_rt/safety_guard.hpp"

using namespace dofbot_rt;

// Read-only hardware I2C feedback + shadow closed-loop real-time benchmark.
// GUARANTEED ZERO ACTUATOR WRITES: I2cArmDriver is strictly opened with write_enabled=false!

static void print_usage(const char* prog) {
  std::cout << "Usage: " << prog << " [options]\n"
            << "  --policy <path>            Policy .bin path (default: models/policy_v2.bin)\n"
            << "  --calib <path>             Calibration json (default: ../runtime_data/calibration.json)\n"
            << "  --read-mode <all6|arm5_sync> Read mode for Stage 3 (default: all6)\n"
            << "  --sweep-iters <N>          Frames per settle_us sweep point (default: 60)\n"
            << "  --shadow-iters <N>         Shadow 50Hz closed-loop cycles (default: 250 = 5s)\n"
            << "  --hz <rate>                Target loop frequency in Hz (default: 50.0)\n"
            << "  --settle-us <us>           Override settle_us for shadow loop (default: auto-select)\n"
            << "  --est-write-ms <ms>        Estimated I2C write time (default: 1.85 at 100kHz, 0.95 at 200kHz)\n"
            << "  --mock                     Run with mock I2C device (for local testing)\n";
}

int main(int argc, char** argv) {
  std::string policy_path = "models/policy_v2.bin";
  std::string calib_path = "../runtime_data/calibration.json";
  std::string read_mode = "all6";
  int sweep_iters = 60;
  int shadow_iters = 250;
  double target_hz = 50.0;
  int override_settle_us = -1;
  double est_write_ms = 1.85;
  bool mock_mode = false;

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--policy" && i + 1 < argc) policy_path = argv[++i];
    else if (arg == "--calib" && i + 1 < argc) calib_path = argv[++i];
    else if (arg == "--read-mode" && i + 1 < argc) read_mode = argv[++i];
    else if (arg == "--sweep-iters" && i + 1 < argc) sweep_iters = std::stoi(argv[++i]);
    else if (arg == "--shadow-iters" && i + 1 < argc) shadow_iters = std::stoi(argv[++i]);
    else if (arg == "--hz" && i + 1 < argc) target_hz = std::stod(argv[++i]);
    else if (arg == "--settle-us" && i + 1 < argc) override_settle_us = std::stoi(argv[++i]);
    else if (arg == "--est-write-ms" && i + 1 < argc) est_write_ms = std::stod(argv[++i]);
    else if (arg == "--mock") mock_mode = true;
    else if (arg == "-h" || arg == "--help") {
      print_usage(argv[0]);
      return 0;
    }
  }
  const bool arm5_mode = (read_mode == "arm5_sync");
  const int expected_axes = arm5_mode ? kNumArmJoints : kNumJoints;

  std::cout << "====================================================================\n";
  std::cout << " DOFBOT C++ Read-Only I2C & Shadow Closed-Loop Benchmark\n";
  std::cout << " [SAFETY] write_enabled=FALSE — ZERO servo motion commands will run!\n";
  std::cout << "====================================================================\n";

  MlpPolicy policy;
  std::string err;
  if (!policy.load(policy_path, &err)) {
    std::cerr << "[ERROR] " << err << "\n";
    return 1;
  }

  SafetyGuard guard;
  bool cal_ok = guard.load_from_calibration_json(calib_path);
  std::cout << "[Init] Policy loaded: " << policy_path << "\n";
  std::cout << "[Init] Calibration  : " << (cal_ok ? calib_path : "built-in defaults") << "\n";

  I2cArmDriver driver;
  // STRICTLY READ-ONLY: write_enabled = false!
  if (!driver.open_bus(1, kI2cAddr, /*write_enabled=*/false, mock_mode, &err)) {
    std::cerr << "[ERROR] " << err << "\n";
    return 1;
  }
  driver.set_max_retries(0);  // Measure raw true I2C reliability without hiding drops behind retries

  // Stage 1: Hardware identity, ping & conservative baseline angles
  std::string hw_ver = "unknown";
  driver.read_hard_version(hw_ver);
  std::array<uint8_t, 6> ping_vals{};
  Vec6b online{};
  driver.ping_all(ping_vals, online);
  std::cout << "[Stage 1] Hardware version: " << hw_ver << " | Mode: "
            << (mock_mode ? "MOCK" : "REAL /dev/i2c-1 READ-ONLY") << "\n";
  std::cout << "          Servo pings (0xda=OK): ";
  for (int j = 0; j < 6; ++j) {
    std::cout << "S" << (j + 1) << "=0x" << std::hex << static_cast<int>(ping_vals[j]) << std::dec << " ";
  }
  std::cout << "\n";

  driver.set_read_settle_us(3000);
  ReadFrame base = driver.read_all();
  std::cout << std::fixed << std::setprecision(2);
  std::cout << "          Baseline angles (settle=3000us, valid=" << base.valid_count << "/6): [";
  for (int j = 0; j < 6; ++j) {
    std::cout << base.angles_deg[j] << (j < 5 ? ", " : "");
  }
  std::cout << "] deg\n\n";

  // Stage 2: Sweep MCU settle_us (100% read-only)
  const double kEstWriteMs = est_write_ms;
  const std::vector<int> sweep_us = {3000, 2000, 1850, 1800, 1750, 1700, 1600, 1500};

  int best_settle_us = 3000;
  double best_mean_ms = 999.0;

  if (sweep_iters > 0) {
    std::cout << "[Stage 2] Sequential " << expected_axes << "-Axis I2C Read Sweep (" << sweep_iters
              << " frames/point, retries=0, read_mode=" << read_mode << "):\n";
    std::cout << "  settle_us | mean_ms | p95_ms  | p99_ms  | max_ms  | frame_ok% | axis_ok% | max_drift_deg | est_full_loop_ms | post_write_gap\n";
    std::cout << "  ----------+---------+---------+---------+---------+-----------+----------+---------------+------------------+---------------\n";

    for (int us : sweep_us) {
      driver.set_read_settle_us(us);
      std::vector<double> read_ms;
      read_ms.reserve(sweep_iters);
      int ok_frames = 0;
      int ok_axes = 0;
      double max_drift = 0.0;

      for (int k = 0; k < sweep_iters; ++k) {
        ReadFrame f = arm5_mode ? driver.read_arm5() : driver.read_all();
        read_ms.push_back(f.read_ms);
        ok_axes += f.valid_count;
        if (f.valid_count == expected_axes) ok_frames++;
        for (int j = 0; j < expected_axes; ++j) {
          if (f.valid[j] && base.valid[j]) {
            double d = std::fabs(f.angles_deg[j] - base.angles_deg[j]);
            if (d > max_drift) max_drift = d;
          }
        }
      }

      LatencyStats st = compute_stats(read_ms);
      double frame_pct = 100.0 * ok_frames / sweep_iters;
      double axis_pct = 100.0 * ok_axes / (sweep_iters * static_cast<double>(expected_axes));
      double est_total = st.mean + 0.20 + kEstWriteMs;
      double post_write_gap = (1000.0 / target_hz) - est_total;

      std::cout << "  " << std::setw(9) << us << " | "
                << std::setw(7) << st.mean << " | "
                << std::setw(7) << st.p95 << " | "
                << std::setw(7) << st.p99 << " | "
                << std::setw(7) << st.max << " | "
                << std::setw(8) << frame_pct << "% | "
                << std::setw(7) << axis_pct << "% | "
                << std::setw(13) << max_drift << " | "
                << std::setw(13) << est_total << " ms | "
                << std::setw(10) << post_write_gap << " ms\n";

      if (frame_pct >= 99.5 && max_drift < 1.5 && st.mean < best_mean_ms) {
        best_mean_ms = st.mean;
        best_settle_us = us;
      }
    }
  }

  // Stage 2b: Experimental batched-trigger test (read-only diagnostic)
  std::cout << "\n[Stage 2b] Experimental Batched-Trigger Read Test (diagnostic only):\n";
  for (int b_us : {2000, 4000, 8000}) {
    int ok_frames = 0;
    double max_drift = 0.0;
    std::vector<double> read_ms;
    for (int k = 0; k < 20; ++k) {
      ReadFrame f = driver.read_all_batched_trigger(b_us);
      read_ms.push_back(f.read_ms);
      if (f.valid_count == 6) ok_frames++;
      for (int j = 0; j < 6; ++j) {
        if (f.valid[j] && base.valid[j]) {
          double d = std::fabs(f.angles_deg[j] - base.angles_deg[j]);
          if (d > max_drift) max_drift = d;
        }
      }
    }
    LatencyStats st = compute_stats(read_ms);
    std::cout << "  batch_wait=" << std::setw(4) << b_us << "us -> mean=" << std::setw(6) << st.mean
              << " ms, frame_ok=" << std::setw(5) << (100.0 * ok_frames / 20.0)
              << "%, max_drift=" << max_drift << " deg\n";
  }

  // Stage 3: Full Shadow Closed-Loop Real-Time Benchmark
  int chosen_settle = (override_settle_us >= 0) ? override_settle_us : best_settle_us;
  // Add small safety margin (+200 us) if auto-selected below 2500 us
  if (override_settle_us < 0 && chosen_settle < 2500) {
    chosen_settle += 200;
  }
  driver.set_read_settle_us(chosen_settle);
  driver.set_max_retries(1);

  const double period_ms = 1000.0 / target_hz;
  const int64_t period_ns = static_cast<int64_t>(std::llround(1e9 / target_hz));
  std::cout << "\n[Stage 3] Shadow Closed-Loop Test (" << shadow_iters << " steps @ "
            << target_hz << " Hz, period=" << period_ms << " ms, read_mode=" << read_mode
            << ", settle_us=" << chosen_settle << ", retries=1, ZERO motor writes):\n";

  ObsBuilder obs_builder(static_cast<float>(1.0 / target_hz));
  ObsVec obs{};
  ObsStepInfo info{};
  Vec6f raw_action{};
  Vec6f a_clipped{};
  Vec6f last_valid_deg = base.angles_deg;
  guard.reset(last_valid_deg);

  std::vector<double> loop_dt_ms;
  std::vector<double> t_read_ms;
  std::vector<double> t_infer_ms;
  std::vector<double> t_active_ms;
  loop_dt_ms.reserve(shadow_iters);
  t_read_ms.reserve(shadow_iters);
  t_infer_ms.reserve(shadow_iters);
  t_active_ms.reserve(shadow_iters);

  int valid_axes_total = 0;
  int deadline_overruns = 0;
  int projected_overruns = 0;

  struct timespec next_tick;
  clock_gettime(CLOCK_MONOTONIC, &next_tick);
  double prev_start = monotonic_sec();

  for (int step = 0; step < shadow_iters; ++step) {
    double t_start = monotonic_sec();
    if (step > 0) {
      loop_dt_ms.push_back((t_start - prev_start) * 1000.0);
    }
    prev_start = t_start;

    // 1. Real I2C feedback read (5-axis sync or 6-axis all)
    ReadFrame rf = arm5_mode ? driver.read_arm5() : driver.read_all();
    valid_axes_total += rf.valid_count;
    for (int j = 0; j < expected_axes; ++j) {
      if (rf.valid[j]) last_valid_deg[j] = rf.angles_deg[j];
    }

    // 2. Real FK + 96-dim Obs + C++ MLP Policy + SafetyGuard + Packet Encode
    double t_inf0 = monotonic_sec();
    // Use stationary target = initial pose for shadow dry-run
    obs_builder.build(last_valid_deg, base.angles_deg, obs, &info);
    policy.infer(obs, raw_action);
    Vec6f q_cmd_rad{};
    for (int j = 0; j < 6; ++j) {
      a_clipped[j] = clampf(raw_action[j], -1.0f, 1.0f);
      q_cmd_rad[j] = clampf(info.q_des_rad[j] + kDeltaScaleRad * a_clipped[j], kQLow[j], kQHigh[j]);
    }
    obs_builder.push_action(a_clipped);
    Vec6f cmd_deg = unified_rad_to_deg(q_cmd_rad);
    GuardResult gres = guard.filter_command(cmd_deg);
    Vec6i encoded_raw{};
    for (int j = 0; j < 6; ++j) {
      encoded_raw[j] = deg_to_raw_pos(j + 1, gres.safe_cmd_deg[j]);
    }
    double inf_ms = (monotonic_sec() - t_inf0) * 1000.0;
    (void)encoded_raw;

    double active_ms = (monotonic_sec() - t_start) * 1000.0;
    t_read_ms.push_back(rf.read_ms);
    t_infer_ms.push_back(inf_ms);
    t_active_ms.push_back(active_ms);

    if (active_ms > period_ms) deadline_overruns++;
    if (active_ms + kEstWriteMs > period_ms) projected_overruns++;

    // Pace next cycle with drift-free absolute monotonic timer
    add_ns(next_tick, period_ns);
    sleep_until_monotonic(next_tick);
  }

  LatencyStats st_dt = compute_stats(loop_dt_ms);
  LatencyStats st_rd = compute_stats(t_read_ms);
  LatencyStats st_inf = compute_stats(t_infer_ms);
  LatencyStats st_act = compute_stats(t_active_ms);
  double valid_pct = 100.0 * valid_axes_total / (shadow_iters * static_cast<double>(expected_axes));
  double achieved_hz = st_dt.mean > 0 ? 1000.0 / st_dt.mean : 0.0;
  double post_write_gap_mean = period_ms - (st_act.mean + kEstWriteMs);
  double post_write_gap_p99 = period_ms - (st_act.p99 + kEstWriteMs);

  std::cout << std::setprecision(3);
  std::cout << "  Achieved rate     : " << achieved_hz << " Hz (target " << target_hz << " Hz)\n";
  std::cout << "  loop_dt_ms        : mean=" << st_dt.mean << " std=" << st_dt.std_dev
            << " p50=" << st_dt.p50 << " p95=" << st_dt.p95 << " p99=" << st_dt.p99 << " max=" << st_dt.max << "\n";
  std::cout << "  t_read_ms (" << expected_axes << "-axis): mean=" << st_rd.mean << " p95=" << st_rd.p95
            << " p99=" << st_rd.p99 << " max=" << st_rd.max << "\n";
  std::cout << "  t_infer_ms (C++)  : mean=" << st_inf.mean << " p95=" << st_inf.p95
            << " p99=" << st_inf.p99 << " max=" << st_inf.max << "\n";
  std::cout << "  t_active_ms       : mean=" << st_act.mean << " p99=" << st_act.p99
            << " (+ ~" << kEstWriteMs << " ms write -> est " << (st_act.mean + kEstWriteMs)
            << " ms mean, " << (st_act.p99 + kEstWriteMs) << " ms p99)\n";
  std::cout << "  Post-write gap    : mean=" << post_write_gap_mean << " ms, p99=" << post_write_gap_p99
            << " ms (STM32 6-axis UART TX needs >= 5.5 ms)\n";
  std::cout << "  I2C valid axes    : " << valid_pct << "% (" << valid_axes_total << "/"
            << (shadow_iters * expected_axes) << ")\n";
  std::cout << "  Shadow overruns   : " << deadline_overruns << "/" << shadow_iters
            << " | Projected overruns w/ write: " << projected_overruns << "/" << shadow_iters << "\n";

  bool pass_50hz = (valid_pct >= 99.5) && (post_write_gap_p99 >= 5.5);
  std::cout << "\n[VERDICT] "
            << (pass_50hz ? "READY for 50 Hz closed-loop with SAFE STM32 post-write margin (>= 5.5 ms)!"
                          : "TIGHT POST-WRITE MARGIN — verify STM32 UART TX margin before 50 Hz actuation!")
            << "\n";
  return 0;
}

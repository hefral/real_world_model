#include <atomic>
#include <cmath>
#include <csignal>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "dofbot_rt/constants.hpp"
#include "dofbot_rt/i2c_driver.hpp"
#include "dofbot_rt/realtime_loop.hpp"

using namespace dofbot_rt;

namespace {
std::atomic<bool> g_stop{false};
void handle_sig(int) { g_stop.store(true); }

enum class FlushMode {
  None,
  ReadHardVer0x01,
  Trig0x36Only,
  FastDummyRead0x36,
  FullAll6,
};

struct DualCase {
  std::string name;
  FlushMode flush;
  int settle_us;
  float dir_sign;  // +1 or -1 relative to start
};
}  // namespace

static void print_usage(const char* prog) {
  std::cout << "Usage: " << prog << " [options]\n"
            << "  Phase-4 S4+S5 dual-axis unlock test (locks S1,S2,S3,S6; gently moves S4 & S5 by +-amp)\n"
            << "  --amp-deg <deg>     Amplitude for S4 and S5 in degrees (default: 6.0, max: 12.0)\n"
            << "  --mock              Run in mock mode (no hardware)\n"
            << "  --arm-actuate-real  REQUIRED flag to unlock real servo writes (plus interactive confirm)\n";
}

int main(int argc, char** argv) {
  std::signal(SIGINT, handle_sig);
  std::signal(SIGTERM, handle_sig);

  float amp_deg = 6.0f;
  bool mock_mode = false;
  bool allow_real = false;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--amp-deg" && i + 1 < argc) amp_deg = std::stof(argv[++i]);
    else if (a == "--mock") mock_mode = true;
    else if (a == "--arm-actuate-real") allow_real = true;
    else if (a == "-h" || a == "--help") {
      print_usage(argv[0]);
      return 0;
    }
  }
  amp_deg = clampf(std::fabs(amp_deg), 3.0f, 12.0f);

  if (!mock_mode) {
    if (!allow_real) {
      std::cerr << "[SAFETY BLOCK] Real S4+S5 diagnostic requires --arm-actuate-real.\n";
      return 2;
    }
    std::cout << "====================================================================\n";
    std::cout << " DOFBOT S4+S5 Dual-Axis Unlock Diagnostic (+-" << amp_deg << " deg on S4 & S5 ONLY)\n";
    std::cout << " S1, S2, S3, S6 stay LOCKED at their current angles.\n";
    std::cout << " Type ENABLE_S4S5_DIAG and press Enter to start: ";
    std::string confirm;
    if (!std::getline(std::cin, confirm) || confirm != "ENABLE_S4S5_DIAG") {
      std::cout << "[ABORTED] Confirmation mismatch. Zero commands sent.\n";
      return 3;
    }
  }

  I2cArmDriver driver;
  std::string err;
  if (!driver.open_bus(1, kI2cAddr, /*write_enabled=*/true, mock_mode, &err)) {
    std::cerr << "[ERROR] " << err << "\n";
    return 1;
  }
  driver.set_read_settle_us(1750);
  driver.set_max_retries(2);

  if (mock_mode) {
    driver.mock_set_angles({90.0f, 90.0f, 90.0f, 90.0f, 135.0f, 90.0f});
  }

  ReadFrame init_rf = driver.read_all();
  if (init_rf.valid_count < 6) {
    std::cerr << "[ERROR] Initial 6-axis read incomplete (" << init_rf.valid_count << "/6). Aborting.\n";
    return 1;
  }

  const Vec6f base_q = init_rf.angles_deg;
  const float dir4 = (base_q[3] + amp_deg <= 160.0f) ? +1.0f : -1.0f;
  const float dir5 = (base_q[4] + amp_deg <= 245.0f) ? +1.0f : -1.0f;

  std::cout << std::fixed << std::setprecision(2);
  std::cout << "\n[Init] Locked S1=" << base_q[0] << " S2=" << base_q[1]
            << " S3=" << base_q[2] << " S6=" << base_q[5]
            << " | Active S4=" << base_q[3] << " S5=" << base_q[4] << " deg\n\n";

  const std::vector<DualCase> cases = {
      {"F1_dummy_0x01_50Hz",  FlushMode::ReadHardVer0x01,   1750, +1.0f},
      {"F2_trig_0x36_50Hz",   FlushMode::Trig0x36Only,      1750, +1.0f},
      {"F3_fast_0x36_50Hz",   FlushMode::FastDummyRead0x36, 1750, +1.0f},
      {"F4_all6_s1600_50Hz",  FlushMode::FullAll6,          1600, +1.0f},
      {"F5_all6_s1750_50Hz",  FlushMode::FullAll6,          1750, +1.0f},
  };

  std::cout << "  Case                 | rd_ms | wr_ms | rd_ok% | dS4 (exp)       | dS5 (exp)       | Verdict\n";
  std::cout << "  ---------------------+-------+-------+--------+-----------------+-----------------+-------------\n";

  for (const auto& tc : cases) {
    if (g_stop.load()) break;

    // Reset via read_all() (ends on S6 -> verified 23/23 to move S1..S6 cleanly!)
    driver.set_read_settle_us(1850);
    driver.read_all();
    driver.write_all_servos(base_q, 300, nullptr, nullptr, &err);
    sleep_us_monotonic(420000);

    ReadFrame rf0 = driver.read_all();
    const float s4_start = rf0.valid[3] ? rf0.angles_deg[3] : base_q[3];
    const float s5_start = rf0.valid[4] ? rf0.angles_deg[4] : base_q[4];
    const float exp_d4 = dir4 * amp_deg * tc.dir_sign;
    const float exp_d5 = dir5 * amp_deg * tc.dir_sign;

    driver.set_read_settle_us(tc.settle_us);
    const int steps = 25;
    const int64_t period_ns = 20000000LL;  // Strict 50.00 Hz
    struct timespec next_tick;
    clock_gettime(CLOCK_MONOTONIC, &next_tick);

    double sum_rd = 0.0;
    double sum_wr = 0.0;
    int valid_axes = 0;
    int total_axes = 0;

    for (int step = 0; step < steps && !g_stop.load(); ++step) {
      double t_rd0 = monotonic_sec();
      if (tc.flush == FlushMode::FullAll6) {
        ReadFrame rf = driver.read_all();
        valid_axes += rf.valid_count;
        total_axes += 6;
      } else {
        // Read S1..S5
        for (int sid = 1; sid <= 5; ++sid) {
          float deg = 0.0f;
          int32_t raw = -1;
          total_axes++;
          if (driver.read_servo(sid, deg, raw)) valid_axes++;
        }
        if (tc.flush == FlushMode::ReadHardVer0x01) {
          std::string ver;
          driver.read_hard_version(ver);
        } else if (tc.flush == FlushMode::Trig0x36Only) {
          driver.trigger_servo_read_only(6);
        } else if (tc.flush == FlushMode::FastDummyRead0x36) {
          driver.set_read_settle_us(300);
          driver.set_max_retries(0);
          float dummy = 0.0f;
          int32_t raw = -1;
          driver.read_servo(6, dummy, raw);
          driver.set_read_settle_us(tc.settle_us);
          driver.set_max_retries(2);
        }
      }
      sum_rd += (monotonic_sec() - t_rd0) * 1000.0;

      float alpha = clampf(static_cast<float>(step + 1) / 12.0f, 0.0f, 1.0f);
      Vec6f cmd = base_q;
      cmd[3] = clampf(s4_start + alpha * exp_d4, 15.0f, 165.0f);
      cmd[4] = clampf(s5_start + alpha * exp_d5, 20.0f, 250.0f);

      double wr_ms = 0.0;
      driver.write_all_servos(cmd, 20, nullptr, &wr_ms, &err);
      sum_wr += wr_ms;

      add_ns(next_tick, period_ns);
      sleep_until_monotonic(next_tick);
    }

    sleep_us_monotonic(150000);
    driver.set_read_settle_us(1850);
    ReadFrame rf1 = driver.read_all();
    float d4 = (rf1.valid[3] ? rf1.angles_deg[3] : s4_start) - s4_start;
    float d5 = (rf1.valid[4] ? rf1.angles_deg[4] : s5_start) - s5_start;
    bool ok4 = std::fabs(d4) >= 0.70f * std::fabs(exp_d4);
    bool ok5 = std::fabs(d5) >= 0.70f * std::fabs(exp_d5);
    const char* verdict = (ok4 && ok5) ? "BOTH_OK!!" : (ok4 ? "S4_ONLY" : (ok5 ? "S5_ONLY" : "BOTH_FROZEN"));

    std::cout << "  " << std::left << std::setw(20) << tc.name << " | "
              << std::right << std::setw(5) << std::setprecision(2) << (sum_rd / steps) << " | "
              << std::setw(5) << (sum_wr / steps) << " | "
              << std::setw(5) << std::setprecision(1) << (100.0 * valid_axes / std::max(1, total_axes)) << "% | "
              << std::setw(6) << std::showpos << std::setprecision(2) << d4 << " (" << std::setw(5) << exp_d4 << ") | "
              << std::setw(6) << std::showpos << std::setprecision(2) << d5 << " (" << std::setw(5) << exp_d5 << ") | "
              << std::noshowpos << verdict << "\n";
  }

  // Restore cleanly (read_all ends on S6)
  driver.set_read_settle_us(1850);
  driver.read_all();
  driver.write_all_servos(base_q, 350, nullptr, nullptr, &err);
  sleep_us_monotonic(420000);
  ReadFrame rfe = driver.read_all();
  std::cout << "\n[Done] Restored: S4=" << rfe.angles_deg[3] << " (target " << base_q[3]
            << "), S5=" << rfe.angles_deg[4] << " (target " << base_q[4] << ") deg.\n";
  return 0;
}

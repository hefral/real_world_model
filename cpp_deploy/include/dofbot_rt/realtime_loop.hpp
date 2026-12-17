#pragma once

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <ctime>
#include <numeric>
#include <vector>

namespace dofbot_rt {

inline double monotonic_sec() {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<double>(ts.tv_sec) + static_cast<double>(ts.tv_nsec) * 1e-9;
}

inline void sleep_until_monotonic(const struct timespec& target) {
  constexpr long kSpinMarginNs = 350000L;
  struct timespec now;
  clock_gettime(CLOCK_MONOTONIC, &now);
  int64_t rem_ns = (static_cast<int64_t>(target.tv_sec) - static_cast<int64_t>(now.tv_sec)) * 1000000000LL +
                   (static_cast<int64_t>(target.tv_nsec) - static_cast<int64_t>(now.tv_nsec));
  if (rem_ns <= 0) return;

  if (rem_ns > kSpinMarginNs) {
    struct timespec sleep_until = target;
    sleep_until.tv_nsec -= kSpinMarginNs;
    while (sleep_until.tv_nsec < 0) {
      sleep_until.tv_sec -= 1;
      sleep_until.tv_nsec += 1000000000L;
    }
    while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &sleep_until, nullptr) == EINTR) {
    }
  }
  do {
    clock_gettime(CLOCK_MONOTONIC, &now);
  } while (now.tv_sec < target.tv_sec ||
           (now.tv_sec == target.tv_sec && now.tv_nsec < target.tv_nsec));
}

inline void sleep_us_monotonic(int us) {
  if (us <= 0) return;
  struct timespec target;
  clock_gettime(CLOCK_MONOTONIC, &target);
  target.tv_nsec += static_cast<long>(us) * 1000L;
  while (target.tv_nsec >= 1000000000L) {
    target.tv_sec += 1;
    target.tv_nsec -= 1000000000L;
  }
  sleep_until_monotonic(target);
}

inline void add_ns(struct timespec& ts, int64_t ns) {
  ts.tv_nsec += static_cast<long>(ns % 1000000000LL);
  ts.tv_sec += static_cast<time_t>(ns / 1000000000LL);
  while (ts.tv_nsec >= 1000000000L) {
    ts.tv_sec += 1;
    ts.tv_nsec -= 1000000000L;
  }
}

inline double ts_diff_ms(const struct timespec& a, const struct timespec& b) {
  return (static_cast<double>(a.tv_sec - b.tv_sec) * 1e3) +
         (static_cast<double>(a.tv_nsec - b.tv_nsec) * 1e-6);
}

struct LatencyStats {
  size_t count = 0;
  double mean = 0.0;
  double std_dev = 0.0;
  double min = 0.0;
  double p50 = 0.0;
  double p95 = 0.0;
  double p99 = 0.0;
  double max = 0.0;
};

inline LatencyStats compute_stats(const std::vector<double>& samples) {
  LatencyStats st;
  if (samples.empty()) return st;
  st.count = samples.size();
  std::vector<double> s = samples;
  std::sort(s.begin(), s.end());
  double sum = std::accumulate(s.begin(), s.end(), 0.0);
  st.mean = sum / static_cast<double>(s.size());
  double var = 0.0;
  for (double v : s) {
    double d = v - st.mean;
    var += d * d;
  }
  st.std_dev = std::sqrt(var / static_cast<double>(s.size()));
  st.min = s.front();
  st.max = s.back();
  auto pct = [&](double p) {
    size_t idx = static_cast<size_t>(std::floor(p * static_cast<double>(s.size() - 1)));
    return s[idx];
  };
  st.p50 = pct(0.50);
  st.p95 = pct(0.95);
  st.p99 = pct(0.99);
  return st;
}

}  // namespace dofbot_rt

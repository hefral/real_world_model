#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace dofbot_rt {

constexpr int kNumJoints = 6;
constexpr int kNumArmJoints = 5;
constexpr int kHistoryLen = 4;
constexpr int kObsDim = 96;
constexpr int kActDim = 6;

constexpr float kPiF = 3.14159265358979323846f;
constexpr double kPiD = 3.14159265358979323846;
constexpr float kDeg2RadF = kPiF / 180.0f;
constexpr float kRad2DegF = 180.0f / kPiF;

// Exact RL deployment constants from rl/DEPLOY.md
constexpr float kDefaultDt = 0.02f;  // 50 Hz
constexpr float kDeltaScaleRad = 0.45f;

constexpr std::array<float, kNumJoints> kQLow = {
    -1.5708f, -1.5708f, -1.5708f, -1.5708f, -1.5708f, -1.22173048f};
constexpr std::array<float, kNumJoints> kQHigh = {
    1.5708f, 1.5708f, 1.5708f, 1.5708f, 3.1416f, 1.22173048f};
constexpr std::array<float, kNumJoints> kQMid = {
    0.0f, 0.0f, 0.0f, 0.0f, 0.7854f, 0.0f};
constexpr std::array<float, kNumJoints> kQHalf = {
    1.5708f, 1.5708f, 1.5708f, 1.5708f, 2.3562f, 1.22173048f};

// Hardware I2C bus constants (Yahboom DOFBOT expansion board)
constexpr uint8_t kI2cAddr = 0x15;
constexpr uint8_t kRegHardVersion = 0x01;
constexpr uint8_t kRegServoWriteBase = 0x10;   // + id (1..6)
constexpr uint8_t kRegTorqueSwitch = 0x1A;     // 0=OFF, 1=ON
constexpr uint8_t kRegServoWrite6Pos = 0x1D;   // 12 bytes big-endian
constexpr uint8_t kRegServoWrite6Time = 0x1E;  // 2 bytes big-endian
constexpr uint8_t kRegServoReadBase = 0x30;    // + id (1..6)
constexpr uint8_t kRegServoPing = 0x38;        // returns 0xDA if OK
constexpr uint8_t kPingOkValue = 0xDA;

// Raw 16-bit encoder count calibration (0.0818 deg/count for S1..S4,S6; 0.0813 deg/count for S5)
constexpr double kRawMinDefault = 900.0;
constexpr double kRawMaxDefault = 3100.0;
constexpr double kDegMaxDefault = 180.0;

constexpr double kRawMinS5 = 380.0;
constexpr double kRawMaxS5 = 3700.0;
constexpr double kDegMaxS5 = 270.0;

using Vec3f = std::array<float, 3>;
using Vec4f = std::array<float, 4>;
using Vec6f = std::array<float, 6>;
using Vec6i = std::array<int32_t, 6>;
using Vec6b = std::array<bool, 6>;
using ObsVec = std::array<float, kObsDim>;

inline float clampf(float v, float lo, float hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

inline double clampd(double v, double lo, double hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

inline bool is_inverted_joint(int sid) {
  return sid == 2 || sid == 3 || sid == 4;
}

// Convert raw 16-bit encoder count -> high-precision float degrees.
// Returns false if count is 0 or outside hardware sanity bounds.
inline bool raw_pos_to_deg(int sid, uint16_t raw_pos, float& out_deg) {
  if (raw_pos == 0) {
    return false;
  }
  double deg = 0.0;
  if (sid == 5) {
    if (raw_pos < 200 || raw_pos > 3900) {
      return false;
    }
    deg = kDegMaxS5 * (static_cast<double>(raw_pos) - kRawMinS5) / (kRawMaxS5 - kRawMinS5);
  } else {
    if (raw_pos < 700 || raw_pos > 3300) {
      return false;
    }
    deg = kDegMaxDefault * (static_cast<double>(raw_pos) - kRawMinDefault) /
          (kRawMaxDefault - kRawMinDefault);
    if (is_inverted_joint(sid)) {
      deg = 180.0 - deg;
    }
  }
  out_deg = static_cast<float>(deg);
  return true;
}

// Convert float degrees -> unbiased rounded 16-bit raw servo count.
inline uint16_t deg_to_raw_pos(int sid, float deg) {
  if (sid == 5) {
    double v = clampd(static_cast<double>(deg), 0.0, kDegMaxS5);
    long p = std::lround((kRawMaxS5 - kRawMinS5) * v / kDegMaxS5 + kRawMinS5);
    p = std::max<long>(static_cast<long>(kRawMinS5), std::min<long>(static_cast<long>(kRawMaxS5), p));
    return static_cast<uint16_t>(p);
  }
  double v = clampd(static_cast<double>(deg), 0.0, kDegMaxDefault);
  if (is_inverted_joint(sid)) {
    v = 180.0 - v;
  }
  long p = std::lround((kRawMaxDefault - kRawMinDefault) * v / kDegMaxDefault + kRawMinDefault);
  p = std::max<long>(static_cast<long>(kRawMinDefault), std::min<long>(static_cast<long>(kRawMaxDefault), p));
  return static_cast<uint16_t>(p);
}

inline Vec6f deg_to_unified_rad(const Vec6f& deg) {
  Vec6f rad;
  for (int i = 0; i < kNumJoints; ++i) {
    rad[i] = (deg[i] - 90.0f) * kDeg2RadF;
  }
  return rad;
}

inline Vec6f unified_rad_to_deg(const Vec6f& rad) {
  Vec6f deg;
  for (int i = 0; i < kNumJoints; ++i) {
    deg[i] = rad[i] * kRad2DegF + 90.0f;
  }
  return deg;
}

}  // namespace dofbot_rt

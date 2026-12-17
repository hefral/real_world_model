#pragma once

#include <cstdint>
#include <string>

#include "dofbot_rt/constants.hpp"

namespace dofbot_rt {

struct ReadFrame {
  Vec6f angles_deg{};
  Vec6i raw_pos{};       // -1 if invalid
  Vec6b valid{};
  int valid_count = 0;
  double read_ms = 0.0;
};

// Native Linux /dev/i2c-1 C++ driver for Yahboom DOFBOT expansion board (0x15).
// Supports:
// - strictly read-only mode (write_enabled=false by default: blocks ALL actuator writes!)
// - mock mode (for local x86 testing without hardware)
// - configurable MCU settle delay (settle_us) for 50 Hz feedback benchmarking & tuning
class I2cArmDriver {
 public:
  I2cArmDriver() = default;
  ~I2cArmDriver();

  I2cArmDriver(const I2cArmDriver&) = delete;
  I2cArmDriver& operator=(const I2cArmDriver&) = delete;

  // Open /dev/i2c-<bus_id>. write_enabled MUST be explicitly set to true to permit motor writes.
  bool open_bus(int bus_id = 1,
                uint8_t addr = kI2cAddr,
                bool write_enabled = false,
                bool mock_mode = false,
                std::string* err_msg = nullptr);

  void close_bus();
  bool is_open() const { return mock_mode_ || fd_ >= 0; }
  bool is_mock() const { return mock_mode_; }
  bool is_write_enabled() const { return write_enabled_; }

  void set_read_settle_us(int us) { read_settle_us_ = us; }
  int read_settle_us() const { return read_settle_us_; }

  void set_max_retries(int retries) { max_retries_ = retries; }

  // Read-only hardware queries
  bool read_hard_version(std::string& out_ver);
  bool ping_servo(int sid, uint8_t& out_val);
  bool ping_all(std::array<uint8_t, kNumJoints>& out_vals, Vec6b& out_online);

  // Read single servo raw 16-bit count and high-precision float angle
  bool read_servo(int sid, float& out_deg, int32_t& out_raw_pos);
  // Trigger-only helper (writes 0x30+sid = 0x00 without waiting/reading) for STM32 register flush tests
  bool trigger_servo_read_only(int sid);

  // Read all 6 servos sequentially (standard Arm_Lib protocol with configurable settle delay)
  ReadFrame read_all();

  // Read only the 5 arm servos S1..S5 synchronously (Option 2: zero FK time-skew at 50 Hz,
  // leaving >= 6-7 ms post-write margin so STM32 115200-baud UART TX never collides with S1).
  ReadFrame read_arm5();

  // Experimental read-only batched trigger test: writes trigger 0x31..0x36 first, waits once, then reads 0x31..0x36.
  // Used ONLY for diagnostic benchmarking to check if MCU supports pipelined reads.
  ReadFrame read_all_batched_trigger(int batch_wait_us);

  // Actuator write commands — strictly blocked unless write_enabled_ == true!
  bool set_torque(bool enabled, std::string* err_msg = nullptr);
  bool write_all_servos(const Vec6f& deg,
                        uint16_t move_time_ms,
                        Vec6i* out_raw_cmd = nullptr,
                        double* out_write_ms = nullptr,
                        std::string* err_msg = nullptr);
  bool write_single_servo(int sid,
                          float deg,
                          uint16_t move_time_ms,
                          int32_t* out_raw_cmd = nullptr,
                          double* out_write_ms = nullptr,
                          std::string* err_msg = nullptr);

  // Helper for mock mode
  void mock_set_angles(const Vec6f& deg) { mock_angles_ = deg; }

 private:
  bool smbus_write_byte_data(uint8_t reg, uint8_t value);
  bool smbus_read_byte_data(uint8_t reg, uint8_t& out_value);
  bool smbus_read_word_data(uint8_t reg, uint16_t& out_value);
  bool smbus_write_i2c_block_data(uint8_t reg, const uint8_t* data, uint8_t len);

  int fd_ = -1;
  uint8_t addr_ = kI2cAddr;
  bool write_enabled_ = false;
  bool mock_mode_ = false;
  int read_settle_us_ = 3000;
  int max_retries_ = 1;
  Vec6f mock_angles_ = {90.0f, 90.0f, 90.0f, 90.0f, 90.0f, 90.0f};
};

}  // namespace dofbot_rt

#include "dofbot_rt/i2c_driver.hpp"
#include "dofbot_rt/realtime_loop.hpp"

#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <linux/i2c-dev.h>
#include <linux/i2c.h>
#include <sys/ioctl.h>
#include <unistd.h>

namespace dofbot_rt {

I2cArmDriver::~I2cArmDriver() {
  close_bus();
}

bool I2cArmDriver::open_bus(int bus_id,
                            uint8_t addr,
                            bool write_enabled,
                            bool mock_mode,
                            std::string* err_msg) {
  close_bus();
  addr_ = addr;
  write_enabled_ = write_enabled;
  mock_mode_ = mock_mode;

  if (mock_mode_) {
    return true;
  }

  std::string dev = "/dev/i2c-" + std::to_string(bus_id);
  fd_ = ::open(dev.c_str(), O_RDWR);
  if (fd_ < 0) {
    if (err_msg) {
      *err_msg = "Failed to open " + dev + ": " + std::strerror(errno);
    }
    return false;
  }
  if (::ioctl(fd_, I2C_SLAVE, addr_) < 0) {
    if (err_msg) {
      *err_msg = "ioctl(I2C_SLAVE) failed: " + std::string(std::strerror(errno));
    }
    ::close(fd_);
    fd_ = -1;
    return false;
  }
  return true;
}

void I2cArmDriver::close_bus() {
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
  mock_mode_ = false;
  write_enabled_ = false;
}

bool I2cArmDriver::smbus_write_byte_data(uint8_t reg, uint8_t value) {
  i2c_smbus_data data;
  data.byte = value;
  i2c_smbus_ioctl_data args;
  args.read_write = I2C_SMBUS_WRITE;
  args.command = reg;
  args.size = I2C_SMBUS_BYTE_DATA;
  args.data = &data;
  return ::ioctl(fd_, I2C_SMBUS, &args) >= 0;
}

bool I2cArmDriver::smbus_read_byte_data(uint8_t reg, uint8_t& out_value) {
  i2c_smbus_data data;
  i2c_smbus_ioctl_data args;
  args.read_write = I2C_SMBUS_READ;
  args.command = reg;
  args.size = I2C_SMBUS_BYTE_DATA;
  args.data = &data;
  if (::ioctl(fd_, I2C_SMBUS, &args) < 0) {
    return false;
  }
  out_value = data.byte;
  return true;
}

bool I2cArmDriver::smbus_read_word_data(uint8_t reg, uint16_t& out_value) {
  i2c_smbus_data data;
  i2c_smbus_ioctl_data args;
  args.read_write = I2C_SMBUS_READ;
  args.command = reg;
  args.size = I2C_SMBUS_WORD_DATA;
  args.data = &data;
  if (::ioctl(fd_, I2C_SMBUS, &args) < 0) {
    return false;
  }
  out_value = data.word;
  return true;
}

bool I2cArmDriver::smbus_write_i2c_block_data(uint8_t reg, const uint8_t* bytes, uint8_t len) {
  if (len > I2C_SMBUS_BLOCK_MAX) {
    return false;
  }
  i2c_smbus_data data;
  data.block[0] = len;
  std::memcpy(&data.block[1], bytes, len);
  i2c_smbus_ioctl_data args;
  args.read_write = I2C_SMBUS_WRITE;
  args.command = reg;
  args.size = I2C_SMBUS_I2C_BLOCK_DATA;
  args.data = &data;
  return ::ioctl(fd_, I2C_SMBUS, &args) >= 0;
}

bool I2cArmDriver::read_hard_version(std::string& out_ver) {
  if (mock_mode_) {
    out_ver = "0.20-mock";
    return true;
  }
  if (fd_ < 0) return false;
  if (!smbus_write_byte_data(kRegHardVersion, 0x01)) return false;
  sleep_us_monotonic(1000);
  uint8_t val = 0;
  if (!smbus_read_byte_data(kRegHardVersion, val)) return false;
  out_ver = "0." + std::to_string(static_cast<int>(val));
  return true;
}

bool I2cArmDriver::ping_servo(int sid, uint8_t& out_val) {
  if (sid < 1 || sid > 6) return false;
  if (mock_mode_) {
    out_val = kPingOkValue;
    return true;
  }
  if (fd_ < 0) return false;
  for (int attempt = 0; attempt < 5; ++attempt) {
    if (!smbus_write_byte_data(kRegServoPing, static_cast<uint8_t>(sid))) {
      return false;
    }
    sleep_us_monotonic(3000);
    uint8_t val = 0;
    if (!smbus_read_byte_data(kRegServoPing, val)) {
      return false;
    }
    if (val != 0) {
      out_val = val;
      return true;
    }
  }
  out_val = 0;
  return false;
}

bool I2cArmDriver::ping_all(std::array<uint8_t, kNumJoints>& out_vals, Vec6b& out_online) {
  bool all_ok = true;
  for (int i = 0; i < kNumJoints; ++i) {
    uint8_t v = 0;
    bool ok = ping_servo(i + 1, v);
    out_vals[i] = v;
    out_online[i] = ok && (v == kPingOkValue);
    if (!out_online[i]) all_ok = false;
  }
  return all_ok;
}

bool I2cArmDriver::read_servo(int sid, float& out_deg, int32_t& out_raw_pos) {
  if (sid < 1 || sid > 6) return false;
  if (mock_mode_) {
    uint16_t raw = deg_to_raw_pos(sid, mock_angles_[sid - 1]);
    out_raw_pos = static_cast<int32_t>(raw);
    return raw_pos_to_deg(sid, raw, out_deg);
  }
  if (fd_ < 0) return false;

  const uint8_t reg = static_cast<uint8_t>(kRegServoReadBase + sid);
  for (int attempt = 0; attempt <= max_retries_; ++attempt) {
    if (smbus_write_byte_data(reg, 0x00)) {
      if (read_settle_us_ > 0) {
        sleep_us_monotonic(read_settle_us_);
      }
      uint16_t raw_word = 0;
      if (smbus_read_word_data(reg, raw_word) && raw_word != 0) {
        uint16_t pos = static_cast<uint16_t>(((raw_word >> 8) & 0xFF) | ((raw_word << 8) & 0xFF00));
        float deg = 0.0f;
        if (raw_pos_to_deg(sid, pos, deg)) {
          out_deg = deg;
          out_raw_pos = static_cast<int32_t>(pos);
          return true;
        }
      }
    }
    if (attempt < max_retries_) {
      sleep_us_monotonic(600);
    }
  }
  out_raw_pos = -1;
  return false;
}

bool I2cArmDriver::trigger_servo_read_only(int sid) {
  if (sid < 1 || sid > kNumJoints) return false;
  if (mock_mode_) return true;
  if (fd_ < 0) return false;
  return smbus_write_byte_data(static_cast<uint8_t>(kRegServoReadBase + sid), 0x00);
}

ReadFrame I2cArmDriver::read_all() {
  ReadFrame f;
  f.raw_pos.fill(-1);
  f.valid.fill(false);

  double t0 = monotonic_sec();
  for (int i = 0; i < kNumJoints; ++i) {
    float deg = 0.0f;
    int32_t raw = -1;
    if (read_servo(i + 1, deg, raw)) {
      f.angles_deg[i] = deg;
      f.raw_pos[i] = raw;
      f.valid[i] = true;
      f.valid_count++;
    }
  }
  f.read_ms = (monotonic_sec() - t0) * 1000.0;
  return f;
}

ReadFrame I2cArmDriver::read_arm5() {
  ReadFrame f;
  f.raw_pos.fill(-1);
  f.valid.fill(false);

  double t0 = monotonic_sec();
  for (int i = 0; i < kNumArmJoints; ++i) {
    float deg = 0.0f;
    int32_t raw = -1;
    if (read_servo(i + 1, deg, raw)) {
      f.angles_deg[i] = deg;
      f.raw_pos[i] = raw;
      f.valid[i] = true;
      f.valid_count++;
    }
  }
  // CRITICAL STM32 FIRMWARE WORKAROUND (verified via diag_s5 F1..F5):
  // On Yahboom DOFBOT STM32 v0.20, whichever arm servo (S1..S5) completes the LAST
  // 0x30+id read before write_all_servos (0x1E/0x1D) has its next write silently dropped.
  // A 300 us dummy read transaction on 0x36 (S6) flushes the STM32 read state in ~0.4 ms
  // with 100.0% S1..S5 validity and >6.5 ms headroom at 50.00 Hz, unlocking ALL 5 arm joints!
  if (!mock_mode_ && fd_ >= 0) {
    const uint8_t reg6 = static_cast<uint8_t>(kRegServoReadBase + 6);
    if (smbus_write_byte_data(reg6, 0x00)) {
      sleep_us_monotonic(300);
      uint16_t dummy_word = 0;
      smbus_read_word_data(reg6, dummy_word);
    }
  }
  f.read_ms = (monotonic_sec() - t0) * 1000.0;
  return f;
}

ReadFrame I2cArmDriver::read_all_batched_trigger(int batch_wait_us) {
  ReadFrame f;
  f.raw_pos.fill(-1);
  f.valid.fill(false);
  double t0 = monotonic_sec();

  if (mock_mode_) {
    return read_all();
  }
  if (fd_ < 0) {
    f.read_ms = (monotonic_sec() - t0) * 1000.0;
    return f;
  }

  for (int i = 0; i < kNumJoints; ++i) {
    smbus_write_byte_data(static_cast<uint8_t>(kRegServoReadBase + i + 1), 0x00);
  }
  if (batch_wait_us > 0) {
    sleep_us_monotonic(batch_wait_us);
  }
  for (int i = 0; i < kNumJoints; ++i) {
    uint16_t raw_word = 0;
    uint8_t reg = static_cast<uint8_t>(kRegServoReadBase + i + 1);
    if (smbus_read_word_data(reg, raw_word) && raw_word != 0) {
      uint16_t pos = static_cast<uint16_t>(((raw_word >> 8) & 0xFF) | ((raw_word << 8) & 0xFF00));
      float deg = 0.0f;
      if (raw_pos_to_deg(i + 1, pos, deg)) {
        f.angles_deg[i] = deg;
        f.raw_pos[i] = static_cast<int32_t>(pos);
        f.valid[i] = true;
        f.valid_count++;
      }
    }
  }
  f.read_ms = (monotonic_sec() - t0) * 1000.0;
  return f;
}

bool I2cArmDriver::set_torque(bool enabled, std::string* err_msg) {
  if (!write_enabled_) {
    if (err_msg) *err_msg = "SAFETY BLOCK: I2cArmDriver opened read-only (write_enabled=false)";
    return false;
  }
  if (mock_mode_) return true;
  if (fd_ < 0) return false;
  if (!smbus_write_byte_data(kRegTorqueSwitch, enabled ? 0x01 : 0x00)) {
    if (err_msg) *err_msg = "I2C write to torque register 0x1A failed";
    return false;
  }
  return true;
}

bool I2cArmDriver::write_all_servos(const Vec6f& deg,
                                    uint16_t move_time_ms,
                                    Vec6i* out_raw_cmd,
                                    double* out_write_ms,
                                    std::string* err_msg) {
  uint8_t pos_buf[12];
  for (int i = 0; i < kNumJoints; ++i) {
    uint16_t p = deg_to_raw_pos(i + 1, deg[i]);
    if (out_raw_cmd) (*out_raw_cmd)[i] = static_cast<int32_t>(p);
    pos_buf[2 * i] = static_cast<uint8_t>((p >> 8) & 0xFF);
    pos_buf[2 * i + 1] = static_cast<uint8_t>(p & 0xFF);
  }

  if (!write_enabled_) {
    if (out_write_ms) *out_write_ms = 0.0;
    if (err_msg) *err_msg = "SAFETY BLOCK: I2cArmDriver opened read-only (write_enabled=false)";
    return false;
  }

  double t0 = monotonic_sec();
  if (mock_mode_) {
    mock_angles_ = deg;
    if (out_write_ms) *out_write_ms = (monotonic_sec() - t0) * 1000.0;
    return true;
  }
  if (fd_ < 0) {
    if (err_msg) *err_msg = "I2C bus not open";
    return false;
  }

  uint8_t time_buf[2] = {
      static_cast<uint8_t>((move_time_ms >> 8) & 0xFF),
      static_cast<uint8_t>(move_time_ms & 0xFF),
  };
  bool ok_t = smbus_write_i2c_block_data(kRegServoWrite6Time, time_buf, 2);
  bool ok_p = ok_t && smbus_write_i2c_block_data(kRegServoWrite6Pos, pos_buf, 12);
  if (out_write_ms) *out_write_ms = (monotonic_sec() - t0) * 1000.0;
  if (!ok_p && err_msg) {
    *err_msg = "I2C write to 0x1E/0x1D failed";
  }
  return ok_p;
}

bool I2cArmDriver::write_single_servo(int sid,
                                      float deg,
                                      uint16_t move_time_ms,
                                      int32_t* out_raw_cmd,
                                      double* out_write_ms,
                                      std::string* err_msg) {
  if (sid < 1 || sid > kNumJoints) {
    if (err_msg) *err_msg = "Invalid servo ID";
    return false;
  }
  uint16_t p = deg_to_raw_pos(sid, deg);
  if (out_raw_cmd) *out_raw_cmd = static_cast<int32_t>(p);

  if (!write_enabled_) {
    if (out_write_ms) *out_write_ms = 0.0;
    if (err_msg) *err_msg = "SAFETY BLOCK: I2cArmDriver opened read-only (write_enabled=false)";
    return false;
  }

  double t0 = monotonic_sec();
  if (mock_mode_) {
    mock_angles_[sid - 1] = deg;
    if (out_write_ms) *out_write_ms = (monotonic_sec() - t0) * 1000.0;
    return true;
  }
  if (fd_ < 0) {
    if (err_msg) *err_msg = "I2C bus not open";
    return false;
  }

  uint8_t buf[4] = {
      static_cast<uint8_t>((p >> 8) & 0xFF),
      static_cast<uint8_t>(p & 0xFF),
      static_cast<uint8_t>((move_time_ms >> 8) & 0xFF),
      static_cast<uint8_t>(move_time_ms & 0xFF),
  };
  uint8_t reg = static_cast<uint8_t>(kRegServoWriteBase + sid);
  bool ok = smbus_write_i2c_block_data(reg, buf, 4);
  if (out_write_ms) *out_write_ms = (monotonic_sec() - t0) * 1000.0;
  if (!ok && err_msg) {
    *err_msg = "I2C write to single servo register failed";
  }
  return ok;
}

}  // namespace dofbot_rt

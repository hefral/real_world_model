# -*- coding: utf-8 -*-
"""
Thread-safe high-precision DOFBOT driver wrapping Yahboom Arm_Lib (I2C 0x15 on /dev/i2c-1).

Precision upgrade over stock Arm_Lib:
- Stock Arm_Lib.Arm_serial_servo_read() truncates feedback with int(), losing sub-degree
  information (1.0 deg quantization + directional floor bias).
- This driver reads and writes the raw 16-bit encoder counts directly over I2C:
  - S1..S4, S6: 900..3100 counts <-> 0..180 deg (~0.0818 deg / count)
  - S5        : 380..3700 counts <-> 0..270 deg (~0.0813 deg / count)
- Exposes both high-precision floating-point angles (0.01 deg display, ~0.08 deg native
  resolution) and raw encoder counts (raw_pos) for downstream calibration & data collection.
- Uses unbiased round() instead of floor int() when converting target degrees to raw counts.
"""
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from .calibration import CalibrationStore

# Hardware raw encoder count calibration matching DOFBOT MCU / Arm_Lib v0.0.5
RAW_MIN_DEFAULT = 900.0
RAW_MAX_DEFAULT = 3100.0
DEG_MAX_DEFAULT = 180.0

RAW_MIN_S5 = 380.0
RAW_MAX_S5 = 3700.0
DEG_MAX_S5 = 270.0

INVERTED_JOINTS = (2, 3, 4)


def raw_pos_to_angle(sid, pos):
    # type: (int, int) -> Optional[float]
    """Convert raw 16-bit servo count to high-precision float angle (degrees)."""
    if pos is None or pos == 0:
        return None
    if sid == 5:
        # Sanity bounds (~ -14 deg .. +286 deg) to reject I2C glitches (0 / 0xFFFF)
        if pos < 200 or pos > 3900:
            return None
        angle = DEG_MAX_S5 * (float(pos) - RAW_MIN_S5) / (RAW_MAX_S5 - RAW_MIN_S5)
    else:
        # Sanity bounds (~ -16 deg .. +196 deg)
        if pos < 700 or pos > 3300:
            return None
        angle = DEG_MAX_DEFAULT * (float(pos) - RAW_MIN_DEFAULT) / (RAW_MAX_DEFAULT - RAW_MIN_DEFAULT)
        if sid in INVERTED_JOINTS:
            angle = 180.0 - angle
    return round(angle, 2)


def angle_to_raw_pos(sid, angle):
    # type: (int, float) -> int
    """Convert target float angle (degrees) to unbiased rounded 16-bit servo count."""
    val = float(angle)
    if sid == 5:
        val = max(0.0, min(DEG_MAX_S5, val))
        pos = int(round((RAW_MAX_S5 - RAW_MIN_S5) * val / DEG_MAX_S5 + RAW_MIN_S5))
        return max(int(RAW_MIN_S5), min(int(RAW_MAX_S5), pos))
    val = max(0.0, min(DEG_MAX_DEFAULT, val))
    if sid in INVERTED_JOINTS:
        val = 180.0 - val
    pos = int(round((RAW_MAX_DEFAULT - RAW_MIN_DEFAULT) * val / DEG_MAX_DEFAULT + RAW_MIN_DEFAULT))
    return max(int(RAW_MIN_DEFAULT), min(int(RAW_MAX_DEFAULT), pos))


class MockArmDevice(object):
    """In-memory DOFBOT simulator for local testing without I2C hardware."""

    def __init__(self):
        self.angles = [90.0, 135.0, 20.0, 25.0, 90.0, 45.0]
        self.torque = 1
        self.rgb = [0, 0, 0]

    def Arm_get_hardversion(self):
        return "0.20-mock"

    def Arm_ping_servo(self, sid):
        if 1 <= int(sid) <= 6:
            return 0xDA
        return None

    def Arm_serial_servo_read(self, sid):
        if 1 <= int(sid) <= 6:
            return int(round(self.angles[int(sid) - 1]))
        return None

    def read_raw_pos(self, sid):
        if 1 <= int(sid) <= 6:
            return angle_to_raw_pos(sid, self.angles[int(sid) - 1])
        return None

    def Arm_serial_servo_write(self, sid, angle, move_time):
        if 1 <= int(sid) <= 6:
            # Quantize to realistic hardware count resolution (~0.08 deg)
            raw = angle_to_raw_pos(int(sid), float(angle))
            self.angles[int(sid) - 1] = raw_pos_to_angle(int(sid), raw) or float(angle)
            self.torque = 1

    def Arm_serial_servo_write6_array(self, joints, move_time):
        for i in range(6):
            raw = angle_to_raw_pos(i + 1, float(joints[i]))
            self.angles[i] = raw_pos_to_angle(i + 1, raw) or float(joints[i])
        self.torque = 1

    def Arm_serial_set_torque(self, onoff):
        self.torque = 1 if int(onoff) == 1 else 0

    def Arm_RGB_set(self, r, g, b):
        self.rgb = [int(r), int(g), int(b)]

    def Arm_Buzzer_On(self, delay=1):
        pass

    def Arm_Buzzer_Off(self):
        pass


class DofbotDriver(object):
    def __init__(self, calibration, mock=False, poll_interval=0.12):
        # type: (CalibrationStore, bool, float) -> None
        self.calibration = calibration
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._poll_interval = max(0.03, float(poll_interval))

        self.mode = "hardware"
        if mock:
            self._arm = MockArmDevice()
            self.mode = "mock"
        else:
            try:
                from Arm_Lib import Arm_Device
                self._arm = Arm_Device()
                self.mode = "hardware"
            except Exception as e:
                print("[DofbotDriver] Arm_Lib unavailable ({}), falling back to mock mode.".format(e))
                self._arm = MockArmDevice()
                self.mode = "mock"

        self._hardversion = None  # type: Optional[str]
        self._pings = [None] * 6  # type: List[Optional[int]]
        self._angles = [None] * 6  # type: List[Optional[float]]
        self._raw_pos = [None] * 6  # type: List[Optional[int]]
        self._targets = [90.0] * 6  # type: List[float]
        # None = initial state before user explicitly toggles torque;
        # False = torque explicitly released (free-drag mode, writes blocked);
        # True = torque explicitly enabled.
        self._torque_enabled = None  # type: Optional[bool]
        self._last_read_ts = 0.0
        self._read_errors = 0
        self._observed_min = [None] * 6  # type: List[Optional[float]]
        self._observed_max = [None] * 6  # type: List[Optional[float]]

        # Passive startup probe (read-only, zero motion!)
        self._initial_probe()

        self._poller = threading.Thread(target=self._poll_loop, name="dofbot-poller")
        self._poller.daemon = True
        self._poller.start()

    def _initial_probe(self):
        # type: () -> None
        with self._lock:
            try:
                self._hardversion = self._arm.Arm_get_hardversion()
            except Exception:
                self._hardversion = None
            self._ping_all_locked()
            angles = self._read_all_locked()
            for i in range(6):
                if angles[i] is not None:
                    self._targets[i] = float(angles[i])

    def _ping_all_locked(self):
        # type: () -> List[Optional[int]]
        pings = []
        for sid in range(1, 7):
            try:
                val = self._arm.Arm_ping_servo(sid)
            except Exception:
                val = None
            pings.append(val)
        self._pings = pings
        return list(pings)

    def _read_single_locked(self, sid):
        # type: (int) -> Tuple[Optional[float], Optional[int]]
        if self.mode == "mock":
            pos = self._arm.read_raw_pos(sid)
            return raw_pos_to_angle(sid, pos), pos

        bus = self._arm.bus
        addr = self._arm.addr
        reg = 0x30 + sid
        for attempt in range(2):
            try:
                bus.write_byte_data(addr, reg, 0x00)
                time.sleep(0.003)
                raw = bus.read_word_data(addr, reg)
                if raw != 0:
                    pos = ((raw >> 8) & 0xFF) | ((raw << 8) & 0xFF00)
                    angle = raw_pos_to_angle(sid, pos)
                    if angle is not None:
                        return angle, pos
            except Exception:
                pass
            if attempt == 0:
                time.sleep(0.004)
        return None, None

    def _write_single_locked(self, sid, angle, time_ms):
        # type: (int, float, int) -> None
        if self.mode == "mock":
            self._arm.Arm_serial_servo_write(sid, angle, time_ms)
            return
        pos = angle_to_raw_pos(sid, angle)
        val_h = (pos >> 8) & 0xFF
        val_l = pos & 0xFF
        t_h = (time_ms >> 8) & 0xFF
        t_l = time_ms & 0xFF
        self._arm.bus.write_i2c_block_data(self._arm.addr, 0x10 + sid, [val_h, val_l, t_h, t_l])

    def _write_all_locked(self, joints, time_ms):
        # type: (List[float], int) -> None
        if self.mode == "mock":
            self._arm.Arm_serial_servo_write6_array(joints, time_ms)
            return
        data = []
        for idx in range(6):
            pos = angle_to_raw_pos(idx + 1, joints[idx])
            data.append((pos >> 8) & 0xFF)
            data.append(pos & 0xFF)
        time_arr = [(time_ms >> 8) & 0xFF, time_ms & 0xFF]
        self._arm.bus.write_i2c_block_data(self._arm.addr, 0x1E, time_arr)
        self._arm.bus.write_i2c_block_data(self._arm.addr, 0x1D, data)

    def _read_all_locked(self):
        # type: () -> List[Optional[float]]
        angles = []
        had_error = False
        for idx in range(6):
            angle, pos = self._read_single_locked(idx + 1)
            if angle is not None:
                self._angles[idx] = angle
                self._raw_pos[idx] = pos
                if self._observed_min[idx] is None or angle < self._observed_min[idx]:
                    self._observed_min[idx] = angle
                if self._observed_max[idx] is None or angle > self._observed_max[idx]:
                    self._observed_max[idx] = angle
                # While in free-drag mode, continuously mirror live angles to target
                # so re-enabling torque never causes a sudden jump.
                if self._torque_enabled is False:
                    self._targets[idx] = angle
            else:
                had_error = True
            angles.append(self._angles[idx])
        if had_error:
            self._read_errors += 1
        self._last_read_ts = time.time()
        return angles

    def _poll_loop(self):
        # type: () -> None
        while not self._stop_event.is_set():
            t0 = time.time()
            with self._lock:
                self._read_all_locked()
            elapsed = time.time() - t0
            wait_s = max(0.015, self._poll_interval - elapsed)
            self._stop_event.wait(wait_s)

    def shutdown(self):
        # type: () -> None
        self._stop_event.set()
        if self._poller.is_alive():
            self._poller.join(timeout=1.0)

    def ping_servos(self):
        # type: () -> List[Optional[int]]
        with self._lock:
            return self._ping_all_locked()

    def reset_observed(self):
        # type: () -> None
        with self._lock:
            for i in range(6):
                cur = self._angles[i]
                self._observed_min[i] = cur
                self._observed_max[i] = cur

    def sync_targets_from_actual(self):
        # type: () -> List[float]
        with self._lock:
            angles = self._read_all_locked()
            for i in range(6):
                if angles[i] is not None:
                    self._targets[i] = float(angles[i])
            return list(self._targets)

    def set_torque(self, enabled):
        # type: (bool) -> Dict[str, Any]
        enabled = bool(enabled)
        with self._lock:
            if enabled:
                angles = self._read_all_locked()
                for i in range(6):
                    if angles[i] is not None:
                        self._targets[i] = float(angles[i])
                self._arm.Arm_serial_set_torque(1)
                self._torque_enabled = True
            else:
                self._arm.Arm_serial_set_torque(0)
                self._torque_enabled = False
                angles = self._read_all_locked()
                for i in range(6):
                    if angles[i] is not None:
                        self._targets[i] = float(angles[i])
            return self.get_state()

    def move_joint(self, joint_id, angle, time_ms=None):
        # type: (int, float, Optional[int]) -> Tuple[Dict[str, Any], bool]
        sid = int(joint_id)
        if sid < 1 or sid > 6:
            raise ValueError("joint_id must be 1..6")
        cfg = self.calibration.get_config()
        if time_ms is None:
            time_ms = int(cfg.get("default_move_time_ms", 800))
        time_ms = max(50, min(5000, int(time_ms)))

        clamped, was_clamped = self.calibration.clamp_angle(sid, float(angle))

        with self._lock:
            if self._torque_enabled is False:
                raise RuntimeError("当前处于卸力（自由拖动）模式，已拦截电机驱动指令；请先点击「开启扭矩」再控制运动。")
            self._write_single_locked(sid, clamped, time_ms)
            self._targets[sid - 1] = round(clamped, 2)
            self._torque_enabled = True
            return self.get_state(), was_clamped

    def move_all(self, joints, time_ms=None):
        # type: (List[float], Optional[int]) -> Tuple[Dict[str, Any], bool]
        cfg = self.calibration.get_config()
        if time_ms is None:
            time_ms = int(cfg.get("default_move_time_ms", 800))
        time_ms = max(50, min(5000, int(time_ms)))

        clamped, was_clamped = self.calibration.clamp_joints(joints)

        with self._lock:
            if self._torque_enabled is False:
                raise RuntimeError("当前处于卸力（自由拖动）模式，已拦截电机驱动指令；请先点击「开启扭矩」再控制运动。")
            self._write_all_locked(clamped, time_ms)
            self._targets = [round(v, 2) for v in clamped]
            self._torque_enabled = True
            return self.get_state(), was_clamped

    def beep(self, delay=2):
        # type: (int) -> None
        d = max(1, min(10, int(delay)))
        with self._lock:
            self._arm.Arm_Buzzer_On(d)

    def set_rgb(self, r, g, b):
        # type: (int, int, int) -> None
        with self._lock:
            self._arm.Arm_RGB_set(
                max(0, min(255, int(r))),
                max(0, min(255, int(g))),
                max(0, min(255, int(b))),
            )

    def get_state(self):
        # type: () -> Dict[str, Any]
        with self._lock:
            servos_online = [(p == 0xDA) for p in self._pings]
            return {
                "mode": self.mode,
                "hardversion": self._hardversion,
                "timestamp": self._last_read_ts,
                "torque_enabled": self._torque_enabled,
                "angles": list(self._angles),
                "raw_pos": list(self._raw_pos),
                "targets": [round(v, 2) for v in self._targets],
                "pings": [hex(p) if p is not None else None for p in self._pings],
                "servos_online": servos_online,
                "observed_min": list(self._observed_min),
                "observed_max": list(self._observed_max),
                "read_errors": self._read_errors,
                "high_precision": True,
            }

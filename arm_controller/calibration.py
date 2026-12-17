# -*- coding: utf-8 -*-
"""
Calibration, soft-limit, home-pose, and saved-pose persistence for DOFBOT.
Stores user-calibrated data under runtime_data/calibration.json so code sync
never overwrites live calibration on the Jetson.
"""
import copy
import json
import os
import threading
import time
from typing import Any, Dict, List, Optional, Tuple


class CalibrationStore(object):
    def __init__(self, project_root):
        # type: (str) -> None
        self.project_root = project_root
        self.default_path = os.path.join(project_root, "config", "default_calibration.json")
        self.runtime_dir = os.path.join(project_root, "runtime_data")
        self.config_path = os.path.join(self.runtime_dir, "calibration.json")
        self._lock = threading.RLock()
        self._data = {}  # type: Dict[str, Any]
        self._load_or_init()

    def _load_json(self, path):
        # type: (str) -> Dict[str, Any]
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _save_locked(self):
        # type: () -> None
        if not os.path.isdir(self.runtime_dir):
            os.makedirs(self.runtime_dir)
        tmp_path = self.config_path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(self._data, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, self.config_path)

    def _load_or_init(self):
        # type: () -> None
        with self._lock:
            if os.path.isfile(self.config_path):
                try:
                    self._data = self._load_json(self.config_path)
                    return
                except Exception:
                    pass
            self._data = self._load_json(self.default_path)
            self._save_locked()

    def get_config(self):
        # type: () -> Dict[str, Any]
        with self._lock:
            return copy.deepcopy(self._data)

    def get_joint_spec(self, joint_id):
        # type: (int) -> Dict[str, Any]
        with self._lock:
            for j in self._data["joints"]:
                if int(j["id"]) == int(joint_id):
                    return copy.deepcopy(j)
            raise ValueError("Invalid joint_id: {}".format(joint_id))

    def get_home_joints(self):
        # type: () -> List[float]
        with self._lock:
            ordered = sorted(self._data["joints"], key=lambda x: int(x["id"]))
            return [float(j["home"]) for j in ordered]

    def clamp_angle(self, joint_id, angle):
        # type: (int, float) -> Tuple[float, bool]
        with self._lock:
            spec = None
            for j in self._data["joints"]:
                if int(j["id"]) == int(joint_id):
                    spec = j
                    break
            if spec is None:
                raise ValueError("Invalid joint_id: {}".format(joint_id))

            enforce = bool(self._data.get("enforce_soft_limits", True))
            lo = float(spec["soft_min"] if enforce else spec["hw_min"])
            hi = float(spec["soft_max"] if enforce else spec["hw_max"])
            # Always respect hardware bounds as absolute ceiling
            lo = max(lo, float(spec["hw_min"]))
            hi = min(hi, float(spec["hw_max"]))

            val = float(angle)
            clamped = max(lo, min(hi, val))
            return clamped, (abs(clamped - val) > 1e-6)

    def clamp_joints(self, joints):
        # type: (List[float]) -> Tuple[List[float], bool]
        if len(joints) != 6:
            raise ValueError("Expected 6 joint angles, got {}".format(len(joints)))
        out = []
        any_clamped = False
        for idx, val in enumerate(joints):
            c, was_c = self.clamp_angle(idx + 1, float(val))
            out.append(c)
            if was_c:
                any_clamped = True
        return out, any_clamped

    def update_joint(
        self,
        joint_id,       # type: int
        soft_min=None,  # type: Optional[float]
        soft_max=None,  # type: Optional[float]
        home=None,      # type: Optional[float]
        zero_note=None  # type: Optional[str]
    ):
        # type: (...) -> Dict[str, Any]
        with self._lock:
            target = None
            for j in self._data["joints"]:
                if int(j["id"]) == int(joint_id):
                    target = j
                    break
            if target is None:
                raise ValueError("Invalid joint_id: {}".format(joint_id))

            hw_min = float(target["hw_min"])
            hw_max = float(target["hw_max"])
            new_min = float(target["soft_min"]) if soft_min is None else float(soft_min)
            new_max = float(target["soft_max"]) if soft_max is None else float(soft_max)
            new_home = float(target["home"]) if home is None else float(home)

            new_min = max(hw_min, min(hw_max, new_min))
            new_max = max(hw_min, min(hw_max, new_max))
            if new_min > new_max:
                raise ValueError("soft_min ({}) cannot exceed soft_max ({})".format(new_min, new_max))
            new_home = max(hw_min, min(hw_max, new_home))

            target["soft_min"] = round(new_min, 2)
            target["soft_max"] = round(new_max, 2)
            target["home"] = round(new_home, 2)
            if zero_note is not None:
                target["zero_note"] = str(zero_note)

            self._save_locked()
            return copy.deepcopy(self._data)

    def set_home_all(self, angles):
        # type: (List[float]) -> Dict[str, Any]
        if len(angles) != 6:
            raise ValueError("Expected 6 angles")
        with self._lock:
            for idx, val in enumerate(angles):
                j = self._data["joints"][idx]
                hw_min = float(j["hw_min"])
                hw_max = float(j["hw_max"])
                j["home"] = round(max(hw_min, min(hw_max, float(val))), 2)
            self._save_locked()
            return copy.deepcopy(self._data)

    def update_settings(self, enforce_soft_limits=None, default_move_time_ms=None):
        # type: (Optional[bool], Optional[int]) -> Dict[str, Any]
        with self._lock:
            if enforce_soft_limits is not None:
                self._data["enforce_soft_limits"] = bool(enforce_soft_limits)
            if default_move_time_ms is not None:
                t = int(default_move_time_ms)
                self._data["default_move_time_ms"] = max(100, min(5000, t))
            self._save_locked()
            return copy.deepcopy(self._data)

    def save_pose(self, name, joints, move_time_ms=1000, note="", pose_id=None):
        # type: (str, List[float], int, str, Optional[str]) -> Dict[str, Any]
        if len(joints) != 6:
            raise ValueError("Pose must have 6 joint angles")
        name = str(name).strip()
        if not name:
            raise ValueError("Pose name cannot be empty")
        clamped_hw = []
        with self._lock:
            for idx, val in enumerate(joints):
                j = self._data["joints"][idx]
                clamped_hw.append(round(max(float(j["hw_min"]), min(float(j["hw_max"]), float(val))), 2))

            poses = self._data.setdefault("poses", [])
            pid = pose_id or "pose_{}".format(int(time.time() * 1000))
            entry = {
                "id": pid,
                "name": name,
                "joints": clamped_hw,
                "move_time_ms": max(100, min(5000, int(move_time_ms))),
                "note": str(note or "").strip(),
            }
            replaced = False
            for i, p in enumerate(poses):
                if p.get("id") == pid:
                    poses[i] = entry
                    replaced = True
                    break
            if not replaced:
                poses.append(entry)
            self._save_locked()
            return copy.deepcopy(self._data)

    def get_pose(self, pose_id):
        # type: (str) -> Optional[Dict[str, Any]]
        with self._lock:
            for p in self._data.get("poses", []):
                if p.get("id") == pose_id:
                    return copy.deepcopy(p)
            return None

    def delete_pose(self, pose_id):
        # type: (str) -> Dict[str, Any]
        with self._lock:
            poses = self._data.get("poses", [])
            self._data["poses"] = [p for p in poses if p.get("id") != pose_id]
            self._save_locked()
            return copy.deepcopy(self._data)

    def reset_to_default(self):
        # type: () -> Dict[str, Any]
        with self._lock:
            self._data = self._load_json(self.default_path)
            self._save_locked()
            return copy.deepcopy(self._data)

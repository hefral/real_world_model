# -*- coding: utf-8 -*-
"""
Lazy-loaded USB camera reader for DOFBOT Jetson (/dev/video1).
Only opens the V4L2 device when at least one client requests video frames,
and releases it automatically after an idle timeout so Jetson CPU stays low.
Measures real capture FPS and resolution over a 1-second sliding window.
"""
from collections import deque
import glob
import os
import threading
import time
from typing import Deque, List, Optional, Tuple

try:
    import cv2
except Exception:
    cv2 = None


class LazyCamera(object):
    def __init__(self, preferred_device=None, width=640, height=480, fps=30, idle_timeout=6.0):
        # type: (Optional[int], int, int, int, float) -> None
        self.preferred_device = preferred_device
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.idle_timeout = float(idle_timeout)

        self._lock = threading.RLock()
        self._active_clients = 0
        self._last_access = 0.0
        self._running = False
        self._thread = None  # type: Optional[threading.Thread]
        self._device_used = None  # type: Optional[int]
        self._actual_width = 0
        self._actual_height = 0
        self._last_jpeg = None  # type: Optional[bytes]
        self._frame_seq = 0
        self._last_frame_ts = 0.0
        self._capture_times = deque()  # type: Deque[float]
        self._stream_times = deque()  # type: Deque[float]
        self._last_error = None  # type: Optional[str]

    def _candidate_devices(self):
        # type: () -> List[int]
        cands = []  # type: List[int]
        env_dev = os.environ.get("ARM_CAMERA_DEVICE")
        if env_dev and env_dev.strip().isdigit():
            cands.append(int(env_dev.strip()))
        if self.preferred_device is not None:
            cands.append(int(self.preferred_device))
        paths = sorted(glob.glob("/dev/video*"))
        for p in paths:
            suffix = p.replace("/dev/video", "")
            if suffix.isdigit():
                idx = int(suffix)
                if idx not in cands:
                    cands.append(idx)
        for idx in (1, 0, 2):
            if idx not in cands:
                cands.append(idx)
        return cands

    def acquire(self):
        # type: () -> None
        with self._lock:
            self._active_clients += 1
            self._last_access = time.time()
            self._ensure_started_locked()

    def release(self):
        # type: () -> None
        with self._lock:
            self._active_clients = max(0, self._active_clients - 1)
            self._last_access = time.time()
            if self._active_clients == 0:
                self._stream_times.clear()

    def _ensure_started_locked(self):
        # type: () -> None
        if self._running and self._thread is not None and self._thread.is_alive():
            return
        if cv2 is None:
            self._last_error = "OpenCV (cv2) not installed"
            return
        self._running = True
        self._last_error = None
        self._capture_times.clear()
        self._thread = threading.Thread(target=self._capture_loop, name="dofbot-camera")
        self._thread.daemon = True
        self._thread.start()

    def _open_camera(self):
        # type: () -> Tuple[Optional[object], Optional[int]]
        for idx in self._candidate_devices():
            cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(idx)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                cap.set(cv2.CAP_PROP_FPS, self.fps)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                return cap, idx
            cap.release()
        return None, None

    @staticmethod
    def _prune_and_fps(dq, now, window=1.5):
        # type: (Deque[float], float, float) -> float
        cutoff = now - window
        while dq and dq[0] < cutoff:
            dq.popleft()
        if len(dq) < 2:
            return 0.0
        span = dq[-1] - dq[0]
        if span <= 1e-4:
            return 0.0
        return (len(dq) - 1) / span

    def record_stream_frame(self):
        # type: () -> None
        now = time.time()
        with self._lock:
            self._stream_times.append(now)
            self._prune_and_fps(self._stream_times, now)

    def _capture_loop(self):
        # type: () -> None
        cap, idx = self._open_camera()
        if cap is None:
            with self._lock:
                self._last_error = "未检测到可用摄像头 (/dev/video*)"
                self._running = False
            return

        with self._lock:
            self._device_used = idx
            self._last_error = None

        try:
            while True:
                with self._lock:
                    if not self._running:
                        break
                    if self._active_clients <= 0 and (time.time() - self._last_access) > self.idle_timeout:
                        self._running = False
                        break

                ok, frame = cap.read()
                if ok and frame is not None:
                    h, w = frame.shape[:2]
                    ret, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                    if ret:
                        now = time.time()
                        with self._lock:
                            self._last_jpeg = buf.tobytes()
                            self._frame_seq += 1
                            self._last_frame_ts = now
                            self._actual_width = int(w)
                            self._actual_height = int(h)
                            self._capture_times.append(now)
                            self._prune_and_fps(self._capture_times, now)
                else:
                    time.sleep(0.05)
        finally:
            cap.release()
            with self._lock:
                self._device_used = None
                self._running = False
                self._capture_times.clear()
                self._stream_times.clear()

    def get_frame(self, timeout=2.5, last_seq=None):
        # type: (float, Optional[int]) -> Tuple[Optional[bytes], int]
        with self._lock:
            self._last_access = time.time()
            self._ensure_started_locked()

        deadline = time.time() + timeout
        while time.time() < deadline:
            with self._lock:
                has_fresh = (
                    self._last_jpeg is not None
                    and (time.time() - self._last_frame_ts) < 2.0
                    and (last_seq is None or self._frame_seq != last_seq)
                )
                if has_fresh:
                    return self._last_jpeg, self._frame_seq
                if not self._running and self._last_error:
                    return None, self._frame_seq
            time.sleep(0.01)
        return None, self._frame_seq

    def get_status(self):
        # type: () -> dict
        now = time.time()
        with self._lock:
            cap_fps = self._prune_and_fps(self._capture_times, now) if self._running else 0.0
            str_fps = self._prune_and_fps(self._stream_times, now) if self._active_clients > 0 else 0.0
            return {
                "available": cv2 is not None,
                "streaming": self._running,
                "device": self._device_used,
                "width": self._actual_width,
                "height": self._actual_height,
                "capture_fps": round(cap_fps, 1),
                "stream_fps": round(str_fps, 1),
                "active_clients": self._active_clients,
                "last_error": self._last_error,
            }

    def shutdown(self):
        # type: () -> None
        with self._lock:
            self._running = False
            self._active_clients = 0

# -*- coding: utf-8 -*-
"""
Tornado Web + WebSocket + REST + MJPEG server for DOFBOT Web console.
Compatible with Python 3.6.9 & Tornado 6.0.4 on Jetson Nano.
"""
import argparse
import json
import os
import signal
import sys
import time
from typing import Any, Dict, Set

import tornado.gen
import tornado.ioloop
import tornado.iostream
import tornado.web
import tornado.websocket

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from arm_controller import CalibrationStore, DofbotDriver
from server.camera import LazyCamera


class BaseAPIHandler(tornado.web.RequestHandler):
    def set_default_headers(self):
        self.set_header("Content-Type", "application/json; charset=utf-8")
        self.set_header("Cache-Control", "no-store")

    def read_json(self):
        # type: () -> Dict[str, Any]
        if not self.request.body:
            return {}
        try:
            return json.loads(self.request.body.decode("utf-8"))
        except Exception:
            raise tornado.web.HTTPError(400, reason="Invalid JSON payload")

    def write_ok(self, payload=None):
        # type: (Any) -> None
        data = {"ok": True}
        if isinstance(payload, dict):
            data.update(payload)
        self.write(json.dumps(data, ensure_ascii=False))

    def write_err(self, message, status=400):
        # type: (str, int) -> None
        self.set_status(status)
        self.write(json.dumps({"ok": False, "error": str(message)}, ensure_ascii=False))


class IndexHandler(tornado.web.RequestHandler):
    def get(self):
        index_path = os.path.join(PROJECT_ROOT, "web", "index.html")
        self.set_header("Content-Type", "text/html; charset=utf-8")
        self.set_header("Cache-Control", "no-store")
        with open(index_path, "rb") as f:
            self.write(f.read())


class HealthHandler(BaseAPIHandler):
    def get(self):
        state = self.application.driver.get_state()
        self.write_ok({
            "mode": state["mode"],
            "hardversion": state["hardversion"],
            "servos_online": state["servos_online"],
            "angles": state["angles"],
        })


class StateHandler(BaseAPIHandler):
    def get(self):
        self.write_ok({
            "state": self.application.driver.get_state(),
            "calibration": self.application.calibration.get_config(),
            "camera": self.application.camera.get_status(),
        })


class JointMoveHandler(BaseAPIHandler):
    def post(self):
        body = self.read_json()
        try:
            joint_id = int(body["id"])
            angle = float(body["angle"])
            time_ms = body.get("time_ms")
            state, clamped = self.application.driver.move_joint(joint_id, angle, time_ms)
            self.application.broadcast_state()
            self.write_ok({"state": state, "clamped": clamped})
        except Exception as e:
            self.write_err(str(e), 400)


class AllJointsMoveHandler(BaseAPIHandler):
    def post(self):
        body = self.read_json()
        try:
            joints = body["joints"]
            time_ms = body.get("time_ms")
            state, clamped = self.application.driver.move_all(joints, time_ms)
            self.application.broadcast_state()
            self.write_ok({"state": state, "clamped": clamped})
        except Exception as e:
            self.write_err(str(e), 400)


class TorqueHandler(BaseAPIHandler):
    def post(self):
        body = self.read_json()
        try:
            enabled = bool(body["enabled"])
            state = self.application.driver.set_torque(enabled)
            self.application.broadcast_state()
            self.write_ok({"state": state})
        except Exception as e:
            self.write_err(str(e), 400)


class SyncTargetsHandler(BaseAPIHandler):
    def post(self):
        targets = self.application.driver.sync_targets_from_actual()
        self.application.broadcast_state()
        self.write_ok({"targets": targets, "state": self.application.driver.get_state()})


class PingHandler(BaseAPIHandler):
    def post(self):
        pings = self.application.driver.ping_servos()
        self.application.broadcast_state()
        self.write_ok({"pings": [hex(p) if p is not None else None for p in pings], "state": self.application.driver.get_state()})


class ObservedResetHandler(BaseAPIHandler):
    def post(self):
        self.application.driver.reset_observed()
        self.application.broadcast_state()
        self.write_ok({"state": self.application.driver.get_state()})


class JointCalibrationHandler(BaseAPIHandler):
    def post(self):
        body = self.read_json()
        try:
            cfg = self.application.calibration.update_joint(
                joint_id=int(body["id"]),
                soft_min=body.get("soft_min"),
                soft_max=body.get("soft_max"),
                home=body.get("home"),
                zero_note=body.get("zero_note"),
            )
            self.application.broadcast_calibration(cfg)
            self.write_ok({"calibration": cfg})
        except Exception as e:
            self.write_err(str(e), 400)


class CalibrationSettingsHandler(BaseAPIHandler):
    def post(self):
        body = self.read_json()
        try:
            cfg = self.application.calibration.update_settings(
                enforce_soft_limits=body.get("enforce_soft_limits"),
                default_move_time_ms=body.get("default_move_time_ms"),
            )
            self.application.broadcast_calibration(cfg)
            self.write_ok({"calibration": cfg})
        except Exception as e:
            self.write_err(str(e), 400)


class CalibrationSetHomeCurrentHandler(BaseAPIHandler):
    def post(self):
        state = self.application.driver.get_state()
        angles = state["angles"]
        if any(a is None for a in angles):
            self.write_err("部分舵机角度读取失败，无法设为当前 Home 零位", 400)
            return
        cfg = self.application.calibration.set_home_all([float(a) for a in angles])
        self.application.broadcast_calibration(cfg)
        self.write_ok({"calibration": cfg})


class CalibrationResetHandler(BaseAPIHandler):
    def post(self):
        cfg = self.application.calibration.reset_to_default()
        self.application.broadcast_calibration(cfg)
        self.write_ok({"calibration": cfg})


class PosesHandler(BaseAPIHandler):
    def post(self):
        body = self.read_json()
        try:
            joints = body.get("joints")
            if joints is None:
                angles = self.application.driver.get_state()["angles"]
                if any(a is None for a in angles):
                    raise ValueError("当前舵机角度不完整，请重试")
                joints = [float(a) for a in angles]
            cfg = self.application.calibration.save_pose(
                name=body.get("name", ""),
                joints=joints,
                move_time_ms=body.get("move_time_ms", 1000),
                note=body.get("note", ""),
                pose_id=body.get("id"),
            )
            self.application.broadcast_calibration(cfg)
            self.write_ok({"calibration": cfg})
        except Exception as e:
            self.write_err(str(e), 400)


class PoseItemHandler(BaseAPIHandler):
    def delete(self, pose_id):
        cfg = self.application.calibration.delete_pose(pose_id)
        self.application.broadcast_calibration(cfg)
        self.write_ok({"calibration": cfg})


class PoseGoHandler(BaseAPIHandler):
    def post(self, pose_id):
        pose = self.application.calibration.get_pose(pose_id)
        if pose is None:
            self.write_err("未找到点位: {}".format(pose_id), 404)
            return
        body = self.read_json()
        time_ms = body.get("time_ms") or pose.get("move_time_ms") or 1000
        try:
            state, clamped = self.application.driver.move_all(pose["joints"], time_ms)
            self.application.broadcast_state()
            self.write_ok({"state": state, "clamped": clamped, "pose": pose})
        except Exception as e:
            self.write_err(str(e), 400)


class HomeGoHandler(BaseAPIHandler):
    def post(self):
        body = self.read_json()
        joints = self.application.calibration.get_home_joints()
        time_ms = body.get("time_ms") or 1200
        try:
            state, clamped = self.application.driver.move_all(joints, time_ms)
            self.application.broadcast_state()
            self.write_ok({"state": state, "clamped": clamped})
        except Exception as e:
            self.write_err(str(e), 400)


class BuzzerHandler(BaseAPIHandler):
    def post(self):
        body = self.read_json()
        delay = body.get("delay", 2)
        self.application.driver.beep(delay)
        self.write_ok()


class RgbHandler(BaseAPIHandler):
    def post(self):
        body = self.read_json()
        self.application.driver.set_rgb(
            body.get("r", 0), body.get("g", 0), body.get("b", 0)
        )
        self.write_ok()


class CameraSnapshotHandler(tornado.web.RequestHandler):
    def get(self):
        frame, _ = self.application.camera.get_frame(timeout=3.0)
        if frame is None:
            self.set_status(503)
            self.set_header("Content-Type", "application/json; charset=utf-8")
            self.write(json.dumps({"ok": False, "error": self.application.camera.get_status().get("last_error") or "Camera unavailable"}, ensure_ascii=False))
            return
        self.set_header("Content-Type", "image/jpeg")
        self.set_header("Cache-Control", "no-store")
        self.write(frame)


class CameraStreamHandler(tornado.web.RequestHandler):
    @tornado.gen.coroutine
    def get(self):
        self.set_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.set_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.set_header("Pragma", "no-cache")
        self.application.camera.acquire()
        last_seq = None
        try:
            while True:
                frame, seq = self.application.camera.get_frame(timeout=2.0, last_seq=last_seq)
                if frame is None:
                    break
                last_seq = seq
                chunk = (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    b"Content-Length: " + str(len(frame)).encode("ascii") + b"\r\n\r\n"
                    + frame + b"\r\n"
                )
                try:
                    self.write(chunk)
                    yield self.flush()
                    self.application.camera.record_stream_frame()
                except tornado.iostream.StreamClosedError:
                    break
                yield tornado.gen.sleep(0.005)
        finally:
            self.application.camera.release()


class TelemetryWebSocketHandler(tornado.websocket.WebSocketHandler):
    def check_origin(self, origin):
        return True

    def open(self):
        self.application.ws_clients.add(self)
        self.write_message(json.dumps({
            "type": "init",
            "state": self.application.driver.get_state(),
            "calibration": self.application.calibration.get_config(),
            "camera": self.application.camera.get_status(),
        }, ensure_ascii=False))

    def on_close(self):
        self.application.ws_clients.discard(self)

    def on_message(self, message):
        try:
            req = json.loads(message)
            cmd = req.get("cmd")
            if cmd == "move_joint":
                state, clamped = self.application.driver.move_joint(
                    int(req["id"]), float(req["angle"]), req.get("time_ms")
                )
                self.write_message(json.dumps({
                    "type": "ack",
                    "cmd": cmd,
                    "ok": True,
                    "clamped": clamped,
                    "state": state,
                }, ensure_ascii=False))
                self.application.broadcast_state()
            elif cmd == "move_all":
                state, clamped = self.application.driver.move_all(
                    req["joints"], req.get("time_ms")
                )
                self.write_message(json.dumps({
                    "type": "ack",
                    "cmd": cmd,
                    "ok": True,
                    "clamped": clamped,
                    "state": state,
                }, ensure_ascii=False))
                self.application.broadcast_state()
            elif cmd == "set_torque":
                state = self.application.driver.set_torque(bool(req["enabled"]))
                self.write_message(json.dumps({
                    "type": "ack",
                    "cmd": cmd,
                    "ok": True,
                    "state": state,
                }, ensure_ascii=False))
                self.application.broadcast_state()
            elif cmd == "sync_targets":
                self.application.driver.sync_targets_from_actual()
                self.application.broadcast_state()
            elif cmd == "ping":
                self.write_message(json.dumps({"type": "pong", "ts": time.time()}))
        except Exception as e:
            self.write_message(json.dumps({
                "type": "error",
                "error": str(e),
            }, ensure_ascii=False))


class CachedStaticFileHandler(tornado.web.StaticFileHandler):
    def set_extra_headers(self, path):
        self.set_header("Cache-Control", "public, max-age=86400")


class DofbotWebApplication(tornado.web.Application):
    def __init__(self, driver, calibration, camera):
        # type: (DofbotDriver, CalibrationStore, LazyCamera) -> None
        self.driver = driver
        self.calibration = calibration
        self.camera = camera
        self.ws_clients = set()  # type: Set[TelemetryWebSocketHandler]

        web_dir = os.path.join(PROJECT_ROOT, "web")
        assets_dir = os.path.join(PROJECT_ROOT, "assets")
        handlers = [
            (r"/", IndexHandler),
            (r"/api/health", HealthHandler),
            (r"/api/state", StateHandler),
            (r"/api/joint", JointMoveHandler),
            (r"/api/joints", AllJointsMoveHandler),
            (r"/api/torque", TorqueHandler),
            (r"/api/sync_targets", SyncTargetsHandler),
            (r"/api/ping", PingHandler),
            (r"/api/observed/reset", ObservedResetHandler),
            (r"/api/calibration/joint", JointCalibrationHandler),
            (r"/api/calibration/settings", CalibrationSettingsHandler),
            (r"/api/calibration/set_home_current", CalibrationSetHomeCurrentHandler),
            (r"/api/calibration/reset", CalibrationResetHandler),
            (r"/api/poses", PosesHandler),
            (r"/api/poses/([^/]+)", PoseItemHandler),
            (r"/api/poses/([^/]+)/go", PoseGoHandler),
            (r"/api/home/go", HomeGoHandler),
            (r"/api/buzzer", BuzzerHandler),
            (r"/api/rgb", RgbHandler),
            (r"/api/camera/stream", CameraStreamHandler),
            (r"/api/camera/snapshot", CameraSnapshotHandler),
            (r"/ws", TelemetryWebSocketHandler),
            (r"/assets/(.*)", CachedStaticFileHandler, {"path": assets_dir}),
            (r"/static/(.*)", tornado.web.StaticFileHandler, {"path": web_dir}),
        ]
        super(DofbotWebApplication, self).__init__(handlers)

    def _broadcast(self, payload):
        # type: (Dict[str, Any]) -> None
        if not self.ws_clients:
            return
        raw = json.dumps(payload, ensure_ascii=False)
        dead = []
        for client in list(self.ws_clients):
            try:
                client.write_message(raw)
            except Exception:
                dead.append(client)
        for c in dead:
            self.ws_clients.discard(c)

    def broadcast_state(self):
        # type: () -> None
        self._broadcast({
            "type": "state",
            "state": self.driver.get_state(),
            "camera": self.camera.get_status(),
        })

    def broadcast_calibration(self, cfg):
        # type: (Dict[str, Any]) -> None
        self._broadcast({
            "type": "calibration",
            "calibration": cfg,
        })


def main():
    parser = argparse.ArgumentParser(description="DOFBOT Web Console Server")
    parser.add_argument("--host", default="0.0.0.0", help="Listen host (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8090, help="Listen port (default: 8090)")
    parser.add_argument("--mock", action="store_true", help="Run in mock mode without Arm_Lib hardware")
    parser.add_argument("--camera", type=int, default=None, help="Preferred V4L2 camera index (e.g. 1)")
    args = parser.parse_args()

    calibration = CalibrationStore(PROJECT_ROOT)
    driver = DofbotDriver(calibration=calibration, mock=args.mock, poll_interval=0.12)
    camera = LazyCamera(preferred_device=args.camera)

    app = DofbotWebApplication(driver=driver, calibration=calibration, camera=camera)
    app.listen(args.port, address=args.host)

    ioloop = tornado.ioloop.IOLoop.current()
    broadcaster = tornado.ioloop.PeriodicCallback(app.broadcast_state, 150)
    broadcaster.start()

    def _handle_signal(signum, frame):
        print("[server] Received signal {}, shutting down...".format(signum))
        ioloop.add_callback_from_signal(ioloop.stop)

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    print(
        "[server] DOFBOT Web Console listening on http://{}:{} (mode={}, hardversion={})".format(
            args.host, args.port, driver.mode, driver.get_state().get("hardversion")
        )
    )
    try:
        ioloop.start()
    finally:
        broadcaster.stop()
        camera.shutdown()
        driver.shutdown()
        print("[server] Shutdown complete.")


if __name__ == "__main__":
    main()

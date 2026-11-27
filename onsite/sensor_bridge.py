#!/usr/bin/env python3
"""Read-only sensor bridge, run inside the EX001 robot container (ROS 2, host network).

* Serves the latest head depth frame with its camera models and transforms at http://127.0.0.1:<port>/frame
  (an .npz, see `frame_npz`) and a JSON status at /health. The public_v2 stream carries no depth or TF.
* Prints both grippers' measured position / velocity / effort as JSON lines on stdout (decimated from 250 Hz),
  so a run can line grasp events up with the jaw signals (2026-11-27: the tactile and motor-status topics have
  no publisher; /<arm>_gripper/dynamic_joint_states is the only jaw force signal).
* Prints both arms' estimated external wrench (/<arm>/wrench_ext_local, link6 frame) at 50 Hz, with the force also
  rotated into base_link and minus the mean of the first second (arms at rest after homing: the estimate reads a
  few newtons at rest). Recorded only, to set contact / held-roll thresholds later.
* Keeps the head pitch / yaw (/head/joint_states), served in /health and /frame and printed at 2 Hz.

It subscribes only; it never publishes or calls a service. It exits when stdin closes (the launcher's stop).

usage (from the host): docker exec -i <container> bash -c 'source /opt/xr/bot/setup.bash; exec python3 -u -c "$1" "$2"' \
                         _ "$(cat sensor_bridge.py)" <port>
"""
import io
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.time import Time
import tf2_ros
from control_msgs.msg import DynamicJointState
from geometry_msgs.msg import WrenchStamped
from sensor_msgs.msg import CameraInfo, CompressedImage, Image, JointState

BASE = "base_link"
DEPTH_TOPIC = "/camera_head_front/depth/image_raw"
DEPTH_INFO = "/camera_head_front/depth/camera_info"
COLOR_INFO = "/camera_head_front/color/camera_info"
COLOR_JPEG = "/camera_head_front/color/image_raw/compressed"
GRIPPERS = {"left": "/left_gripper/dynamic_joint_states", "right": "/right_gripper/dynamic_joint_states"}
TIPS = {arm: (f"{arm}_arm_gripper_left_tip_link", f"{arm}_arm_gripper_right_tip_link") for arm in GRIPPERS}
GRIPPER_EVERY = 5          # 250 Hz -> 50 Hz on stdout
WRENCHES = {"left": "/left_arm/wrench_ext_local", "right": "/right_arm/wrench_ext_local"}
WRENCH_EVERY = 5           # 250 Hz -> 50 Hz
WRENCH_BASELINE = 50       # logged samples (1 s) averaged as the at-rest offset
HEAD = "/head/joint_states"


def matrix(transform) -> np.ndarray:
    t, q = transform.transform.translation, transform.transform.rotation
    x, y, z, w = q.x, q.y, q.z, q.w
    m = np.eye(4)
    m[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    m[:3, 3] = [t.x, t.y, t.z]
    return m


def stamp_ns(header) -> int:
    return header.stamp.sec * 1_000_000_000 + header.stamp.nanosec


class Bridge(Node):
    def __init__(self):
        super().__init__("embodied_sensor_bridge")
        self.lock = threading.Lock()
        self.depth = self.depth_info = self.color_info = self.color = None
        self.counts = dict.fromkeys(GRIPPERS, 0)
        self.wrench_counts = dict.fromkeys(WRENCHES, 0)
        self.wrench_rest = {arm: [] for arm in WRENCHES}
        self.wrench_offset = {}
        self.head = None
        self.head_printed = 0.0
        self.tf = tf2_ros.Buffer()
        self.listener = tf2_ros.TransformListener(self.tf, self)
        self.create_subscription(Image, DEPTH_TOPIC, self.on_depth, 2)
        self.create_subscription(CameraInfo, DEPTH_INFO, lambda m: setattr(self, "depth_info", m), 2)
        self.create_subscription(CameraInfo, COLOR_INFO, lambda m: setattr(self, "color_info", m), 2)
        self.create_subscription(CompressedImage, COLOR_JPEG, lambda m: setattr(self, "color", m), 2)
        for arm, topic in GRIPPERS.items():
            self.create_subscription(DynamicJointState, topic, lambda m, arm=arm: self.on_gripper(arm, m), 10)
        for arm, topic in WRENCHES.items():
            self.create_subscription(WrenchStamped, topic, lambda m, arm=arm: self.on_wrench(arm, m), 10)
        self.create_subscription(JointState, HEAD, self.on_head, 10)

    def on_depth(self, msg):
        with self.lock:
            self.depth = msg

    def on_gripper(self, arm, msg):
        self.counts[arm] += 1
        if self.counts[arm] % GRIPPER_EVERY or not msg.interface_values:
            return
        values = dict(zip(msg.interface_values[0].interface_names, msg.interface_values[0].values))
        print(json.dumps({"event": "gripper", "arm": arm, "stamp_ns": stamp_ns(msg.header),
                          "pos": round(values.get("position", float("nan")), 5),
                          "vel": round(values.get("velocity", float("nan")), 5),
                          "eff": round(values.get("effort", float("nan")), 4)}), flush=True)

    def on_wrench(self, arm, msg):
        self.wrench_counts[arm] += 1
        if self.wrench_counts[arm] % WRENCH_EVERY:
            return
        f, t = msg.wrench.force, msg.wrench.torque
        local = np.array([f.x, f.y, f.z])
        rot = self.lookup(BASE, msg.header.frame_id)
        base = None if rot is None else rot[:3, :3] @ local
        entry = {"event": "wrench", "arm": arm, "stamp_ns": stamp_ns(msg.header),
                 "f_local": np.round(local, 3).tolist(), "t_local": [round(t.x, 3), round(t.y, 3), round(t.z, 3)],
                 "f_base": None if base is None else np.round(base, 3).tolist()}
        if base is not None:
            rest = self.wrench_rest[arm]
            if arm not in self.wrench_offset:
                rest.append(base)
                if len(rest) >= WRENCH_BASELINE:
                    self.wrench_offset[arm] = np.mean(rest, axis=0)
                    print(json.dumps({"event": "wrench_baseline", "arm": arm,
                                      "f_base": np.round(self.wrench_offset[arm], 3).tolist(),
                                      "spread": np.round(np.std(rest, axis=0), 3).tolist()}), flush=True)
            else:
                entry["f_base_delta"] = np.round(base - self.wrench_offset[arm], 3).tolist()
        print(json.dumps(entry), flush=True)

    def on_head(self, msg):
        joints = dict(zip(msg.name, msg.position))
        if "head_pitch_joint" not in joints:
            return
        self.head = {"pitch": round(joints["head_pitch_joint"], 4), "yaw": round(joints.get("head_yaw_joint", 0.0), 4),
                     "stamp_ns": stamp_ns(msg.header)}
        if time.monotonic() - self.head_printed >= 0.5:
            self.head_printed = time.monotonic()
            print(json.dumps({"event": "head", **self.head}), flush=True)

    def lookup(self, target, source):
        try:
            return matrix(self.tf.lookup_transform(target, source, Time()))
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException, tf2_ros.ExtrapolationException):
            return None

    def frame_npz(self) -> bytes | None:
        with self.lock:
            depth = self.depth
        color = self.color
        if depth is None or self.depth_info is None or self.color_info is None or depth.encoding != "16UC1":
            return None
        frame_depth, frame_color = depth.header.frame_id, self.color_info.header.frame_id
        base_depth = self.lookup(BASE, frame_depth)
        color_depth = self.lookup(frame_color, frame_depth)
        if base_depth is None or color_depth is None:
            return None
        tips = {}
        for arm, (a, b) in TIPS.items():
            pa, pb = self.lookup(BASE, a), self.lookup(BASE, b)
            if pa is not None and pb is not None:
                tips[arm] = (pa[:3, 3] + pb[:3, 3]) / 2
        dtype = ">u2" if depth.is_bigendian else "<u2"
        image = np.frombuffer(bytes(depth.data), dtype=dtype).reshape(depth.height, depth.step // 2)[:, :depth.width]
        out = io.BytesIO()
        np.savez(out, depth_mm=image.astype(np.uint16), depth_k=np.array(self.depth_info.k, float),
                 depth_d=np.array(self.depth_info.d, float), color_k=np.array(self.color_info.k, float),
                 color_d=np.array(self.color_info.d, float),
                 color_size=np.array([self.color_info.width, self.color_info.height]),
                 base_from_depth=base_depth, color_from_depth=color_depth,
                 tip_left=tips.get("left", np.full(3, np.nan)), tip_right=tips.get("right", np.full(3, np.nan)),
                 stamp_ns=np.array(stamp_ns(depth.header)), served_ns=np.array(time.time_ns()),
                 color_jpeg=np.frombuffer(bytes(color.data), np.uint8) if color is not None else np.zeros(0, np.uint8),
                 color_stamp_ns=np.array(stamp_ns(color.header) if color is not None else 0),
                 head_pitch=np.array(self.head["pitch"] if self.head else np.nan))
        return out.getvalue()

    def health(self) -> dict:
        depth = self.depth
        return {"depth": depth is not None, "depth_info": self.depth_info is not None,
                "color_info": self.color_info is not None,
                "depth_age_s": None if depth is None else round(time.time() - stamp_ns(depth.header) / 1e9, 3),
                "gripper_messages": dict(self.counts), "wrench_messages": dict(self.wrench_counts),
                "head": self.head}


def serve(bridge: Bridge, port: int) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/health":
                body, kind, status = json.dumps(bridge.health()).encode(), "application/json", 200
            elif self.path == "/frame":
                body = bridge.frame_npz()
                kind, status = "application/octet-stream", 200 if body else 503
                body = body or b"no complete depth frame with transforms yet"
            else:
                body, kind, status = b"not found", "text/plain", 404
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8012
    rclpy.init()
    bridge = Bridge()
    server = serve(bridge, port)
    stop = threading.Event()
    threading.Thread(target=lambda: (sys.stdin.read(), stop.set()), daemon=True).start()
    print(json.dumps({"event": "sensor_bridge_ready", "port": port}), flush=True)
    try:
        while not stop.is_set() and rclpy.ok():
            rclpy.spin_once(bridge, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        bridge.destroy_node()
        rclpy.try_shutdown()
        print(json.dumps({"event": "sensor_bridge_stopped", "gripper_messages": bridge.counts,
                          "wrench_messages": bridge.wrench_counts}), flush=True)


if __name__ == "__main__":
    main()

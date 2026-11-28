#!/usr/bin/env python3
"""Read-only live ROS 2 feed for the monitor, run inside the EX001 robot container (host network).

Serves on 127.0.0.1:<port>:
  /image/<front|left_wrist|right_wrist|chassis>  latest compressed JPEG from the camera topic
  /state                                         latest jaws, head, lift and per-camera age as JSON
It subscribes only and exits when stdin closes.
"""
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import rclpy
from control_msgs.msg import DynamicJointState
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage, JointState

CAMERAS = {
    "front": "/camera_head_front/color/image_raw/compressed",
    "left_wrist": "/camera1/usb_cam1/image_raw/image_compressed",
    "right_wrist": "/camera3/usb_cam3/image_raw/image_compressed",
    "chassis": "/camera_chassis_front/color/image_raw/compressed",
}
GRIPPERS = {"left": "/left_gripper/dynamic_joint_states", "right": "/right_gripper/dynamic_joint_states"}


class Live(Node):
    def __init__(self):
        super().__init__("embodied_monitor_live")
        self.images, self.image_t = {}, {}
        self.jaw, self.head, self.lift = {}, None, None
        for name, topic in CAMERAS.items():
            self.create_subscription(CompressedImage, topic, lambda m, n=name: self.on_image(n, m), 2)
        for arm, topic in GRIPPERS.items():
            self.create_subscription(DynamicJointState, topic, lambda m, a=arm: self.on_jaw(a, m), 5)
        self.create_subscription(JointState, "/head/joint_states", self.on_head, 5)
        self.create_subscription(JointState, "/lift/joint_states", self.on_lift, 5)

    def on_image(self, name, msg):
        self.images[name] = bytes(msg.data)
        self.image_t[name] = time.time()

    def on_jaw(self, arm, msg):
        if msg.interface_values:
            v = dict(zip(msg.interface_values[0].interface_names, msg.interface_values[0].values))
            self.jaw[arm] = {"pos": round(v.get("position", 0.0), 4), "vel": round(v.get("velocity", 0.0), 4),
                             "eff": round(v.get("effort", 0.0), 3), "t": time.time()}

    def on_head(self, msg):
        j = dict(zip(msg.name, msg.position))
        self.head = {"pitch": round(j.get("head_pitch_joint", 0.0), 4), "yaw": round(j.get("head_yaw_joint", 0.0), 4),
                     "t": time.time()}

    def on_lift(self, msg):
        if msg.position:
            self.lift = {"m": round(msg.position[0], 4), "t": time.time()}

    def state(self):
        now = time.time()
        return {"jaw": self.jaw, "head": self.head, "lift": self.lift,
                "camera_age_s": {k: round(now - t, 2) for k, t in self.image_t.items()}, "t": now}


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8013
    rclpy.init()
    node = Live()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/state":
                body, kind = json.dumps(node.state()).encode(), "application/json"
            elif self.path.startswith("/image/") and self.path[7:] in node.images:
                body, kind = node.images[self.path[7:]], "image/jpeg"
            else:
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    stop = threading.Event()
    threading.Thread(target=lambda: (sys.stdin.read(), stop.set()), daemon=True).start()
    print(json.dumps({"event": "monitor_live_ready", "port": port}), flush=True)
    try:
        while not stop.is_set() and rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.1)
    finally:
        server.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

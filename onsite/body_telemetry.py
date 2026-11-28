"""Read the OEM odometry, safety and navigation mode from inside the robot client."""
import json
import math
import time

import rclpy
from nav_msgs.msg import Odometry
from protocol.msg import DeviceStatus, SafetyNavState
from protocol.srv import GetInferNavigationMode
from rclpy.qos import qos_profile_sensor_data


def main():
    rclpy.init()
    node = rclpy.create_node("embodied_body_telemetry")
    received = {}
    try:
        for topic, kind, key in (
            ("/odom", Odometry, "odom"),
            ("/local_nav/safety_nav_state", SafetyNavState, "safety"),
            ("/application/device_status", DeviceStatus, "device"),
        ):
            node.create_subscription(kind, topic, lambda msg, key=key: received.update(
                {key: (time.monotonic(), msg)}), qos_profile_sensor_data)
        nav = node.create_client(GetInferNavigationMode, "/x2robot_infer/get_navigation_mode")
        mode = nav.call_async(GetInferNavigationMode.Request()) if nav.wait_for_service(0.4) else None
        deadline = time.monotonic() + 0.8
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.05)

        def fresh(key):
            at, message = received.get(key, (0, None))
            return message if time.monotonic() - at < 0.6 else None

        odom, safety, device = (fresh(key) for key in ("odom", "safety", "device"))
        pose, speed = None, None
        if odom is not None:
            p, q = odom.pose.pose.position, odom.pose.pose.orientation
            pose = [p.x, p.y, math.atan2(2 * (q.w*q.z + q.x*q.y), 1 - 2 * (q.y*q.y + q.z*q.z))]
            v = odom.twist.twist
            speed = max(abs(v.linear.x), abs(v.linear.y), abs(v.angular.z))
            if not all(math.isfinite(value) for value in (*pose, speed)):
                pose, speed = None, None
        reply = mode.result() if mode is not None and mode.done() else None
        clearance = None
        if (safety is not None and safety.safety_mode_enable and not safety.safety_strategy_triggered
                and math.isfinite(safety.obs_distance)):
            clearance = safety.obs_distance
        print(json.dumps({
            "pose": pose, "speed": speed, "clearance": clearance,
            "nav_avoidance": bool(reply and reply.success and reply.mode == 1),
            "healthy": bool(device is not None and not (device.error_code or device.estop_status.type)),
        }, allow_nan=False))
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

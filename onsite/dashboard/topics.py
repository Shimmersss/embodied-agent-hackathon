"""Robot topic overview grouped by the onsite script that reads each topic (moved from dashboard_server)."""
from __future__ import annotations

import math

from .snapshots import _quat_to_rpy, _quat_to_yaw


def build_topics_view(snapshot_payload: dict, latest_chunk: dict | None = None,
                      live_body: dict | None = None, calibration_meta: dict | None = None) -> dict:
    """Structure all robot topics read across onsite/ scripts for debugging."""
    raw = snapshot_payload.get("raw") or {}
    kind = snapshot_payload.get("kind", "empty")
    is_calib_state = kind == "calib"

    # Parse Odometry (/odom)
    odom = raw.get("odom") or {}
    pose_obj = odom.get("pose", {}).get("pose", {})
    twist_obj = odom.get("twist", {}).get("twist", {})
    odom_pos = pose_obj.get("position", {})
    odom_ori = pose_obj.get("orientation", {})
    lin = twist_obj.get("linear", {})
    ang = twist_obj.get("angular", {})
    if live_body and live_body.get("pose") is not None:
        pose_xy_yaw = live_body["pose"]
        speed_max = live_body.get("speed", 0.0)
    elif odom_pos:
        pose_xy_yaw = [round(float(odom_pos.get("x", 0.0)), 5),
                       round(float(odom_pos.get("y", 0.0)), 5),
                       round(_quat_to_yaw(odom_ori), 5)]
        speed_max = round(max(abs(float(lin.get("x", 0))), abs(float(lin.get("y", 0))), abs(float(ang.get("z", 0)))), 5)
    else:
        pose_xy_yaw = None
        speed_max = None

    # Parse DeviceStatus (/application/device_status)
    dev = raw.get("device") or {}
    estop = dev.get("estop_status") or {}
    ws = dev.get("work_status") or {}
    inf = ws.get("inference_info") or {}
    bench = inf.get("benchmark_status") or {}
    # No device status in this frame means "unknown", not "unhealthy".
    healthy = (live_body.get("healthy") if live_body else
               (not (dev.get("error_code", 0) or estop.get("type", 0)) if dev else None))

    # Parse JointStates (/ex001/joint_states, /joint_states, /lift/joint_states, /left|right_gripper/joint_states)
    joints_msg = raw.get("joints") or {}
    j_names = joints_msg.get("name") or []
    j_pos = joints_msg.get("position") or []
    j_vel = joints_msg.get("velocity") or []
    j_eff = joints_msg.get("effort") or []
    joint_rows = []
    for i, name in enumerate(j_names):
        joint_rows.append({
            "name": name,
            "position": round(float(j_pos[i]), 5) if i < len(j_pos) else None,
            "velocity": round(float(j_vel[i]), 5) if i < len(j_vel) else None,
            "effort": round(float(j_eff[i]), 4) if i < len(j_eff) else None,
        })
    j_map = {r["name"]: r for r in joint_rows}

    lift_msg = raw.get("lift") or {}
    lift_val = (lift_msg.get("position") or [None])[0]
    if lift_val is None and "lift_joint" in j_map:
        lift_val = j_map["lift_joint"]["position"]
    if lift_val is None and is_calib_state:
        lift_val = (raw.get("state") or {}).get("lift")

    head_yaw = j_map.get("head_yaw_joint", {}).get("position")
    head_pitch = j_map.get("head_pitch_joint", {}).get("position")
    if head_yaw is None and is_calib_state:
        hp = (raw.get("state") or {}).get("head_pose")
        if isinstance(hp, list) and len(hp) == 2:
            head_yaw, head_pitch = hp[0], hp[1]

    # Gripper gaps from TF transforms in snapshot.json
    transforms = raw.get("transforms") or {}
    def _tip_gap(prefix: str):
        t1 = transforms.get(f"{prefix}_arm_gripper_left_tip_link", {}).get("transform", {}).get("translation")
        t2 = transforms.get(f"{prefix}_arm_gripper_right_tip_link", {}).get("transform", {}).get("translation")
        if not t1 or not t2:
            return None
        return round(math.dist((t1["x"], t1["y"], t1["z"]), (t2["x"], t2["y"], t2["z"])) * 1000.0, 2)

    left_gap_mm = _tip_gap("left")
    right_gap_mm = _tip_gap("right")

    # End-effector poses (/left_arm/end_pose, /right_arm/end_pose or public_v2 state)
    chunk_state = (latest_chunk or {}).get("state") or (raw.get("state") if is_calib_state else {}) or {}
    left_pose_ros = raw.get("left_pose", {}).get("pose")
    right_pose_ros = raw.get("right_pose", {}).get("pose")

    def _ee_summary(arm_key: str, ros_pose: dict | None, grip_joint: str, gap_mm: float | None):
        if arm_key in chunk_state:
            st = chunk_state[arm_key]
            g_api = float(st.get("gripper", 0.0))
            return {
                "source": "public_v2 / action_audit",
                "position": [round(float(v), 5) for v in st.get("position", [0, 0, 0])],
                "rotation_rpy": [round(float(v), 4) for v in st.get("rotation_rpy", [0, 0, 0])],
                "gripper_api": round(g_api, 4),
                "gripper_norm": round(max(0.0, min(1.0, g_api / 1.526)), 4),
                "gripper_joint_rad": j_map.get(grip_joint, {}).get("position"),
                "finger_gap_mm": gap_mm,
            }
        if ros_pose:
            p = ros_pose.get("position", {})
            o = ros_pose.get("orientation", {})
            g_rad = j_map.get(grip_joint, {}).get("position")
            return {
                "source": f"/{arm_key.replace('_ee', '_arm')}/end_pose",
                "position": [round(float(p.get("x", 0)), 5), round(float(p.get("y", 0)), 5), round(float(p.get("z", 0)), 5)],
                "rotation_rpy": _quat_to_rpy(o),
                "gripper_api": round(max(0.0, float(g_rad or 0.0)) * (1.526 / 1.89), 4) if g_rad is not None else None,
                "gripper_norm": round(max(0.0, float(g_rad or 0.0)) / 1.89, 4) if g_rad is not None else None,
                "gripper_joint_rad": g_rad,
                "finger_gap_mm": gap_mm,
            }
        return None

    left_ee = _ee_summary("left_ee", left_pose_ros, "left_arm_gripper", left_gap_mm)
    right_ee = _ee_summary("right_ee", right_pose_ros, "right_arm_gripper", right_gap_mm)

    # Color & depth timestamps
    head_stamp = (raw.get("head_image") or raw.get("front") or {}).get("header", {}).get("stamp")
    depth_stamp = (raw.get("head_depth") or raw.get("depth") or {}).get("header", {}).get("stamp")
    sync_gap_ms = None
    if head_stamp and depth_stamp:
        t1 = head_stamp["sec"] * 1_000_000_000 + head_stamp["nanosec"]
        t2 = depth_stamp["sec"] * 1_000_000_000 + depth_stamp["nanosec"]
        sync_gap_ms = round(abs(t1 - t2) / 1e6, 2)

    return {
        "source_groups": [
            {
                "script": "onsite/body_telemetry.py & chassis_pregrasp.py",
                "role": "底盘里程计、避障净空、导航模式与设备健康检查",
                "topics": [
                    {
                        "topic": "/odom",
                        "msg_type": "nav_msgs/msg/Odometry",
                        "fresh": pose_xy_yaw is not None,
                        "fields": {
                            "pose_xy_yaw": pose_xy_yaw,
                            "linear_vel": [round(float(lin.get("x", 0)), 5), round(float(lin.get("y", 0)), 5)],
                            "angular_vz": round(float(ang.get("z", 0)), 5),
                            "max_speed_m_s": speed_max,
                            "standstill_ok (<=0.01)": (speed_max <= 0.01) if speed_max is not None else None,
                        },
                    },
                    {
                        "topic": "/local_nav/safety_nav_state",
                        "msg_type": "protocol/msg/SafetyNavState",
                        "fresh": bool(live_body and live_body.get("clearance") is not None),
                        "fields": {
                            "clearance_m": live_body.get("clearance") if live_body else None,
                            "min_required_m": 0.22,
                            "note": "body_adjustment 允许底盘移动前校验 >= 0.22 m (步中 >= 0.18 m)",
                        },
                    },
                    {
                        "topic": "/application/device_status",
                        "msg_type": "protocol/msg/DeviceStatus",
                        "fresh": bool(dev) or bool(live_body),
                        "fields": {
                            "healthy": healthy,
                            "error_code": dev.get("error_code", 0),
                            "work_mode": ws.get("work_mode", 0),
                            "estop_type": estop.get("type", 0),
                            "estop_source": estop.get("source", 0),
                            "inference_status": inf.get("inference_status", 0),
                            "case_status": bench.get("case_status", 0),
                        },
                    },
                    {
                        "topic": "/x2robot_infer/get_navigation_mode",
                        "msg_type": "protocol/srv/GetInferNavigationMode",
                        "fresh": live_body is not None,
                        "fields": {
                            "nav_avoidance": live_body.get("nav_avoidance") if live_body else None,
                            "nav2_actions": ["/compute_path_to_pose", "/follow_path"],
                        },
                    },
                ],
            },
            {
                "script": "onsite/left_arm_trial.py & snapshot.json",
                "role": "19-DOF 全身关节、升降、头部俯仰与左右夹爪开度",
                "topics": [
                    {
                        "topic": "/ex001/joint_states (/joint_states)",
                        "msg_type": "sensor_msgs/msg/JointState",
                        "fresh": len(joint_rows) > 0,
                        "fields": {
                            "joint_count": len(joint_rows),
                            "left_arm_joints_rad": [j_map.get(f"left_arm_joint{i}", {}).get("position") for i in range(1, 7)],
                            "right_arm_joints_rad": [j_map.get(f"right_arm_joint{i}", {}).get("position") for i in range(1, 7)],
                        },
                    },
                    {
                        "topic": "/lift/joint_states & /head/joint_states",
                        "msg_type": "sensor_msgs/msg/JointState",
                        "fresh": lift_val is not None,
                        "fields": {
                            "lift_m": round(float(lift_val), 5) if lift_val is not None else None,
                            "lift_limits_m": [0.005, 0.779],
                            "lift_effort_nm": j_map.get("lift_joint", {}).get("effort"),
                            "head_yaw_rad": round(float(head_yaw), 4) if head_yaw is not None else None,
                            "head_pitch_rad": round(float(head_pitch), 4) if head_pitch is not None else None,
                            "head_limits_rad": [-0.75, 0.60],
                        },
                    },
                    {
                        "topic": "/left_gripper/joint_states & /right_gripper/joint_states",
                        "msg_type": "sensor_msgs/msg/JointState",
                        "fresh": left_ee is not None or right_ee is not None,
                        "fields": {
                            "left_gripper_rad": left_ee.get("gripper_joint_rad") if left_ee else None,
                            "left_finger_gap_mm": left_gap_mm,
                            "right_gripper_rad": right_ee.get("gripper_joint_rad") if right_ee else None,
                            "right_finger_gap_mm": right_gap_mm,
                            "g_physical_max_rad": 1.89,
                            "g_api_max": 1.526,
                        },
                    },
                ],
            },
            {
                "script": "onsite/onsite_harness.py & sim_x2real/agent/grasp_feedback.py",
                "role": "WALL-X public_v2 末端状态、动作块审计与同步合爪反馈",
                "topics": [
                    {
                        "topic": "public_v2 observation.state (left_ee / right_ee)",
                        "msg_type": "WebSocket MessagePack (sync)",
                        "fresh": left_ee is not None,
                        "fields": {
                            "embodiment": "quanta_x1_pro/gripper-g",
                            "left_ee": left_ee,
                            "right_ee": right_ee,
                        },
                    },
                    {
                        "topic": "WALL-X action chunk & latency",
                        "msg_type": "32-row EndPose + gripper trajectory",
                        "fresh": latest_chunk is not None,
                        "fields": {
                            "chunk_index": (latest_chunk or {}).get("index"),
                            "instruction": (latest_chunk or {}).get("instruction"),
                            "agent_ms": (latest_chunk or {}).get("agent_ms"),
                            "wallx_ms": (latest_chunk or {}).get("wallx_ms"),
                            "relay_ms": (latest_chunk or {}).get("relay_ms"),
                            "valid_rows": (latest_chunk or {}).get("valid_rows", 31),
                            "output_source": (latest_chunk or {}).get("output_source"),
                            "guarded": bool((latest_chunk or {}).get("adjusted_actions")),
                        },
                    },
                ],
            },
            {
                "script": "camera_head_front + wrist + tf2_ros + calibration",
                "role": "四路相机话题、同步时差与标定序列号",
                "topics": [
                    {
                        "topic": "/camera_head_front/color/image_raw/compressed",
                        "msg_type": "sensor_msgs/msg/CompressedImage (1280x720)",
                        "fresh": "front" in snapshot_payload.get("cameras", {}),
                        "fields": {
                            "frame_id": "camera_head_front_color_optical_frame",
                            "head_sn": (calibration_meta or {}).get("head_sn"),
                            "color_depth_sync_gap_ms": sync_gap_ms,
                        },
                    },
                    {
                        "topic": "/camera1/usb_cam1/image_raw/image_compressed & /camera3/usb_cam3/...",
                        "msg_type": "sensor_msgs/msg/CompressedImage (640x480)",
                        "fresh": "left_wrist" in snapshot_payload.get("cameras", {}),
                        "fields": {
                            "left_sn": (calibration_meta or {}).get("left_sn"),
                            "right_sn": (calibration_meta or {}).get("right_sn"),
                        },
                    },
                    {
                        "topic": "/camera_head_front/depth/image_raw & /camera_chassis_front",
                        "msg_type": "sensor_msgs/msg/Image (16UC1 320x200) / Chassis RGB",
                        "fresh": "head_depth" in snapshot_payload.get("cameras", {}) or "chassis" in snapshot_payload.get("cameras", {}),
                        "fields": {
                            "depth_encoding": snapshot_payload.get("depth_meta", {}).get("encoding", "16UC1"),
                            "chassis_available": "chassis" in snapshot_payload.get("cameras", {}),
                            "bev_cameras": ["bird_eye_view_left_camera", "bird_eye_view_right_camera"],
                        },
                    },
                ],
            },
        ],
        "joints": joint_rows,
        "left_ee": left_ee,
        "right_ee": right_ee,
        "pose_xy_yaw": pose_xy_yaw,
        "speed_max": speed_max,
        "lift_m": round(float(lift_val), 4) if lift_val is not None else None,
        "head_pose": [round(float(head_yaw), 4), round(float(head_pitch), 4)] if head_yaw is not None and head_pitch is not None else None,
        "healthy": healthy,
        "estop": bool(estop.get("type", 0)),
        "error_code": dev.get("error_code", 0),
        "sync_gap_ms": sync_gap_ms,
        "tf_transforms": {k: v.get("transform", {}) for k, v in transforms.items()},
    }


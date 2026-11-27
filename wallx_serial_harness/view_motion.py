"""Run inside the robot client container. The probe only reads ROS state."""
import json
import math
import signal
import sys
import time

import rclpy
from action_msgs.msg import GoalStatus
from lifecycle_msgs.srv import GetState
from nav2_msgs.action import BackUp, DriveOnHeading, Spin
from nav2_msgs.msg import Costmap
from nav_msgs.msg import Odometry
from protocol.msg import ChassisSystemStatus, InferenceStatus
from protocol.srv import HeadPanTiltControl, RequestIsArmSafe
from rclpy.action import ActionClient
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import JointState


STOPPING = False
PITCH_LIMIT = math.radians(25)
ANGLE_STEP = math.radians(5)
DISTANCE_STEP = 0.05
BASE_ACTIONS = {'forward': (DriveOnHeading, '/forward'), 'backward': (BackUp, '/backup'),
                'turn_left': (Spin, '/spin'), 'turn_right': (Spin, '/spin')}


class Refused(Exception):
    pass


def request_stop(_signum, _frame):
    global STOPPING
    STOPPING = True


class ViewMotion:
    def __init__(self, node):
        self.node = node
        self.samples = {}
        self.pending_motion = False
        self.subscribe('power', ChassisSystemStatus, '/hal/chassis/system_status')
        self.subscribe('inference', InferenceStatus, '/x2robot_infer/inference_status')

    def subscribe(self, key, kind, topic):
        def save(message):
            self.samples[key] = (time.monotonic(), message)

        self.node.create_subscription(kind, topic, save, qos_profile_sensor_data)

    def fresh(self, key, age=2.0):
        stamp, message = self.samples.get(key, (0, None))
        return message if time.monotonic() - stamp < age else None

    def until(self, condition, seconds, cancelled=True):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if cancelled and STOPPING:
                raise Refused('已停止视角调整')
            if (result := condition()) is not None:
                return result
            rclpy.spin_once(self.node, timeout_sec=0.06)
        raise Refused('等待机器人反馈超时')

    def call(self, kind, service, request=None):
        client = self.node.create_client(kind, service)
        if not client.wait_for_service(timeout_sec=2):
            raise Refused(f'机端接口不可用：{service}')
        if STOPPING:
            raise Refused('已停止视角调整')
        future = client.call_async(request or kind.Request())
        self.until(lambda: True if future.done() else None, 2)
        return future.result()

    def verify_idle(self):
        power = self.until(lambda: self.fresh('power'), 2)
        inference = self.until(lambda: self.fresh('inference'), 2)
        switch = power.switch_status
        if switch.emergency_stop or switch.remote_software_stop:
            raise Refused('急停生效，已停止视角调整')
        if inference.infer_state not in (InferenceStatus.UNINITIALIZED, InferenceStatus.CLOSED):
            raise Refused('现有推理会话尚未关闭')
        return switch

    def head_position(self):
        joint = self.fresh('head')
        if joint is None:
            return None
        try:
            angles = tuple(joint.position[joint.name.index(name)] for name in ('head_pitch_joint', 'head_yaw_joint'))
        except (ValueError, IndexError):
            return None
        return angles if all(math.isfinite(value) for value in angles) else None

    def move_head(self, direction):
        self.subscribe('head', JointState, '/head/joint_states')
        pitch, yaw = self.until(self.head_position, 2)
        offset = ANGLE_STEP if direction == 'down' else -ANGLE_STEP
        target = pitch + offset
        if not -PITCH_LIMIT <= target <= PITCH_LIMIT:
            return {'status': 'limited', 'message': '头部已接近自动俯仰范围边界'}
        self.verify_idle()
        request = HeadPanTiltControl.Request(pitch_position=target, yaw_position=yaw,
                                             pitch_velocity=0.1, yaw_velocity=0.1)
        # A head command is one bounded position setpoint, even if the SSH link drops.
        self.pending_motion = True
        reply = self.call(HeadPanTiltControl, '/hal/head/pan_tilt_control', request)
        if not reply.res:
            self.pending_motion = False
            raise Refused('头部控制器拒绝调整')

        def arrived():
            position = self.head_position()
            if position and abs(position[0] - target) <= math.radians(1):
                return position[0]
            return None

        angle = self.until(arrived, 3, cancelled=False)
        self.pending_motion = False
        return {'status': 'moved', 'message': f'头部已到位，实测俯仰 {math.degrees(angle):.1f}°'}

    def check_navigation(self):
        behavior = self.call(GetState, '/behavior_server/get_state').current_state
        return behavior.label == 'active'

    def base_pose(self):
        odom = self.fresh('odom', 0.8)
        if odom is None:
            return None
        pose, vel = odom.pose.pose, odom.twist.twist
        q = pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        result = (pose.position.x, pose.position.y, yaw, math.hypot(vel.linear.x, vel.linear.y), vel.angular.z)
        return result if all(math.isfinite(value) for value in result) else None

    def move_base(self, direction):
        if not self.check_navigation():
            return {'status': 'limited', 'message': '底盘避障导航未激活'}
        if not self.verify_idle().chassis:
            raise Refused('底盘未就绪')
        if not self.call(RequestIsArmSafe, '/realtime_controller_manager/is_arm_safe').res:
            raise Refused('机器人未确认机械臂处于底盘移动允许姿态')
        self.subscribe('odom', Odometry, '/odom')
        self.subscribe('costmap', Costmap, '/perception_costmap/local_costmap_raw')
        start = self.until(self.base_pose, 2)
        if start[3] > 0.02 or abs(start[4]) > 0.04:
            raise Refused('底盘已经在运动')
        self.until(lambda: self.fresh('costmap'), 2)
        kind, endpoint = BASE_ACTIONS[direction]
        action = ActionClient(self.node, kind, endpoint)
        if not action.wait_for_server(timeout_sec=2) or STOPPING:
            raise Refused('底盘动作接口未就绪或调整已停止')
        goal = kind.Goal()
        goal.time_allowance.sec = 5
        if kind is Spin:
            goal.target_yaw = ANGLE_STEP if direction == 'turn_left' else -ANGLE_STEP
            goal.max_rotational_vel, goal.min_rotational_vel = 0.16, 0.08
        else:
            goal.target.x = DISTANCE_STEP if direction == 'forward' else -DISTANCE_STEP
            goal.speed = 0.04
        self.verify_idle()
        self.pending_motion = True
        handle_future = action.send_goal_async(goal)
        # Wait for the goal handle even during shutdown so an accepted goal can be cancelled.
        self.until(lambda: True if handle_future.done() else None, 2, cancelled=False)
        handle = handle_future.result()
        if not handle.accepted:
            self.pending_motion = False
            raise Refused('底盘避障控制器拒绝动作')
        result_future = handle.get_result_async()

        def motion_result():
            power = self.fresh('power')
            odom = self.base_pose()
            if (power is None or power.switch_status.emergency_stop or power.switch_status.remote_software_stop or
                    odom is None or self.fresh('costmap') is None):
                raise Refused('底盘状态或避障数据不再有效')
            if math.hypot(odom[0] - start[0], odom[1] - start[1]) > 0.075:
                raise Refused('底盘位移超出本次微调范围')
            angle = math.remainder(odom[2] - start[2], 2 * math.pi)
            if abs(angle) > math.radians(8) or (kind is Spin and angle * goal.target_yaw < -math.radians(2) * ANGLE_STEP):
                raise Refused('底盘转向超出本次微调范围')
            return result_future.result() if result_future.done() else None

        try:
            result = self.until(motion_result, 6)
        finally:
            if not result_future.done():
                handle.cancel_goal_async()
                self.until(lambda: True if result_future.done() else None, 3, cancelled=False)
            self.pending_motion = False
        if result.status != GoalStatus.STATUS_SUCCEEDED or result.result.error_code:
            raise Refused(f'底盘未完成微调（避障或导航状态码 {result.result.error_code}）')

        def stationary():
            pose = self.base_pose()
            if pose and pose[3] <= 0.02 and abs(pose[4]) <= 0.04:
                return pose
            return None

        self.pending_motion = True
        end = self.until(stationary, 2, cancelled=False)
        self.pending_motion = False
        angle = math.remainder(end[2] - start[2], 2 * math.pi)
        if kind is Spin:
            if abs(angle - goal.target_yaw) > math.radians(2):
                raise Refused('底盘里程计未确认目标转角')
            return {'status': 'moved', 'message': f'底盘停止，实测转角 {math.degrees(angle):.1f}°'}
        distance = (end[0] - start[0]) * math.cos(start[2]) + (end[1] - start[1]) * math.sin(start[2])
        if abs(distance - goal.target.x) > 0.025:
            raise Refused('底盘里程计未确认目标位移')
        return {'status': 'moved', 'message': f'底盘停止，实测纵向移动 {distance * 100:.1f} cm'}

    def probe(self):
        self.subscribe('head', JointState, '/head/joint_states')
        self.subscribe('odom', Odometry, '/odom')
        self.verify_idle()
        head = self.until(self.head_position, 2)
        self.until(self.base_pose, 2)
        return {'status': 'probe', 'pitch_deg': round(math.degrees(head[0]), 1),
                'navigation_active': self.check_navigation()}


def main():
    mode = sys.argv[1]
    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    node = rclpy.create_node('serial_harness_view_motion')
    motion = ViewMotion(node)
    try:
        if mode == 'probe':
            result = motion.probe()
        elif mode in ('up', 'down'):
            result = motion.move_head(mode)
        elif mode in BASE_ACTIONS:
            result = motion.move_base(mode)
        else:
            raise Refused('未知视野调整方式')
    except Refused as exc:
        result = {'status': 'uncertain' if motion.pending_motion else 'blocked', 'message': str(exc)}
    except Exception as exc:
        result = {'status': 'uncertain' if motion.pending_motion else 'blocked', 'message': type(exc).__name__}
    finally:
        node.destroy_node()
        rclpy.shutdown()
    print(json.dumps(result, ensure_ascii=True), flush=True)


if __name__ == '__main__':
    main()

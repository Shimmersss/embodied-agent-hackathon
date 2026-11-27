import json
import re
import shlex
import struct
import threading
import time
from pathlib import Path

import paramiko

from runner import EMBODIMENT, RunError


CONTAINER = 'ex001_client-robot_client-1'
START_SCRIPT = '/opt/xr/bot/x2robot_client/share/x2robot_client/scripts/start_ex001.sh'
MODE_SERVICE = '/realtime_controller_manager/switch_controller_mode'
HOME_SERVICE = '/realtime_controller_manager/is_robot_at_home'
CAMERAS = ('头部前视', '左腕', '右腕', '胸部前视')
VIEW_NAMES = ('HEAD_FRONT', 'LEFT_WRIST', 'RIGHT_WRIST', 'CHEST_FRONT')
VIEW_MOTION = Path(__file__).with_name('view_motion.py')

CAMERA_READER = '''
import struct, sys, time
import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage

topics = ['/camera_head_front/color/image_raw/compressed',
          '/camera1/usb_cam1/image_raw/image_compressed',
          '/camera3/usb_cam3/image_raw/image_compressed',
          '/camera_chest_front/color/image_raw/compressed']
rclpy.init()
node = rclpy.create_node('serial_harness_camera_monitor')
last = [0.0] * len(topics)

def receive(index, message):
    now = time.monotonic()
    if now - last[index] < 0.25:
        return
    frame = bytes(message.data)
    if frame.startswith(b'\\xff\\xd8'):
        last[index] = now
        sys.stdout.buffer.write(struct.pack('!BI', index, len(frame)) + frame)
        sys.stdout.buffer.flush()

for index, topic in enumerate(topics):
    node.create_subscription(CompressedImage, topic,
                             lambda message, index=index: receive(index, message),
                             qos_profile_sensor_data)
rclpy.spin(node)
'''


class Robot:
    def __init__(self, host, user, password):
        self.host, self.user, self.password = host, user, password

    def connect(self):
        ssh = paramiko.SSHClient()
        ssh.load_system_host_keys()
        try:
            ssh.connect(self.host, username=self.user, password=self.password, timeout=8,
                        auth_timeout=8, banner_timeout=8, allow_agent=False, look_for_keys=False)
            ssh.get_transport().set_keepalive(15)
        except (OSError, paramiko.SSHException) as exc:
            ssh.close()
            raise RunError('无法连接机器人 SSH，请检查地址、认证和主机指纹') from exc
        return ssh

    @staticmethod
    def command(script, interactive=False):
        flags = ' -it' if interactive else ''
        return f'docker exec{flags} {CONTAINER} bash -lc {shlex.quote(script)}'

    def home_arms(self):
        query = f'ros2 service call {HOME_SERVICE} protocol/srv/RequestIsAtHome "{{}}"'
        mode = f'ros2 service call {MODE_SERVICE} protocol/srv/SwitchControllerMode'
        script = f'''source /opt/xr/bot/setup.bash || exit 1
out=$(timeout 8s {mode} '{{mode: 9}}')
if ! grep -q 'status=1)' <<< "$out"; then exit 2; fi
for attempt in 1 2 3 4 5; do
    out=$(timeout 5s {query})
    if grep -q 'res=True' <<< "$out"; then
        out=$(timeout 8s {mode} '{{mode: 1}}')
        if grep -q 'status=1)' <<< "$out"; then echo HOME_CONFIRMED; exit 0; fi
        exit 3
    fi
    sleep 1
done
timeout 8s {mode} '{{mode: 1}}' >/dev/null
exit 4
'''
        with self.connect() as ssh:
            _, output, _ = ssh.exec_command(self.command(script), timeout=55)
            result = output.read().decode(errors='replace')
            if output.channel.recv_exit_status() != 0 or 'HOME_CONFIRMED' not in result:
                raise RunError('双臂回零未获到位和待机确认，请现场检查')

    def adjust_view(self, direction, stop):
        script = 'source /opt/xr/bot/setup.bash && exec ' + shlex.join(
            ['timeout', '--signal=TERM', '--kill-after=5s', '22s', 'python3', '-u', '-c',
             VIEW_MOTION.read_text(encoding='utf-8'), direction])
        with self.connect() as ssh:
            if stop.is_set():
                return {'status': 'blocked', 'message': '已停止视角调整'}
            channel = ssh.get_transport().open_session(timeout=8)
            channel.settimeout(3)
            channel.get_pty()
            try:
                channel.exec_command(self.command(script, interactive=True))
                output = ''
                interrupted = False
                deadline = time.monotonic() + 30
                while time.monotonic() < deadline:
                    while channel.recv_ready():
                        output = (output + channel.recv(4096).decode(errors='replace'))[-10000:]
                    if channel.exit_status_ready():
                        if channel.recv_exit_status() == 0:
                            for line in reversed(output.splitlines()):
                                if line.startswith('{'):
                                    return json.loads(line)
                        break
                    if stop.is_set() and not interrupted:
                        channel.sendall(b'\x03')
                        interrupted = True
                    time.sleep(0.08)
            except (OSError, ValueError, paramiko.SSHException):
                pass
            finally:
                channel.close()
        return {'status': 'uncertain', 'message': '视角调整未收到机端结束确认'}


class RobotSession:
    def __init__(self, robot, address):
        self.robot, self.address = robot, address
        self.ssh = None
        self.channel = None
        self.output = ''

    def start(self):
        params = json.dumps({'action_horizon': 32, 'control_dt': 0.005, 'interpolate_multiplier': 7,
                             'async_params': {'algorithm': 'sync'}})
        args = ['timeout', '--signal=INT', '2480s', 'bash', START_SCRIPT, '--attach', '--wait-timeout', '8',
                '--model-address', self.address, '--infer-type', 'sync', '--embodiment', EMBODIMENT,
                '--instruction', 'Follow the current instruction selected by the harness.',
                '--return-body', '{"car_pose":false,"head_pose":false,"lift":false}', '--infer-params', params]
        self.ssh = self.robot.connect()
        try:
            channel = self.ssh.get_transport().open_session(timeout=8)
            channel.settimeout(8)
            channel.get_pty()
            channel.exec_command(self.robot.command('exec ' + shlex.join(args), interactive=True))
            self.channel = channel
        except BaseException:
            self.ssh.close()
            self.ssh = None
            raise

    def wait(self):
        channel = self.channel
        if channel is None:
            return False
        while True:
            while channel.recv_ready():
                self.output = (self.output + channel.recv(8192).decode(errors='replace'))[-16000:]
            if channel.exit_status_ready():
                status = channel.recv_exit_status()
                return (status in (0, 124) and 'STOP -> CLOSE' in self.output and
                        bool(re.search(r'\[infer-session\] done\b', self.output)) and
                        '[infer-session] ERROR:' not in self.output)
            time.sleep(0.1)

    def interrupt(self):
        if self.channel is not None and not self.channel.exit_status_ready():
            self.channel.sendall(b'\x03')

    def close(self):
        if self.ssh is not None:
            self.ssh.close()


class CameraFeed:
    def __init__(self, robot):
        self.robot = robot
        self.frames = [None] * len(CAMERAS)
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.ssh = None
        self.connected = False

    def read(self):
        while not self.stop.is_set():
            try:
                with self.robot.connect() as ssh:
                    self.ssh = ssh
                    stdin, stdout, _ = ssh.exec_command(
                        f'docker exec -i {CONTAINER} bash -lc '
                        + shlex.quote('source /opt/xr/bot/setup.bash && exec python3 -u -'), timeout=12)
                    stdin.write(CAMERA_READER)
                    stdin.channel.shutdown_write()
                    self.connected = True
                    while not self.stop.is_set() and (header := stdout.read(5)):
                        if len(header) != 5:
                            break
                        camera, size = struct.unpack('!BI', header)
                        if camera >= len(CAMERAS) or not 0 < size <= 8_000_000:
                            break
                        jpeg = stdout.read(size)
                        if len(jpeg) != size:
                            break
                        with self.lock:
                            prior = self.frames[camera]
                            self.frames[camera] = (prior[0] + 1 if prior else 1, time.monotonic(), jpeg)
            except (OSError, EOFError, paramiko.SSHException, RunError):
                pass
            finally:
                self.connected = False
                self.ssh = None
            self.stop.wait(2)

    def describe(self):
        with self.lock:
            return [{'name': name, 'version': frame[0] if frame else 0,
                     'age': round(time.monotonic() - frame[1], 1) if frame else None}
                    for name, frame in zip(CAMERAS, self.frames)]

    def snapshot(self, camera):
        with self.lock:
            frame = self.frames[camera]
            return frame[2] if frame else None

    def head_version(self):
        with self.lock:
            head = self.frames[0]
            return head[0] if head else 0

    def visibility_frames(self, after):
        now = time.monotonic()
        with self.lock:
            head = self.frames[0]
            if head is None or head[0] <= after or now - head[1] > 2:
                return None
            return {name: frame[2] for name, frame in zip(VIEW_NAMES, self.frames)
                    if frame is not None and now - frame[1] <= 2}

    def close(self):
        self.stop.set()
        if self.ssh is not None:
            self.ssh.close()

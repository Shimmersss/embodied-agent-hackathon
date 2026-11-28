"""Serialize EX001 operations across releases and check for native client sessions."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import select
import signal
import socket
import subprocess
import tempfile


def lock_path():
    return Path.home() / ".embodied-agent-hackathon" / "ex001-operation.lock"


def _owner(lock):
    lock.seek(0)
    try:
        return json.load(lock)
    except ValueError:
        return {}


def operation_status():
    import fcntl

    try:
        with lock_path().open() as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return {**_owner(lock), "busy": True}
    except FileNotFoundError:
        pass
    return {"busy": False}


def native_clients(container):
    try:
        result = subprocess.run(["docker", "top", container, "-eo", "pid,comm,args"],
                                capture_output=True, text=True, timeout=4, check=True)
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError("无法确认官方客户端状态，请检查机器人容器。") from exc
    clients = []
    for line in result.stdout.splitlines()[1:]:
        fields = line.split()
        if len(fields) >= 4 and fields[0].isdigit():
            executable, script = (Path(field).name for field in fields[2:4])
            if executable in ("start_ex001.py", "infer_session") or (
                executable.startswith("python") and script in ("start_ex001.py", "infer_session")
            ):
                clients.append(int(fields[0]))
    return clients


def native_client_running(container):
    return bool(native_clients(container))


def stop_native_clients(container):
    # The bundled EX001 runtime may omit pidfd even on Linux. The host Python has it.
    if hasattr(os, "pidfd_open") and hasattr(signal, "pidfd_send_signal"):
        return _stop_native_clients(container)
    command = """import sys
from robot_session import _stop_native_clients
try:
    _stop_native_clients(sys.argv[1])
except RuntimeError as error:
    sys.exit(str(error))
"""
    try:
        subprocess.run(["/usr/bin/python3", "-c", command, container], cwd=Path(__file__).resolve().parent,
                       check=True, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError("原厂会话停止未确认，请在官方 WebUI 核查。") from exc


def _stop_native_clients(container):
    """Request the official client's normal STOP/CLOSE and wait for it to exit."""
    client = b"/opt/xr/bot/x2robot_client/share/x2robot_client/scripts/start_ex001.py"
    descriptors = []
    try:
        # Check the entire snapshot before asking any client to stop.
        for pid in sorted(native_clients(container), reverse=True):
            try:
                descriptor = os.pidfd_open(pid)
            except ProcessLookupError:
                continue
            descriptors.append((pid, descriptor))
            try:
                args = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
            except FileNotFoundError:
                args = []
            if select.select([descriptor], [], [], 0)[0]:
                continue
            if len(args) < 2 or args[1] != client or b"--attach" not in args[2:]:
                raise RuntimeError(f"无法确认 PID {pid} 是可正常结束的原厂附加会话。")
        for pid, descriptor in descriptors:
            if select.select([descriptor], [], [], 0)[0]:
                continue
            try:
                signal.pidfd_send_signal(descriptor, signal.SIGINT)
            except ProcessLookupError:
                continue
            print(f"等待原厂会话 PID {pid} 完成 STOP/CLOSE……", flush=True)
            if not select.select([descriptor], [], [], 120)[0]:
                raise RuntimeError(f"原厂会话 PID {pid} 未退出，请在官方 WebUI 核查。")
    except (AttributeError, OSError) as exc:
        raise RuntimeError("无法安全结束原厂会话，请在官方 WebUI 处理。") from exc
    finally:
        for _, descriptor in descriptors:
            os.close(descriptor)
    if native_client_running(container):
        raise RuntimeError("仍检测到原厂会话，开跑前已停止启动。")


@contextmanager
def robot_operation(container, operation, ports=(), *, replace_native=False):
    import fcntl

    path = lock_path()
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with os.fdopen(os.open(path, os.O_RDWR | os.O_CREAT, 0o600), "r+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("已有一轮运行或正在回零，请先等当前操作结束。") from None
        source = "dashboard" if os.environ.get("ONSITE_RUN_SOURCE") == "dashboard" else "terminal"
        lock.seek(0)
        lock.write(json.dumps({"source": source, "operation": operation}))
        lock.truncate()
        lock.flush()
        try:
            for port in ports:
                with socket.socket() as sock:
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    try:
                        sock.bind(("127.0.0.1", port))
                    except OSError as exc:
                        raise RuntimeError(f"端口 {port} 无法使用，回零前已停止启动。") from exc
            if native_client_running(container):
                if not replace_native:
                    raise RuntimeError("官方客户端会话仍在运行，请在原终端或官方 WebUI 停止。")
                stop_native_clients(container)
            yield
        finally:
            lock.seek(0)
            lock.truncate()


HOME_COMMAND = 'source /opt/xr/bot/setup.bash >/dev/null 2>&1 && exec python3 -u -'
HOME_PROGRAM = r"""
import os
import subprocess
import time

import rclpy
from protocol.srv import RequestHoming, RequestIsAtHome


def call(node, client, request, timeout):
    deadline = time.monotonic() + timeout
    if not client.wait_for_service(timeout_sec=timeout):
        return None
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return None
    future = client.call_async(request)
    rclpy.spin_until_future_complete(node, future, timeout_sec=remaining)
    if not future.done():
        client.remove_pending_request(future)
        return None
    return future.result()


def at_home(node, client, timeout):
    response = call(node, client, RequestIsAtHome.Request(), timeout)
    return response.res if response is not None else None


def home(node, status):
    initial = at_home(node, status, 10)
    if initial is True:
        print("already at home")
        return 0
    print("initial home status:", "no reply" if initial is None else "not at home")
    if subprocess.run(["pgrep", "-f", "[i]nfer_session|[s]tart_ex001"], stdout=subprocess.DEVNULL).returncode == 0:
        print("an inference session is running")
        return 3

    print("requesting the official application homing")
    client = node.create_client(RequestHoming, "/application/request/homing")
    response = call(node, client, RequestHoming.Request(), 60)
    if response is None:
        print("homing request did not receive a reply")
        return 4
    print(response)
    if not response.res or response.error_code != 0:
        print("homing was not accepted")
        return 4

    confirmed_away = missed = 0
    deadline = time.monotonic() + 90
    while (remaining := deadline - time.monotonic()) > 0:
        result = at_home(node, status, min(8, remaining))
        if result is True:
            print("at home")
            return 0
        if result is None:
            missed += 1
        else:
            confirmed_away += 1
        time.sleep(min(1, max(0, deadline - time.monotonic())))
    print(f"home status over 90 s: {confirmed_away} not-at-home replies, {missed} missing replies")
    return 5 if confirmed_away and not missed else 6


if __name__ == "__main__":
    rclpy.init()
    node = rclpy.create_node(f"ex001_onsite_homing_{os.getpid()}")
    try:
        status = node.create_client(RequestIsAtHome, "/realtime_controller_manager/is_robot_at_home")
        result = home(node, status)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    raise SystemExit(result)
"""


def home_robot(container, run_dir):
    """Wait for the official controller's home status before proceeding or honoring Ctrl+C."""
    log = run_dir / "homing.log"
    interrupted = False

    def defer_interrupt(_signum, _frame):
        nonlocal interrupted
        interrupted = True

    previous = signal.signal(signal.SIGINT, defer_interrupt)
    try:
        print("正在回零……", flush=True)
        with log.open("w") as out:
            done = subprocess.run(["docker", "exec", "-i", container, "bash", "-c", HOME_COMMAND], input=HOME_PROGRAM,
                                  text=True, stdout=out, stderr=subprocess.STDOUT, timeout=180, start_new_session=True)
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"回零状态未确认，请在官方 WebUI 核查。日志：{log}") from None
    finally:
        signal.signal(signal.SIGINT, previous)
    if done.returncode:
        reason = {
            3: "仍有原厂推理会话",
            4: "未确认控制器接受回零请求",
            5: "控制器持续报告未到零位",
            6: "零位状态查询缺少回复，无法确认到位",
        }.get(done.returncode, "回零未确认")
        raise RuntimeError(f"{reason}，请查看 {log}")
    print("机器人已在零位。", flush=True)
    if interrupted:
        raise KeyboardInterrupt


def manual_reset(container, runs):
    with robot_operation(container, "reset"):
        resets = runs / ".manual-resets"
        resets.mkdir(parents=True, exist_ok=True)
        reset_dir = Path(tempfile.mkdtemp(prefix="reset_", dir=resets))
        print(f"回零日志位于 {reset_dir / 'homing.log'}", flush=True)
        home_robot(container, reset_dir)

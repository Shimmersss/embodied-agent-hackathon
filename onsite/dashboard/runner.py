"""Start and stop onsite/run_demo.py from the console, the same way an operator does in a terminal.

run_demo.py needs a terminal and an Enter after the operator confirms the scene; it then homes the robot, starts
the sensor bridge, the relay and the official client. Stopping sends SIGINT to run_demo.py itself (its Ctrl+C
path lets the official client finish STOP/CLOSE); a forced end is a separate, explicit action.
"""
from __future__ import annotations

from collections import deque
import os
from pathlib import Path
import pty
import re
import signal
import subprocess
import sys
import threading
import time

ONSITE = Path(__file__).resolve().parents[1]
PROMPT = "按 Enter"
RUN_DIR = re.compile(r"本轮日志位于 (\S+)")


class DemoRunner:
    def __init__(self, python: str | None = None, script: Path = ONSITE / "run_demo.py",
                 new_demo4_script: Path | None = None):
        self.python = python or sys.executable
        self.script = Path(script).expanduser().resolve()
        self.new_demo4_script = new_demo4_script.expanduser().resolve() if new_demo4_script else None
        self.proc: subprocess.Popen | None = None
        self.master: int | None = None
        self.output: deque[str] = deque(maxlen=400)
        self.lock = threading.Lock()
        self.demo = None
        self.options = {}
        self.run_dir: Path | None = None
        self.started_at = None
        self.ended_at = None
        self.returncode = None
        self.phase = "idle"       # idle | starting | homing | running | stopping | completed | stopped | ended
        self._buffer = ""
        self._answered = False
        self._inference_started = False

    @property
    def active(self) -> bool:
        return self.proc is not None and self.ended_at is None

    def start(self, demo: str | None, seconds: int = 480, no_home: bool = False, no_sensors: bool = False,
              port: int = 8002, container: str = "ex001_client-robot_client-1", replace_native: bool = False,
              instruction: str | None = None) -> None:
        with self.lock:
            if self.active:
                raise RuntimeError("已有一轮在运行，请先停止")
            script = self.new_demo4_script if demo == "new-demo4" else self.script
            if script is None:
                raise RuntimeError("新版 D4 暂未部署")
            cmd = [self.python, str(script), "--container", container]
            if demo is None:
                cmd.append("--reset")
            else:
                cmd.extend([demo, "--seconds", str(int(seconds)), "--port", str(int(port))])
                if no_home:
                    cmd.append("--no-home")
                if no_sensors:
                    cmd.append("--no-sensors")
                if replace_native:
                    cmd.append("--replace-native")
                if instruction:
                    cmd.extend(["--instruction", instruction])
            master, slave = pty.openpty()
            try:
                self.proc = subprocess.Popen(cmd, stdin=slave, stdout=slave, stderr=slave, cwd=script.parent.parent,
                                             env={**os.environ, "ONSITE_RUN_SOURCE": "dashboard"},
                                             start_new_session=True, close_fds=True)
            except OSError:
                os.close(master)
                raise
            finally:
                os.close(slave)
            self.master = master
            self.output.clear()
            self.demo, self.options = demo, {"seconds": seconds, "no_home": no_home, "no_sensors": no_sensors,
                                             "port": port, "instruction": instruction}
            self.run_dir, self.returncode, self.ended_at = None, None, None
            self.started_at, self.phase = time.time(), "starting"
            self._buffer, self._answered, self._inference_started = "", False, False
            self.output.append("$ " + " ".join(cmd[1:]))
            threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        master, proc = self.master, self.proc
        while True:
            try:
                data = os.read(master, 4096)
            except OSError:
                break
            if not data:
                break
            text = data.decode("utf-8", errors="replace").replace("\r", "")
            with self.lock:
                self._buffer += text
                *lines, self._buffer = self._buffer.split("\n")
                for line in lines:
                    self._line(line)
                if not self._answered and PROMPT in self._buffer:
                    self._answered = True            # the console asked the operator before starting
                    self._line(self._buffer.strip())
                    self._buffer = ""
                    os.write(master, b"\r")
        proc.wait()
        with self.lock:
            if self._buffer.strip():
                self._line(self._buffer.strip())
            self.returncode, self.ended_at = proc.returncode, time.time()
            # run_demo.py: 0 = the agent judged the task complete; 130 = Ctrl+C; 1 = time limit, a WebUI stop or a
            # failure (its last lines say which).
            rc = proc.returncode
            self.phase = "completed" if rc == 0 else "stopped" if rc == 130 or self.phase == "stopping" else "ended"
            try:
                os.close(master)
            except OSError:
                pass

    def _line(self, line: str):
        if not line.strip():
            return
        self.output.append(line)
        match = RUN_DIR.search(line)
        if match:
            self.run_dir = Path(match.group(1))
        if "正在回零" in line:
            self.phase = "homing"
        elif "已启动。按 Ctrl+C" in line:
            self._inference_started = True
            if self.phase != "stopping":
                self.phase = "running"

    def stop(self, force: bool = False) -> None:
        with self.lock:
            if not self.active:
                return
            if self.demo is None:
                raise RuntimeError("回零由原厂控制器执行，请在官方 WebUI 核查。")
            if force:
                if not self._inference_started or self.phase != "stopping":
                    raise RuntimeError("本轮尚未进入可强制结束的阶段。")
                os.killpg(self.proc.pid, signal.SIGKILL)
                self.output.append("[console] 已强制结束 run_demo.py 进程组，请在 WebUI 确认机器人状态")
            else:
                self.proc.send_signal(signal.SIGINT)       # run_demo.py's own Ctrl+C path
                self.output.append("[console] 已发送 Ctrl+C，等待客户端 STOP/CLOSE")
            self.phase = "stopping"

    def view(self) -> dict:
        with self.lock:
            return {"phase": self.phase, "active": self.active, "demo": self.demo, "options": self.options,
                    "operation": ("reset" if self.demo is None else "demo") if self.started_at is not None else None,
                    "can_force": self.active and self._inference_started and self.phase == "stopping",
                    "run_dir": str(self.run_dir) if self.run_dir else None,
                    "run_name": self.run_dir.name if self.run_dir else None,
                    "started_at": self.started_at, "ended_at": self.ended_at, "returncode": self.returncode,
                    "output": list(self.output)[-120:]}

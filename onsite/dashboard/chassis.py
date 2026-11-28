"""Run and cancel onsite/chassis_move.py from the monitoring console."""
from __future__ import annotations

from collections import deque
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

ONSITE = Path(__file__).resolve().parents[1]
DIRECTIONS = ("forward", "backward", "left", "right")


class ChassisRunner:
    """Async subprocess wrapper around onsite/chassis_move.py."""

    def __init__(self, python: str | None = None, script: Path = ONSITE / "chassis_move.py"):
        self.python = python or sys.executable
        self.script = Path(script).expanduser().resolve()
        self.lock = threading.Lock()
        self.proc: subprocess.Popen | None = None
        self.phase = "idle"      # idle | checking | moving | ready | complete | cancelled | error
        self.direction: str | None = None
        self.amount: int | None = None
        self.unit: str | None = None
        self.execute = False
        self.last_result: dict | None = None
        self.error: str | None = None
        self.output: deque[str] = deque(maxlen=60)
        self.started_at: float | None = None
        self.ended_at: float | None = None

    @property
    def active(self) -> bool:
        return self.proc is not None and self.ended_at is None

    def start(self, direction: str, *, mm: int = 50, degrees: int = 10, execute: bool = False,
              container: str = "ex001_client-robot_client-1", ssh_host: str | None = None,
              ssh_port: int | None = None) -> None:
        if direction not in DIRECTIONS:
            raise ValueError(f"不支持的底盘方向: {direction}")
        turn = direction in ("left", "right")
        if turn:
            degrees = int(degrees)
            if not 5 <= degrees <= 45:
                raise ValueError("左右转向角度须在 5–45° 之间")
            amount, unit = degrees, "deg"
        else:
            mm = int(mm)
            if not 20 <= mm <= 200:
                raise ValueError("前后移动距离须在 20–200 mm 之间")
            amount, unit = mm, "m"

        with self.lock:
            if self.active:
                raise RuntimeError("底盘动作正在执行中，请先等待完成或中止")
            if not self.script.is_file():
                raise RuntimeError(f"找不到底盘脚本: {self.script}")

            cmd = [self.python, str(self.script), direction, "--container", container]
            cmd.extend(["--degrees", str(degrees)] if turn else ["--mm", str(mm)])
            if execute:
                cmd.append("--execute")
            if ssh_host:
                cmd.extend(["--ssh-host", ssh_host])
                if ssh_port is not None:
                    cmd.extend(["--ssh-port", str(int(ssh_port))])

            self.proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                cwd=self.script.parent,
                env={**os.environ, "ONSITE_RUN_SOURCE": "dashboard"},
                start_new_session=True,
                close_fds=True,
            )
            self.phase = "moving" if execute else "checking"
            self.direction = direction
            self.amount = amount
            self.unit = unit
            self.execute = bool(execute)
            self.last_result = None
            self.error = None
            self.output.clear()
            self.output.append("$ " + " ".join(cmd[1:]))
            self.started_at = time.time()
            self.ended_at = None
            threading.Thread(target=self._wait, args=(self.proc,), daemon=True).start()

    def _wait(self, proc: subprocess.Popen) -> None:
        lines = []
        try:
            assert proc.stdout is not None
            for raw in iter(proc.stdout.readline, b""):
                line = raw.decode("utf-8", errors="replace").strip()
                if line:
                    lines.append(line)
                    with self.lock:
                        self.output.append(line)
            rc = proc.wait()
        finally:
            for stream in (proc.stdin, proc.stdout):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass
        parsed = None
        for line in reversed(lines):
            if line.startswith("{") and line.endswith("}"):
                try:
                    parsed = json.loads(line)
                    break
                except ValueError:
                    pass
        with self.lock:
            self.ended_at = time.time()
            if rc == 0 and isinstance(parsed, dict):
                self.last_result = parsed
                self.phase = parsed.get("status") or ("complete" if self.execute else "ready")
                self.error = None
            elif rc == 130 or self.phase == "cancelled":
                self.phase = "cancelled"
                self.error = "已中止底盘动作"
            else:
                self.phase = "error"
                err_lines = [ln for ln in lines if not ln.startswith("$ ")]
                self.error = err_lines[-1] if err_lines else f"chassis_move.py 退出码 {rc}"

    def cancel(self) -> None:
        with self.lock:
            if not self.active or self.proc is None:
                return
            self.phase = "cancelled"
            try:
                os.killpg(self.proc.pid, signal.SIGINT)
                self.output.append("[console] 已发送 Ctrl+C，正在取消底盘动作并等待停稳")
            except OSError:
                pass

    def view(self) -> dict:
        with self.lock:
            return {
                "active": self.active,
                "phase": self.phase,
                "direction": self.direction,
                "amount": self.amount,
                "unit": self.unit,
                "execute": self.execute,
                "last_result": self.last_result,
                "error": self.error,
                "output": list(self.output)[-20:],
                "started_at": self.started_at,
                "ended_at": self.ended_at,
            }

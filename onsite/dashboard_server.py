#!/usr/bin/env python3
"""Monitoring console for EX001 + DeepSeek harness + WALL-X runs (onsite/runs/*).

Shows what a run recorded and nothing else: the four camera feeds (live head colour from the sensor bridge while
a run is active), the agent's events and item ledger, the relay's key decisions (arm choice, pickup check, drop in
place, holds), jaw / wrench / head readings from sensor_bridge.jsonl, robot topics, the action audit and the logs.

Runs are started and stopped through run_demo.py (homing, sensor bridge, relay and official client, as in a
terminal). Use --demo-script to launch a separate deployment. The page must confirm that the scene is set and
the workspace is clear before a start.

usage: onsite/.venv/bin/python onsite/dashboard_server.py --host 0.0.0.0 --port 8090
"""
from __future__ import annotations

import argparse
import base64
from collections import deque
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import mimetypes
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
from urllib.parse import parse_qs, urlparse

from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WEBUI_DIR = HERE / "webui"
RUNS_DIR = HERE / "runs"

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "sim_x2real" / "agent"))

from dashboard.chassis import ChassisRunner  # noqa: E402
from dashboard.runner import DemoRunner  # noqa: E402
from dashboard.sensors import SensorLog, bridge_color, bridge_health  # noqa: E402
from dashboard.snapshots import discover_snapshots, load_snapshot_payload, render_depth_png  # noqa: E402
from dashboard.tail import JsonlTail, text_tail  # noqa: E402
from dashboard.timeline import audit_summary, category, hold_state, key_events, summarize  # noqa: E402
from dashboard.topics import build_topics_view  # noqa: E402
from robot_session import native_client_running, operation_status  # noqa: E402
from a_board import CASES, NEW_D4_CASES, verbatim_instruction  # noqa: E402
from run_demo import DEMO_GOALS  # noqa: E402

DEMO_META = {
    "demo1": {"code": "D1", "title_zh": "按色序拣选胶带装盒", "short_zh": "读色卡顺序，把对应胶带卷依次放入棕色收纳盒"},
    "demo2": {"code": "D2", "title_zh": "桌面垃圾分类", "short_zh": "可回收→蓝盘 / 有害→红盘 / 其他→黄盘，饮料瓶立放"},
    "demo3": {"code": "D3", "title_zh": "按色序两两堆叠小方块", "short_zh": "读色卡在粉盘内从左到右两两堆叠，松手稳定 3 秒"},
    "demo4": {"code": "D4", "title_zh": "掀开毛巾取物收纳", "short_zh": "掀开大毛巾放到桌侧，把露出的物品放入棕色收纳盒"},
    "demo5": {"code": "D5", "title_zh": "按色序对折毛巾装盒", "short_zh": "按色卡顺序对折毛巾一次，再整条放入棕色收纳盒"},
}
for _i, (_key, _meta) in enumerate(DEMO_META.items(), 1):
    _meta.update(id=_key, index=_i, goal=DEMO_GOALS[_key])
    if _key in CASES:          # started with an A-board case or pasted text, sent to the official client verbatim
        _meta.update(goal=CASES[_key][2], cases=list(CASES[_key]))

LIVE_WINDOW_S = 20.0       # a run whose logs changed this recently is being written now
DEFAULT_BRIDGE_PORT = 8012  # run_demo.py's default relay port 8002 + 10


def _mtime(run: Path) -> float:
    try:
        times = [run.stat().st_mtime]
    except OSError:                          # the run folder was removed while shown
        return 0.0
    for name in ("relay.log", "agent_log.jsonl", "client.log", "sensor_bridge.jsonl"):
        try:
            times.append((run / name).stat().st_mtime)
        except OSError:
            pass
    return max(times)


LLM_PURPOSES = (("answer yes / no questions", "复核画面"), ("colour-order card", "读色卡"),
                ("into a checklist", "规划"), ("visual grounding", "画框定位"), ("inspect a robot gripper", "抓取核对"),
                ("Return only the JSON", "修正 JSON"), ("task planner", "规划"), ("tabletop", "画面判断"))


def llm_purpose(system: str) -> str:
    for needle, label in LLM_PURPOSES:
        if needle.lower() in (system or "").lower():
            return label
    return (system or "其他")[:24]


LOG_FILES = ("run_demo", "client.log", "relay.log", "homing.log", "sensor_bridge.log")
# Periodic or per-chunk bookkeeping that would bury the decisions in the event stream.
NOISE = {"motion_sample", "grasp_guard", "onsite_action_adjusted", "grasp_sensors", "background", "grasp_pick_phase",
         "onsite_motion_start", "arm_select_start", "pickup_check_start", "onsite_pickup_frame"}
RESCAN_S = 3.0


class RosLive:
    """dashboard/ros_live.py inside the robot container: latest camera JPEGs and jaw / head / lift from ROS."""

    COMMAND = 'source /opt/xr/bot/setup.bash >/dev/null 2>&1; exec python3 -u -c "$1" "$2"'

    def __init__(self, container: str, port: int = 8013):
        self.container, self.port = container, port
        self.proc: subprocess.Popen | None = None
        self.error: str | None = None
        self.tried_at = 0.0
        self.enabled = shutil.which("docker") is not None
        if not self.enabled:
            self.error = "本机没有 docker（不在机器人主机上），无法直接读 ROS 话题"

    def ensure(self):
        if not self.enabled or (self.proc is not None and self.proc.poll() is None):
            return
        if time.monotonic() - self.tried_at < 15:
            return
        self.tried_at = time.monotonic()
        script = (HERE / "dashboard" / "ros_live.py").read_text()
        log = open(HERE / "runs" / ".monitor_ros_live.log", "w") if (HERE / "runs").is_dir() else subprocess.DEVNULL
        self.proc = subprocess.Popen(["docker", "exec", "-i", self.container, "bash", "-c", self.COMMAND, "_", script,
                                      str(self.port)], stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True)

    def get(self, path: str, timeout: float = 1.0) -> bytes | None:
        import urllib.request

        self.ensure()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{self.port}{path}", timeout=timeout) as reply:
                self.error = None
                return reply.read()
        except OSError as exc:
            if self.enabled:
                self.error = f"实时 ROS 订阅未就绪: {exc}"
            return None

    def state(self) -> dict | None:
        data = self.get("/state")
        return json.loads(data) if data else None

    def close(self):
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.stdin.close()
                self.proc.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                self.proc.kill()


class RunData:
    """Incremental readers for one run directory."""

    def __init__(self, run_dir: Path):
        self.dir = run_dir
        self.agent = JsonlTail(run_dir / "agent_log.jsonl", keep=6000)
        self.relay_events = JsonlTail(run_dir / "relay.log", summarize=self._relay_event, keep=6000)
        self.audits: dict[Path, JsonlTail] = {}
        self.sensors = SensorLog()
        self.sensor_tail = JsonlTail(run_dir / "sensor_bridge.jsonl", summarize=self._sensor, keep=1)
        self.llm = JsonlTail(run_dir / "llm_log.jsonl", keep=2000)
        self.stages: list[dict] = []
        self.stages_at = 0.0

    @staticmethod
    def _relay_event(obj: dict):
        # relay.log repeats the agent's events (stdout) and adds one line per chunk; keep only the events
        return None if obj.get("event") in (None, "chunk") or obj.get("event") in NOISE else obj

    def _sensor(self, obj: dict):
        self.sensors.feed(obj)
        return None

    def events(self) -> tuple[list[dict], str]:
        events = [e for e in self.agent.poll() if e.get("event") not in NOISE]
        if events:
            return events, "agent_log.jsonl"
        events = self.relay_events.poll()
        return (events, "relay.log") if events else ([], "none")

    def chunks(self) -> list[dict]:
        for f in sorted((self.dir / "action_audit").glob("*.jsonl")) + sorted(self.dir.glob("*_*.jsonl")):
            if f.name in ("agent_log.jsonl", "sensor_bridge.jsonl", "llm_log.jsonl") or f in self.audits:
                continue
            self.audits[f] = JsonlTail(f, summarize=audit_summary, keep=3000)
        out = []
        for tail in self.audits.values():
            out.extend(tail.poll())
        return out

    def llm_calls(self, limit: int = 40) -> list[dict]:
        """DeepSeek calls of the run (deepseek.py writes llm_log.jsonl): request, then reply / retry / error."""
        calls: dict[str, dict] = {}
        for rec in self.llm.poll():
            call = calls.setdefault(rec.get("id", "?"), {"id": rec.get("id"), "status": "pending", "retries": []})
            event = rec.get("event")
            if event == "llm_request":
                call.update(t=rec.get("t"), model=rec.get("model"), purpose=llm_purpose(rec.get("system", "")),
                            system=rec.get("system"), prompt=rec.get("prompt"))
            elif event == "llm_reply":
                call.update(status="ok", seconds=rec.get("seconds"), content=rec.get("content"),
                            reasoning=rec.get("reasoning"), finish=rec.get("finish"), done_t=rec.get("t"))
            elif event == "llm_retry":
                call["retries"].append(rec.get("reason"))
            elif event == "llm_error":
                call.update(status="error", seconds=rec.get("seconds"), error=rec.get("error"), done_t=rec.get("t"))
        out = [c for c in calls.values() if c.get("t")]
        now = time.time()
        for c in out:
            if c["status"] == "pending":
                c["waiting_s"] = round(now - c["t"], 1)
        return out[-limit:]

    def sensor_view(self) -> dict:
        self.sensor_tail.poll()
        return self.sensors.view()

    def current_stages(self) -> list[dict]:
        if time.monotonic() - self.stages_at > RESCAN_S:
            self.stages = discover_snapshots(self.dir)
            self.stages_at = time.monotonic()
        return self.stages


class DashboardState:
    def __init__(self, initial_run: str | None = None, container: str = "ex001_client-robot_client-1",
                 runner: DemoRunner | None = None, runs_dir=None, chassis: ChassisRunner | None = None,
                 chassis_ssh_host: str | None = None, chassis_ssh_port: int | None = None):
        self.lock = threading.RLock()
        # One or more folders holding run directories (on the robot host: every release's onsite/runs).
        dirs = runs_dir if isinstance(runs_dir, (list, tuple)) else [runs_dir or RUNS_DIR]
        self.runs_patterns = [os.path.expanduser(str(d)) for d in dirs]   # globs are expanded again on every scan
        self.runs_dirs = self._expand_runs_dirs() or [Path(d) for d in self.runs_patterns]
        self.runs_dir = self.runs_dirs[0]
        self.run_paths: dict[str, Path] = {}
        self.container = container
        self.runner = runner or DemoRunner()
        self.chassis = chassis or ChassisRunner(python=self.runner.python)
        self.chassis_ssh_host = chassis_ssh_host
        self.chassis_ssh_port = chassis_ssh_port
        self.demo_meta = dict(DEMO_META)
        if self.runner.new_demo4_script:
            self.demo_meta["new-demo4"] = {
                "id": "new-demo4", "index": len(self.demo_meta) + 1, "code": "新版 D4", "title_zh": "掀毛巾与分项复核",
                "short_zh": "按 A 榜原文指令掀巾，并按指令只收纳指定物品或全部物品", "goal": NEW_D4_CASES[2],
                "cases": list(NEW_D4_CASES),
            }
        self._native_status = {}
        self._native_checked_at = None
        self.selected_demo = "demo1"
        self.follow_live = True
        self.runs: list[dict] = []
        self.runs_at = 0.0
        self.run_data: dict[Path, RunData] = {}
        self.stage_index = 0
        self.last_error: str | None = None
        self.live_body_telemetry: dict | None = None
        self.live_body_error: str | None = None
        self.live_body_at: float | None = None
        self.vlm_diagnosis: dict | None = None
        self.command_history: deque[dict] = deque(maxlen=60)
        self._depth_cache: dict[tuple[str, str], tuple[bytes, dict]] = {}
        self.calibration_meta = self._load_calibration_meta()
        self.ros = RosLive(container)
        self.ros.ensure()
        self.camera_mode = "live" if self.ros.enabled else "record"
        runs = self._scan_runs(force=True)
        name = initial_run or (runs[0]["name"] if runs else None)
        self.active_run_dir = self.run_paths.get(name, self.runs_dir / name) if name else self.runs_dir
        self._default_stage()

    # ------------------------------------------------------------------ runs and stages
    def _expand_runs_dirs(self) -> list[Path]:
        import glob

        return [Path(p) for pattern in self.runs_patterns for p in (sorted(glob.glob(pattern)) or [pattern])]

    def _scan_runs(self, force: bool = False) -> list[dict]:
        if not force and time.monotonic() - self.runs_at < RESCAN_S:
            return self.runs
        self.runs_dirs = self._expand_runs_dirs() or self.runs_dirs     # picks up newly deployed releases
        found = {}
        for root in self.runs_dirs:
            if root.is_dir():
                for p in root.iterdir():
                    if p.name.startswith("."):   # .manual-resets and other bookkeeping folders are not runs
                        continue
                    if p.is_dir() and (p.name not in found or _mtime(p) > _mtime(found[p.name])):
                        found[p.name] = p
        now = time.time()
        out = []
        for name, p in sorted(found.items(), key=lambda kv: _mtime(kv[1]), reverse=True):
            changed = _mtime(p)
            out.append({"name": name, "path": str(p), "release": p.parent.parent.parent.name if p.parent.parent.name == "onsite" else p.parent.parent.name,
                        "has_agent_log": (p / "agent_log.jsonl").is_file(),
                        "has_sensors": (p / "sensor_bridge.jsonl").is_file(),
                        "live": now - changed < LIVE_WINDOW_S, "changed_at": changed})
        self.run_paths = {name: p for name, p in found.items()}
        self.runs, self.runs_at = out, time.monotonic()
        return out

    def _data(self, run_dir: Path | None = None) -> RunData:
        run_dir = run_dir or self.active_run_dir
        if run_dir not in self.run_data:
            self.run_data[run_dir] = RunData(run_dir)
        return self.run_data[run_dir]

    def _default_stage(self):
        stages = self._data().current_stages()
        self.stage_index = next((i for i, s in enumerate(stages) if s["name"] in ("after-reset", "lift-view", "during-01")),
                                max(0, len(stages) - 1))

    def _note(self, action: str, detail: str):
        self.command_history.appendleft({"t": time.time(), "action": action, "detail": detail})

    def _follow(self):
        """While following, show the run being written now: the console's own, else the newest live run_demo.py run
        (started from a terminal or by another session)."""
        if not self.active_run_dir.is_dir():
            # The shown run folder was removed: show the newest remaining run instead of failing every poll.
            runs = self._scan_runs(force=True)
            self.active_run_dir = Path(runs[0]["path"]) if runs else self.runs_dir
            self.stage_index = 0
        if not self.follow_live:
            return
        run = self.runner.view()
        target = Path(run["run_dir"]) if run["active"] and run["run_dir"] else None
        if target is None:
            live = [r for r in self._scan_runs() if r["live"]]
            target = Path(live[0]["path"]) if live else None
        if target is not None and target != self.active_run_dir:
            self.active_run_dir = target
            self.stage_index = 0

    def select_run(self, name: str):
        with self.lock:
            self._scan_runs(force=True)
            target = self.run_paths.get(name, self.runs_dir / name)
            if not target.is_dir():
                raise ValueError(f"找不到记录目录: {name}")
            self.active_run_dir = target
            self.follow_live = False
            self._default_stage()
            self._note("select_run", name)

    def select_stage(self, index: int):
        with self.lock:
            stages = self._data().current_stages()
            if stages:
                self.stage_index = max(0, min(len(stages) - 1, int(index)))

    def select_demo(self, demo: str):
        with self.lock:
            if demo not in self.demo_meta:
                raise ValueError(f"未知 Demo: {demo}")
            self.selected_demo = demo
            self._note("select_demo", demo)

    def set_camera_mode(self, mode: str):
        with self.lock:
            if mode not in ("live", "record"):
                raise ValueError(f"未知画面来源: {mode}")
            self.camera_mode = mode

    def set_follow(self, on: bool):
        with self.lock:
            self.follow_live = bool(on)

    # ------------------------------------------------------------------ run control (through run_demo.py)
    def start(self, demo: str | None = None, confirm: bool = False, seconds: int = 480, no_home: bool = False,
              no_sensors: bool = False, replace_native: bool = False, case: int | None = None,
              instruction: str | None = None):
        if not confirm:
            raise ValueError("开跑前需要确认：WebUI 已结束上一轮、场景已摆好、工作区无人")
        with self.lock:
            demo = demo or self.selected_demo
            if demo not in self.demo_meta:
                raise ValueError(f"未知 Demo: {demo}")
            if demo in CASES and demo in self.demo_meta and self.demo_meta[demo].get("cases"):
                instruction = verbatim_instruction(case, instruction, demo=demo)
            elif case is not None or instruction:
                raise ValueError("原文指令目前只用于 D1、D5 和新版 D4")
            self.require_idle_robot(replace_native=replace_native)
            self.selected_demo = demo
            self.last_error = None
            self.runner.start(demo, seconds=seconds, no_home=no_home, no_sensors=no_sensors, container=self.container,
                              replace_native=replace_native, instruction=instruction)
            self.follow_live = True
            self._note("start", f"run_demo.py {demo} --seconds {seconds}" + (" --no-home" if no_home else "")
                       + (" --no-sensors" if no_sensors else "") + (" --replace-native" if replace_native else "")
                       + (f" --instruction {instruction}" if instruction else ""))

    def stop(self, force: bool = False):
        with self.lock:
            if self.runner.active:
                self.runner.stop(force=force)
                self._note("force_stop" if force else "stop", "SIGKILL 进程组" if force else "Ctrl+C → STOP/CLOSE")

    def reset(self, confirm: bool = False):
        if not confirm:
            raise ValueError("回零前需要确认：WebUI 已结束上一轮、工作区无人")
        with self.lock:
            self.require_idle_robot()
            self.last_error = None
            self.runner.start(None, container=self.container)
            self._note("reset", "请求手动回零")

    def chassis_move(self, direction: str, *, mm: int = 50, degrees: int = 10, execute: bool = False,
                     confirm: bool = False, ssh_host: str | None = None, ssh_port: int | None = None):
        if execute and not confirm:
            raise ValueError("底盘移动前需要确认：周围无障碍物、工作区无人")
        with self.lock:
            if execute:
                self.require_idle_robot()
            host = ssh_host if ssh_host is not None else self.chassis_ssh_host
            port = ssh_port if ssh_port is not None else self.chassis_ssh_port
            self.last_error = None
            self.chassis.start(direction, mm=mm, degrees=degrees, execute=execute, container=self.container,
                               ssh_host=host or None, ssh_port=port)
            amount = f"{degrees}deg" if direction in ("left", "right") else f"{mm}mm"
            self._note("chassis_move" if execute else "chassis_check", f"{direction} {amount}")

    def chassis_cancel(self):
        with self.lock:
            if self.chassis.active:
                self.chassis.cancel()
                self._note("chassis_cancel", "已请求中止底盘动作")

    def require_idle_robot(self, *, replace_native=False):
        session = self.robot_session()
        if session.get("error"):
            raise RuntimeError(session["error"])
        if session["busy"]:
            if session.get("source") == "native":
                if replace_native:
                    return
                raise RuntimeError("官方客户端会话仍在运行，请在原终端或官方 WebUI 停止。")
            raise RuntimeError("已有一轮运行或正在回零，请先等当前操作结束。")

    def robot_session(self):
        try:
            session = operation_status()
            if session["busy"]:
                self._native_checked_at = None
                return session
            now = time.monotonic()
            if self._native_checked_at is None or now - self._native_checked_at >= 3:
                self._native_checked_at = now
                try:
                    running = native_client_running(self.container)
                    self._native_status = {"busy": running, "source": "native" if running else None}
                except RuntimeError as exc:
                    self._native_status = {"busy": False, "error": str(exc)}
            return self._native_status
        except OSError:
            return {"busy": False, "error": "无法读取现场操作锁。"}

    # ------------------------------------------------------------------ read-only helpers kept from the old console
    def _load_calibration_meta(self) -> dict:
        cam_sn = RUNS_DIR / "2026-11-27-calibration" / "camera_sn.yaml"
        meta = {}
        if cam_sn.is_file():
            for line in cam_sn.read_text(errors="replace").splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    meta[k.strip()] = v.strip()
        return meta

    def poll_ros_telemetry(self) -> dict:
        """Run body_telemetry.py (read-only) inside the robot container."""
        source = HERE / "body_telemetry.py"
        error = None
        if not shutil.which("docker"):
            error = "本机没有 docker 命令（不在机器人主机上）"
        else:
            try:
                proc = subprocess.run(
                    ["docker", "exec", "-i", self.container, "bash", "-c",
                     "source /opt/xr/bot/setup.bash >/dev/null 2>&1 && exec python3 -"],
                    input=source.read_bytes(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=6, check=False)
                if proc.returncode == 0 and proc.stdout.strip():
                    parsed = json.loads(proc.stdout.decode())
                    with self.lock:
                        self.live_body_telemetry, self.live_body_error, self.live_body_at = parsed, None, time.time()
                        self._note("poll_ros", "ROS2 遥测已刷新")
                    return {"ok": True}
                error = proc.stderr.decode(errors="replace").strip() or f"容器 {self.container} 未运行或 ROS 不可达"
            except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
                error = str(exc)
        with self.lock:
            self.live_body_error, self.live_body_at = error[:240], time.time()
        return {"ok": False, "error": self.live_body_error}

    def run_vlm_diagnose(self) -> dict:
        """One DeepSeek look at the currently shown camera frames (does not touch the robot)."""
        key_file = os.environ.get("DEEPSEEK_KEY_FILE") or str(Path.home() / ".embodied-agent-hackathon" / "deepseek.key")
        if not Path(key_file).is_file():
            return {"ok": False, "error": f"未找到 DeepSeek 凭据文件: {key_file}"}
        cams = self.current_snapshot().get("cameras") or {}
        if "front" not in cams:
            return {"ok": False, "error": "当前帧没有头部相机图像"}
        goal = self.demo_meta.get(self.selected_demo, {}).get("goal", "")
        try:
            os.environ["DEEPSEEK_KEY_FILE"] = key_file
            from deepseek import DeepSeek, image_part
            llm = DeepSeek(os.environ.get("AGENT_MODEL", "deepseek-flash"), timeout=25.0)
            parts = [{"type": "text", "text": f"Task goal: {goal}\nDescribe the objects, colour card and state in "
                      "these robot camera views, whether the scene is ready and the next action. Reply JSON: "
                      '{"seen": "...", "card_order": [...], "ready": true|false, "next_action": "..."}'}]
            for key in ("front", "left_wrist", "right_wrist"):
                if key in cams:
                    parts += [{"type": "text", "text": f"[{key}]"},
                              image_part(base64.b64encode(Path(cams[key]).read_bytes()).decode("ascii"))]
            res = llm.ask_json("You are a robot scene inspector. Reply JSON only.", parts, max_tokens=1500)
            with self.lock:
                self.vlm_diagnosis = {"t": time.time(), "goal": goal, "result": res}
                self._note("vlm_diagnose", str(res.get("seen", ""))[:80])
            return {"ok": True}
        except Exception as exc:                  # shown to the operator; nothing else depends on it
            return {"ok": False, "error": repr(exc)}

    # ------------------------------------------------------------------ cameras
    def current_snapshot(self) -> dict:
        with self.lock:
            stages = self._data().current_stages()
            if not stages:
                return {"kind": "empty", "stage": "none", "raw": {}, "cameras": {}, "depth_meta": {}}
            idx = max(0, min(len(stages) - 1, self.stage_index))
            return load_snapshot_payload(Path(stages[idx]["path"]))

    def _live_port(self) -> int | None:
        """The sensor bridge port of the shown run while it is being written (its live head camera)."""
        run = self.runner.view()
        if run["active"] and Path(run["run_dir"] or "") == self.active_run_dir:
            return None if run["options"].get("no_sensors") else int(run["options"].get("port", 8002)) + 10
        if time.time() - _mtime(self.active_run_dir) < LIVE_WINDOW_S and (self.active_run_dir / "sensor_bridge.jsonl").is_file():
            return DEFAULT_BRIDGE_PORT
        return None

    def latest_agent_frame(self) -> Path | None:
        frames = sorted((self.active_run_dir / "frames").glob("*.jpg"), key=lambda p: p.stat().st_mtime)
        frames = [p for p in frames if p.name != "card_crop.jpg"]
        return frames[-1] if frames else None

    def get_camera_bytes(self, cam: str, colormap: str = "turbo") -> tuple[bytes, str, dict]:
        if self.camera_mode == "live" and cam in ("front", "left_wrist", "right_wrist", "chassis"):
            jpeg = self.ros.get(f"/image/{cam}")
            if jpeg:
                return jpeg, "image/jpeg", {"live": "ros"}
        if cam == "front" and (port := self._live_port()):
            jpeg = bridge_color(port)
            if jpeg:
                return jpeg, "image/jpeg", {"live": True}
        if cam == "agent_frame":
            frame = self.latest_agent_frame()
            if frame:
                return frame.read_bytes(), "image/jpeg", {"file": frame.name}
        snap = self.current_snapshot()
        cams = snap.get("cameras") or {}
        if cam == "head_depth" and "head_depth" in cams:
            path = Path(cams["head_depth"])
            key = (str(path), colormap)
            with self.lock:
                cached = self._depth_cache.get(key)
            if cached is None:
                dm = snap.get("depth_meta") or {}
                cached = render_depth_png(path, width=int(dm.get("width", 320)), height=int(dm.get("height", 200)),
                                          step=int(dm.get("step", 640)), is_bigendian=int(dm.get("is_bigendian", 0)),
                                          colormap=colormap)
                with self.lock:
                    self._depth_cache[key] = cached
            return cached[0], "image/png", cached[1]
        if cam in cams:
            return Path(cams[cam]).read_bytes(), "image/jpeg", {}
        buf = io.BytesIO()
        Image.new("RGB", (640, 360), (15, 23, 36)).save(buf, format="PNG")
        return buf.getvalue(), "image/png", {"missing": True}

    # ------------------------------------------------------------------ the page's one poll
    def get_state_payload(self) -> dict:
        with self.lock:
            self._follow()
            data = self._data()
            run = self.runner.view()
            runs = self._scan_runs()
            stages = data.current_stages()
            snap = self.current_snapshot()
            events, source = data.events()
            chunks = [c for c in data.chunks() if c.get("event") == "chunk"]
            latest = chunks[-1] if chunks else None
            sensors = data.sensor_view()
            port = self._live_port()
            if port:
                sensors["live"] = bridge_health(port)
            ros_state = self.ros.state() if self.camera_mode == "live" else None
            if ros_state:
                sensors["ros"] = ros_state
            topics = build_topics_view(snap, latest, self.live_body_telemetry, self.calibration_meta)
            if sensors.get("head") and not topics.get("head_pose"):
                topics["head_pose"] = [sensors["head"].get("yaw"), sensors["head"].get("pitch")]

            ledger = summarize(events)
            episode = next((e for e in events if e.get("event") == "episode"), None)
            goal = (episode or {}).get("task") or self.demo_meta.get(self.selected_demo, {}).get("goal")
            logs = {}
            for name in LOG_FILES:
                if name == "run_demo":
                    if run["output"] and run["run_dir"] and Path(run["run_dir"]) == self.active_run_dir:
                        logs["run_demo (控制台启动)"] = "\n".join(run["output"])
                    continue
                text = text_tail(self.active_run_dir / name)
                if text:
                    logs[name] = text
            depth_stats = {}
            if "head_depth" in snap.get("cameras", {}):
                depth_stats = self.get_camera_bytes("head_depth")[2]
            started = run["started_at"] if run["run_dir"] and Path(run["run_dir"]) == self.active_run_dir else None
            elapsed = ((run["ended_at"] or time.time()) - started) if started else None
            return {
                "timestamp": time.time(),
                "status": run["phase"] if run["active"] or started else (
                    "live" if time.time() - _mtime(self.active_run_dir) < LIVE_WINDOW_S else "review"),
                "runner": run,
                "chassis": self.chassis.view(),
                "chassis_ssh": {"host": self.chassis_ssh_host, "port": self.chassis_ssh_port},
                "robot_session": self.robot_session(),
                "elapsed_s": round(elapsed, 1) if elapsed is not None else None,
                "budget_s": int(run["options"].get("seconds", 480)) if started else None,
                "selected_demo": self.selected_demo,
                "demos": list(self.demo_meta.values()),
                "goal": goal,
                "follow_live": self.follow_live,
                "active_run": self.active_run_dir.name,
                "runs": runs,
                "stages": stages,
                "stage_index": self.stage_index,
                "current_stage": snap.get("stage"),
                "available_cameras": sorted(set(snap.get("cameras", {})) | ({"front"} if port else set())
                                            | ({"agent_frame"} if self.latest_agent_frame() else set())),
                "live_camera": bool(port) or bool(ros_state),
                "camera_mode": self.camera_mode,
                "ros_live": {"enabled": self.ros.enabled, "ok": bool(ros_state), "error": self.ros.error,
                             "camera_age_s": (ros_state or {}).get("camera_age_s")},
                "depth_stats": depth_stats,
                "thinking": {**ledger, "source": source, "goal": goal,
                             "events": [{**e, "category": category(e)} for e in events[-100:]],
                             "vlm_diagnosis": self.vlm_diagnosis},
                "llm_calls": data.llm_calls(),
                "key_events": key_events(events),
                "hold": hold_state(events),
                "sensors": sensors,
                "topics": topics,
                "audit_summary": {"total_chunks": len(chunks), "latest": latest, "recent_chunks": chunks[-30:]},
                "live_ros": {"telemetry": self.live_body_telemetry, "error": self.live_body_error,
                             "polled_at": self.live_body_at},
                "logs": logs,
                "command_history": list(self.command_history),
                "last_error": self.last_error,
            }


def make_handler(state: DashboardState):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format, *args):  # noqa: A002
            pass

        def _send(self, data: bytes, ctype: str, status: int = 200):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _json(self, payload: dict, status: int = 200):
            self._send(json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8"),
                       "application/json; charset=utf-8", status)

        def do_GET(self):
            parsed = urlparse(self.path)
            path, qs = parsed.path, parse_qs(parsed.query)
            if path == "/api/state":
                return self._json(state.get_state_payload())
            if path.startswith("/api/camera/"):
                data, ctype, _ = state.get_camera_bytes(path.removeprefix("/api/camera/"),
                                                        colormap=(qs.get("colormap") or ["turbo"])[0])
                return self._send(data, ctype)
            rel = "index.html" if path in ("/", "") else path.lstrip("/")
            target = (WEBUI_DIR / rel).resolve()
            if not target.is_relative_to(WEBUI_DIR.resolve()) or not target.is_file():
                return self._json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
            ctype, _ = mimetypes.guess_type(str(target))
            return self._send(target.read_bytes(), ctype or "application/octet-stream")

        def do_POST(self):
            if urlparse(self.path).path != "/api/control":
                return self._json({"error": "Not found"}, status=404)
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length) or b"{}")
                action = body.get("action")
                result = {"ok": True}
                if action == "start":
                    state.start(body.get("demo"), confirm=body.get("confirm") is True,
                                seconds=int(body.get("seconds", 480)), no_home=bool(body.get("no_home")),
                                no_sensors=bool(body.get("no_sensors")),
                                replace_native=body.get("replace_native") is True,
                                case=int(body["case"]) if body.get("case") not in (None, "") else None,
                                instruction=body.get("instruction"))
                elif action == "reset":
                    state.reset(confirm=body.get("confirm") is True)
                elif action == "stop":
                    state.stop(force=bool(body.get("force")))
                elif action == "chassis_move":
                    ssh_port = body.get("ssh_port")
                    state.chassis_move(
                        str(body.get("direction", "")),
                        mm=int(body.get("mm", 50)),
                        degrees=int(body.get("degrees", 10)),
                        execute=bool(body.get("execute")),
                        confirm=body.get("confirm") is True,
                        ssh_host=body.get("ssh_host"),
                        ssh_port=int(ssh_port) if ssh_port not in (None, "") else None,
                    )
                elif action == "chassis_cancel":
                    state.chassis_cancel()
                elif action == "select_demo":
                    state.select_demo(str(body.get("demo")))
                elif action == "select_run":
                    state.select_run(str(body.get("run")))
                elif action == "select_stage":
                    state.select_stage(int(body.get("index", 0)))
                elif action == "camera_mode":
                    state.set_camera_mode(str(body.get("mode")))
                elif action == "follow_live":
                    state.set_follow(bool(body.get("on", True)))
                elif action == "poll_ros":
                    result = state.poll_ros_telemetry()
                elif action == "vlm_diagnose":
                    result = state.run_vlm_diagnose()
                else:
                    return self._json({"ok": False, "error": f"未知操作: {action}"}, status=400)
                return self._json({**result, "state": state.get_state_payload()})
            except (ValueError, RuntimeError, OSError) as exc:
                return self._json({"ok": False, "error": str(exc)}, status=400)

    return Handler


def main():
    parser = argparse.ArgumentParser(description="EX001 run monitor (start/stop through run_demo.py)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--run", default=None, help="run folder inside onsite/runs/ to show first")
    parser.add_argument("--container", default="ex001_client-robot_client-1")
    parser.add_argument("--demo-script", type=Path, default=HERE / "run_demo.py",
                        help="path to the deployed onsite/run_demo.py")
    parser.add_argument("--new-demo4-script", type=Path, help="independent launcher for new-demo4")
    parser.add_argument("--chassis-script", type=Path, help="path to onsite/chassis_move.py")
    parser.add_argument("--chassis-ssh-host", default=None, help="optional SSH host (e.g. xr@10.230.20.20) for chassis_move")
    parser.add_argument("--chassis-ssh-port", type=int, default=None, help="optional SSH port for chassis_move")
    parser.add_argument("--runs-dir", action="append", default=None,
                        help="folder (or glob) of run folders; repeatable (default onsite/runs). On the robot host: "
                             "'~/.local/share/embodied-agent-hackathon/releases/*/onsite/runs'")
    args = parser.parse_args()
    runner = DemoRunner(script=args.demo_script, new_demo4_script=args.new_demo4_script)
    for launcher in (runner.script, runner.new_demo4_script):
        if launcher is not None and not launcher.is_file():
            parser.error(f"找不到启动脚本：{launcher}")
    default_chassis = runner.script.with_name("chassis_move.py")
    chassis_script = args.chassis_script or (default_chassis if default_chassis.is_file() else HERE / "chassis_move.py")
    chassis = ChassisRunner(python=runner.python, script=chassis_script)
    state = DashboardState(initial_run=args.run, container=args.container, runner=runner,
                           runs_dir=args.runs_dir, chassis=chassis,
                           chassis_ssh_host=args.chassis_ssh_host, chassis_ssh_port=args.chassis_ssh_port)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    import signal

    def _terminate(signum, frame):            # SIGTERM (and SIGINT in a background job) end the server cleanly
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _terminate)
    signal.signal(signal.SIGINT, _terminate)
    print(f"EX001 monitor listening at http://{args.host}:{args.port}", flush=True)
    print(f"Demo launcher: {runner.script}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if state.chassis.active:
            state.chassis_cancel()
        if state.runner.active:
            if state.runner.view()["operation"] == "reset":
                print("Waiting for manual homing to finish.", flush=True)
            else:
                print("A run started from the console is still active; stopping it with Ctrl+C.", flush=True)
                state.stop()
            state.runner.proc.wait()
        state.ros.close()
        server.server_close()


if __name__ == "__main__":
    main()

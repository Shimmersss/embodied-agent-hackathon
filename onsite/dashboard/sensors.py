"""Jaw, wrench and head readings recorded by sensor_bridge.py (sensor_bridge.jsonl in a run directory)."""
from __future__ import annotations

from collections import deque
import json
import urllib.request

HISTORY_S = 60.0           # seconds of jaw / wrench history kept for the sparklines
HISTORY_STEP_S = 0.2       # one point per 0.2 s


class SensorLog:
    """Fold sensor_bridge.jsonl records (fed in order) into the latest values and a short history."""

    def __init__(self):
        self.jaw = {}
        self.wrench = {}
        self.baseline = {}
        self.head = None
        self.bridge = None
        self.history = {arm: deque(maxlen=int(HISTORY_S / HISTORY_STEP_S)) for arm in ("left", "right")}
        self._last_point = {}

    def feed(self, record: dict):
        kind = record.get("event")
        if kind == "gripper":
            arm = record["arm"]
            t = record.get("stamp_ns", 0) / 1e9
            self.jaw[arm] = {"t": t, "pos": record.get("pos"), "vel": record.get("vel"), "eff": record.get("eff")}
            self._point(arm, t)
        elif kind == "wrench":
            arm = record["arm"]
            delta = record.get("f_base_delta")
            self.wrench[arm] = {"t": record.get("stamp_ns", 0) / 1e9, "f_base": record.get("f_base"),
                                "f_base_delta": delta,
                                "delta_norm": round(sum(v * v for v in delta) ** 0.5, 3) if delta else None}
        elif kind == "wrench_baseline":
            self.baseline[record["arm"]] = {"f_base": record.get("f_base"), "spread": record.get("spread")}
        elif kind == "head":
            self.head = {"pitch": record.get("pitch"), "yaw": record.get("yaw"), "t": record.get("stamp_ns", 0) / 1e9}
        elif kind in ("sensor_bridge_ready", "sensor_bridge_stopped"):
            self.bridge = kind.removeprefix("sensor_bridge_")

    def _point(self, arm: str, t: float):
        if t - self._last_point.get(arm, 0.0) < HISTORY_STEP_S:
            return
        self._last_point[arm] = t
        jaw = self.jaw.get(arm) or {}
        wrench = self.wrench.get(arm) or {}
        self.history[arm].append([round(t, 2), jaw.get("pos"), jaw.get("eff"), wrench.get("delta_norm")])

    def view(self) -> dict:
        return {"jaw": self.jaw, "wrench": self.wrench, "baseline": self.baseline, "head": self.head,
                "bridge": self.bridge, "history": {arm: list(h) for arm, h in self.history.items()}}


def bridge_health(port: int, timeout: float = 0.5) -> dict | None:
    """The live sensor bridge's /health, when one is serving on this host."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=timeout) as reply:
            return json.load(reply)
    except (OSError, ValueError):
        return None


def bridge_color(port: int, timeout: float = 1.0) -> bytes | None:
    """The live head colour JPEG from the sensor bridge's /frame (None when no bridge is serving)."""
    try:
        import io

        import numpy as np

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/frame", timeout=timeout) as reply:
            data = reply.read()
        with np.load(io.BytesIO(data)) as frame:
            jpeg = frame["color_jpeg"] if "color_jpeg" in frame.files else None
            return jpeg.tobytes() if jpeg is not None and jpeg.size else None
    except (OSError, ValueError, KeyError):
        return None

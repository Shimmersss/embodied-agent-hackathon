"""Recorded snapshot stages: discovery, camera paths and head-depth colouring (moved from dashboard_server)."""
from __future__ import annotations

import io
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image


def _turbo_lut() -> np.ndarray:
    """256x3 uint8 colormap (approx Turbo) without matplotlib dependency."""
    x = np.linspace(0.0, 1.0, 256)
    r = np.clip(34.61 + x * (1172.33 - x * (10793.56 - x * (33300.12 - x * (38394.49 - x * 14825.05)))), 0, 255)
    g = np.clip(23.31 + x * (557.33 + x * (1225.33 - x * (3574.96 - x * (1073.77 + x * 707.56)))), 0, 255)
    b = np.clip(27.20 + x * (3211.10 - x * (15327.97 - x * (27814.00 - x * (22569.18 - x * 6838.66)))), 0, 255)
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


TURBO_LUT = _turbo_lut()


def render_depth_png(bin_path: Path, width: int = 320, height: int = 200,
                     step: int = 640, is_bigendian: int = 0, colormap: str = "turbo") -> tuple[bytes, dict]:
    """Convert raw 16UC1 depth binary (mm) into a colorized PNG and summary stats."""
    dtype = ">u2" if is_bigendian else "<u2"
    raw = np.fromfile(bin_path, dtype=dtype)
    expected = height * (step // 2)
    if raw.size < expected:
        raise ValueError(f"Depth file {bin_path} too small ({raw.size} < {expected})")
    z_mm = raw[:expected].reshape(height, step // 2)[:, :width].astype(np.float32)
    valid = (z_mm > 50.0) & (z_mm < 3500.0)
    if np.any(valid):
        lo = float(np.percentile(z_mm[valid], 2))
        hi = float(np.percentile(z_mm[valid], 98))
        med = float(np.median(z_mm[valid]))
        min_v = float(np.min(z_mm[valid]))
        max_v = float(np.max(z_mm[valid]))
    else:
        lo, hi, med, min_v, max_v = 300.0, 2000.0, 0.0, 0.0, 0.0
    span = max(hi - lo, 50.0)
    norm = np.clip((z_mm - lo) / span, 0.0, 1.0)
    idx = np.clip((norm * 255.0).astype(np.int32), 0, 255)
    if colormap == "gray":
        gray = (255 - idx).astype(np.uint8)
        rgb = np.stack([gray, gray, gray], axis=-1)
    else:
        rgb = TURBO_LUT[idx]
    rgb[~valid] = np.array([15, 23, 36], dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").resize((640, 400), Image.NEAREST).save(buf, format="PNG")
    stats = {
        "width": width,
        "height": height,
        "valid_pct": round(float(np.mean(valid)) * 100.0, 1),
        "min_mm": round(min_v, 1),
        "median_mm": round(med, 1),
        "max_mm": round(max_v, 1),
        "range_lo_mm": round(lo, 1),
        "range_hi_mm": round(hi, 1),
    }
    return buf.getvalue(), stats


def _quat_to_yaw(q: dict) -> float:
    x, y, z, w = float(q.get("x", 0)), float(q.get("y", 0)), float(q.get("z", 0)), float(q.get("w", 1))
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _quat_to_rpy(q: dict) -> list[float]:
    x, y, z, w = float(q.get("x", 0)), float(q.get("y", 0)), float(q.get("z", 0)), float(q.get("w", 1))
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    sinp = max(-1.0, min(1.0, 2 * (w * y - z * x)))
    pitch = math.asin(sinp)
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return [round(roll, 4), round(pitch, 4), round(yaw, 4)]


def discover_snapshots(run_dir: Path) -> list[dict]:
    """Find ordered snapshot stages in a run directory."""
    if not run_dir.exists():
        return []
    preferred_order = [
        "precheck", "before-reset", "after-reset", "case1-precheck",
        "during-01", "run-01", "run-02", "run-03", "final",
        "bottle-return-start", "lift-view", "bottle-down", "bottle-released",
        "battery-home", "battery-jaw-check", "battery-pregrasp", "battery-contact", "battery-after-close",
    ]
    found = []
    for sub in sorted(run_dir.iterdir()):
        if sub.is_dir() and (sub / "snapshot.json").is_file():
            found.append(sub)
    calib_dir = run_dir / "calib"
    if calib_dir.is_dir():
        for sess in sorted(calib_dir.iterdir()):
            if sess.is_dir() and any(sess.glob("*_front.jpg")):
                found.append(sess)
    # Also support direct calibration snapshots like mobile-side/
    if (run_dir / "snapshot.json").is_file():
        found.insert(0, run_dir)
    if (run_dir / "mobile-side" / "snapshot.json").is_file():
        for sub in sorted((run_dir / "mobile-side").iterdir()):
            if sub.is_dir() and (sub / "snapshot.json").is_file():
                found.append(sub)
        found.append(run_dir / "mobile-side")

    def sort_key(p: Path):
        name = p.name
        idx = preferred_order.index(name) if name in preferred_order else 999
        return (idx, str(p))

    unique = []
    seen = set()
    for p in sorted(found, key=sort_key):
        rp = str(p.resolve())
        if rp not in seen:
            seen.add(rp)
            unique.append({"name": p.name if p != run_dir else "root", "path": str(p)})
    return unique



def load_snapshot_payload(stage_dir: Path) -> dict:
    """Parse snapshot.json + calib state json into normalized camera paths + ROS2 topic telemetry."""
    snap_file = stage_dir / "snapshot.json"
    if snap_file.is_file():
        data = json.loads(snap_file.read_text(errors="replace"))
        cams = {}
        for key, candidate in (
            ("front", (data.get("head_image", {}).get("file"), data.get("front", {}).get("file"), "head_image.jpg", "front.jpg")),
            ("left_wrist", (data.get("left_wrist", {}).get("file"), data.get("wrist_camera1", {}).get("file"), "left_wrist.jpg", "wrist_camera1.jpg")),
            ("right_wrist", (data.get("right_wrist", {}).get("file"), data.get("wrist_camera3", {}).get("file"), "right_wrist.jpg", "wrist_camera3.jpg")),
            ("chassis", (data.get("chassis_image", {}).get("file"), "chassis_image.jpg")),
        ):
            for fname in candidate:
                if fname and (stage_dir / fname).is_file():
                    cams[key] = str(stage_dir / fname)
                    break
                if fname and (stage_dir.parent / fname).is_file() and stage_dir.parent.name == "mobile-side":
                    cams[key] = str(stage_dir.parent / fname)
                    break
        depth_meta = data.get("head_depth") or data.get("depth") or {}
        depth_file = depth_meta.get("file") or ("head_depth.bin" if (stage_dir / "head_depth.bin").is_file() else "depth.bin")
        if depth_file and (stage_dir / depth_file).is_file():
            cams["head_depth"] = str(stage_dir / depth_file)
        elif depth_file and (stage_dir.parent / depth_file).is_file() and stage_dir.parent.name == "mobile-side":
            cams["head_depth"] = str(stage_dir.parent / depth_file)
        return {"kind": "snapshot", "stage": stage_dir.name, "raw": data, "cameras": cams, "depth_meta": depth_meta}

    # Check calib session folder (00_front.jpg, 00_state.json, etc.)
    fronts = sorted(stage_dir.glob("*_front.jpg"))
    if fronts:
        latest = fronts[-1]
        prefix = latest.name.split("_", 1)[0]
        cams = {"front": str(latest)}
        for cam in ("left_wrist", "right_wrist"):
            p = stage_dir / f"{prefix}_{cam}.jpg"
            if p.is_file():
                cams[cam] = str(p)
        state_file = stage_dir / f"{prefix}_state.json"
        raw = json.loads(state_file.read_text(errors="replace")) if state_file.is_file() else {}
        return {"kind": "calib", "stage": f"{stage_dir.name}#{prefix}", "raw": raw, "cameras": cams, "depth_meta": {}}

    return {"kind": "empty", "stage": stage_dir.name, "raw": {}, "cameras": {}, "depth_meta": {}}


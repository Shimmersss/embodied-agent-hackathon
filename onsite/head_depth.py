"""Head RGB-D on site: where a named roll lies on the table, and which gripper should take it.

Real Demo1, 2026-11-27: WALL-X kept sending the right gripper to the roll nearest it (earth-yellow, red) whatever
colour the command named. A command opening with "Use the left gripper to ..." moved the left gripper onto the
yellow cube earlier that day. So when the relay starts a new pickup target it holds both arms, asks DeepSeek for
the target's box in the head colour image, lifts the box into 3D with the head depth camera and its transforms
(served by sensor_bridge.py) and names the gripper on that side.
"""
from __future__ import annotations

import base64
import concurrent.futures
from contextvars import copy_context
import io
import math
import time
import urllib.request

import numpy as np

LATERAL_M = 0.04           # |y| in base_link beyond which the side decides; nearer the middle the nearer jaw does
RAISED_M = (0.006, 0.12)   # a roll's surface above the surrounding table (flat rolls ~13-30 mm, upright ~60 mm)
MIN_POINTS = 6
# A grounding box must show the roll: enough of its colour, and some white table (around the ring and in its hole).
# Real Demo1 run 5: DeepSeek boxed the inside of the brown box as the light purple roll (purple 0.000, white 0.002);
# run 3 boxed empty table as the black roll (black 0.000, white 0.881). Correct roll boxes in runs 3-5: target colour
# 0.08-0.61 (black lowest), white 0.35-0.63. The cardboard alone matches earth-yellow (0.60), hence the white test.
MIN_COLOUR = {"black": 0.04}
MIN_COLOUR_DEFAULT = 0.12
WHITE_RANGE = (0.10, 0.80)


def fetch(port: int, timeout: float = 2.0) -> dict | None:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/frame", timeout=timeout) as reply:
            data = reply.read()
        with np.load(io.BytesIO(data)) as npz:
            return {key: npz[key] for key in npz.files}
    except (OSError, ValueError, KeyError):
        return None


def depth_points(frame: dict) -> tuple[np.ndarray, np.ndarray]:
    """Every valid depth pixel as a base_link point and its pixel in the head colour image."""
    z = frame["depth_mm"].astype(float) * 0.001
    kd = np.asarray(frame["depth_k"], float).reshape(3, 3)
    yy, xx = np.indices(z.shape)
    valid = (z > 0.1) & (z < 3.0)
    camera = np.column_stack(((xx[valid] - kd[0, 2]) * z[valid] / kd[0, 0],
                              (yy[valid] - kd[1, 2]) * z[valid] / kd[1, 1], z[valid], np.ones(valid.sum())))
    base = (camera @ np.asarray(frame["base_from_depth"], float).T)[:, :3]
    color = (camera @ np.asarray(frame["color_from_depth"], float).T)[:, :3]
    ahead = color[:, 2] > 0.05
    base, color = base[ahead], color[ahead]
    u, v = color[:, 0] / color[:, 2], color[:, 1] / color[:, 2]
    d = list(np.asarray(frame["color_d"], float)) + [0.0] * 8
    k1, k2, p1, p2, k3, k4, k5, k6 = d[:8]
    r2 = u * u + v * v
    radial = (1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3) / (1 + k4 * r2 + k5 * r2 ** 2 + k6 * r2 ** 3)
    kc = np.asarray(frame["color_k"], float).reshape(3, 3)
    x = kc[0, 0] * (u * radial + 2 * p1 * u * v + p2 * (r2 + 2 * u * u)) + kc[0, 2]
    y = kc[1, 1] * (v * radial + p1 * (r2 + 2 * v * v) + 2 * p2 * u * v) + kc[1, 2]
    return base, np.column_stack((x, y))


def locate(frame: dict, box: tuple[float, float, float, float]) -> tuple[np.ndarray | None, dict]:
    """Median base_link point of the surface raised above the table inside a colour-image box."""
    base, pixels = depth_points(frame)
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    inside = (pixels[:, 0] >= x1) & (pixels[:, 0] <= x2) & (pixels[:, 1] >= y1) & (pixels[:, 1] <= y2)
    pad = 0.6 * max(w, h)
    near = ((pixels[:, 0] >= x1 - pad) & (pixels[:, 0] <= x2 + pad) & (pixels[:, 1] >= y1 - pad)
            & (pixels[:, 1] <= y2 + pad) & ~inside)
    info = {"box_points": int(inside.sum()), "ring_points": int(near.sum())}
    if inside.sum() < MIN_POINTS or near.sum() < MIN_POINTS:
        return None, info
    table = float(np.percentile(base[near, 2], 30))      # the ring may catch another roll or the box wall
    lift = base[:, 2] - table
    raised = inside & (lift >= RAISED_M[0]) & (lift <= RAISED_M[1])
    info.update(table_z=round(table, 4), raised_points=int(raised.sum()))
    if raised.sum() < MIN_POINTS:
        return None, info
    point = np.median(base[raised], axis=0)
    info.update(height_mm=round(float(np.median(lift[raised])) * 1000, 1))
    return point, info


def choose_arm(point: np.ndarray, frame: dict) -> tuple[str, str]:
    """base_link: y > 0 is the robot's left."""
    y = float(point[1])
    if y >= LATERAL_M:
        return "left", "left of centre"
    if y <= -LATERAL_M:
        return "right", "right of centre"
    tips = {arm: np.asarray(frame.get(f"tip_{arm}", [np.nan] * 3), float) for arm in ("left", "right")}
    gaps = {arm: float(np.linalg.norm(tip[:2] - point[:2])) for arm, tip in tips.items() if np.isfinite(tip).all()}
    if len(gaps) == 2:
        arm = min(gaps, key=gaps.get)
        return arm, "nearer jaw near the centre"
    return ("left" if y >= 0 else "right"), "centre, side by sign"


def box_check(jpeg_b64: str, box, target: str) -> tuple[bool, dict]:
    """Does the box show the named roll: its colour plus white table around and inside the ring?"""
    from PIL import Image
    from grasp_feedback import _target_pixels

    with Image.open(io.BytesIO(base64.b64decode(jpeg_b64))) as image:
        crop = image.convert("RGB").crop(tuple(int(round(v)) for v in box)).convert("HSV")
    hsv = np.asarray(crop)
    if hsv.size == 0:
        return False, {"colour_share": 0.0, "white_share": 0.0}
    h, s, v = hsv.transpose(2, 0, 1).astype(int)
    colour = float(_target_pixels(hsv, target).mean())
    white = float(((v >= 170) & (s <= 45)).mean())
    name = target.removesuffix(" tape roll").removesuffix(" cube")
    ok = colour >= MIN_COLOUR.get(name, MIN_COLOUR_DEFAULT) and WHITE_RANGE[0] <= white <= WHITE_RANGE[1]
    return ok, {"colour_share": round(colour, 3), "white_share": round(white, 3)}


def ground_box(llm, jpeg_b64: str, target: str, avoid=None) -> tuple[float, float, float, float] | None:
    """DeepSeek's tight box of the target on the table, in colour-image pixels."""
    from PIL import Image
    from deepseek import image_part, parse_json

    with Image.open(io.BytesIO(base64.b64decode(jpeg_b64))) as image:
        width, height = image.size
    prompt = (f"Locate the {target} lying on the tabletop. Ignore the bars of the printed colour card, anything "
              "inside the brown box and anything held by a gripper. Give its tight bounding box in this head camera "
              'image with coordinates normalised to [0,1000]. Return only {"visible": true, "bbox": [x_min, y_min, '
              'x_max, y_max]}, or {"visible": false, "bbox": null} if it is not clearly visible.')
    if avoid is not None:
        x1, y1, x2, y2 = (round(1000 * avoid[i] / (width if i % 2 == 0 else height)) for i in range(4))
        prompt += (f" A previous answer [{x1}, {y1}, {x2}, {y2}] did not contain the {target} (it showed something "
                   "else, such as the inside of the brown box or empty table). Look again for the roll itself.")
    answer = parse_json(llm.chat("You are a visual grounding system.",
                                 [{"type": "text", "text": prompt}, image_part(jpeg_b64)], retries=2))
    if not isinstance(answer, dict) or answer.get("visible") is not True:
        return None
    box = answer.get("bbox")
    if (not isinstance(box, list) or len(box) != 4
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in box)):
        return None
    x1, y1, x2, y2 = box
    if not (0 <= x1 < x2 <= 1000 and 0 <= y1 < y2 <= 1000) or (x2 - x1) * (y2 - y1) > 60_000:
        return None
    return x1 * width / 1000, y1 * height / 1000, x2 * width / 1000, y2 * height / 1000


class ArmSelector:
    """One background choice per pickup target; `pending` while it runs (the relay holds both arms meanwhile)."""

    def __init__(self, log, port: int, llm_factory, ground=ground_box, fetch_frame=fetch, max_wait_s: float = 25.0):
        self.log, self.port, self.llm_factory = log, port, llm_factory
        self.ground, self.fetch_frame, self.max_wait_s = ground, fetch_frame, max_wait_s
        self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="arm-select")
        self.target = None
        self.future = None
        self.started = 0.0
        self.arm: str | None = None

    @property
    def pending(self) -> bool:
        return (self.future is not None and not self.future.done()
                and time.monotonic() - self.started < self.max_wait_s)

    def update(self, target: str | None, front_b64: str | None):
        if target != self.target:
            self.target, self.arm, self.future = target, None, None
            if target and front_b64:
                self.started = time.monotonic()
                self.log(event="arm_select_start", target=target)
                self.future = self.pool.submit(copy_context().run, self._choose, target, front_b64)
        if self.future is not None and self.future.done():
            future, self.future = self.future, None
            try:
                self.arm = future.result()
            except Exception as exc:                        # no hint: the command stays as the agent wrote it
                self.arm = None
                self.log(event="arm_select", target=target, arm=None, status="error", error=repr(exc)[:160])

    def _choose(self, target: str, front_b64: str) -> str | None:
        t0 = time.monotonic()
        frame = self.fetch_frame(self.port)
        if frame is None:
            self.log(event="arm_select", target=target, arm=None, status="no_depth_frame")
            return None
        jpeg = frame.get("color_jpeg")
        image = base64.b64encode(jpeg.tobytes()).decode() if jpeg is not None and jpeg.size else front_b64
        llm = self.llm_factory()
        box, rejected = self.ground(llm, image, target), []
        while box is not None:
            ok, shares = box_check(image, box, target)
            if ok:
                break
            rejected.append({"box": [round(v) for v in box], **shares})
            box = self.ground(llm, image, target, avoid=box) if len(rejected) < 2 else None
        if box is None:
            self.log(event="arm_select", target=target, arm=None, status="box_rejected" if rejected else "not_grounded",
                     rejected=rejected, seconds=round(time.monotonic() - t0, 1))
            return None
        point, info = locate(frame, box)
        if point is None:
            self.log(event="arm_select", target=target, arm=None, status="no_raised_depth",
                     box=[round(v) for v in box], seconds=round(time.monotonic() - t0, 1), **info)
            return None
        arm, reason = choose_arm(point, frame)
        self.log(event="arm_select", target=target, arm=arm, status="chosen", reason=reason,
                 point_base=np.round(point, 3).tolist(), box=[round(v) for v in box],
                 seconds=round(time.monotonic() - t0, 1), **info)
        return arm


def with_arm(instruction: str, arm: str | None) -> str:
    """'Use the left gripper to put ...' (the wording that moved the named gripper on site)."""
    if not arm or not instruction or instruction.lower().startswith("use the "):
        return instruction
    return f"Use the {arm} gripper to {instruction[0].lower()}{instruction[1:]}"

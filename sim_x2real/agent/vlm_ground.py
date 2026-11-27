"""Asynchronous image grounding for the RGB-D grasp experiment."""
from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import math
import time

import numpy as np
from PIL import Image

from deepseek import DeepSeek, image_part, parse_json
from rgbd_grasp import locate, vector


def query_region(model, image, target):
    jpeg = image.split(",", 1)[-1]
    with Image.open(BytesIO(base64.b64decode(jpeg, validate=True))) as frame:
        size = frame.size
    description = ("the small dark cylindrical battery lying on the table, possibly with a visible gold terminal. "
                   "Exclude the drink bottle, rectangular packages and black gripper"
                   if target == "battery" else f"the small solid {target} on the tabletop, excluding color-card bars")
    prompt = (f"Locate {description}. Give the tight bounding box in the head camera image, "
              'with coordinates normalized to [0,1000]. Return only '
              '{"visible":true,"bbox":[x_min,y_min,x_max,y_max]} or {"visible":false,"bbox":null} if uncertain.')
    content = [{"type": "text", "text": prompt}, image_part(jpeg)]
    response = DeepSeek(model, timeout=18).chat("You are a visual grounding system.", content, retries=1)
    return parse_region(parse_json(response), size)


def parse_region(answer, size):
    if not isinstance(answer, dict) or answer.get("visible") is not True:
        return None
    box = answer.get("bbox")
    if not isinstance(box, list) or len(box) != 4 or any(
            type(value) not in (float, int) or not math.isfinite(value) for value in box):
        return None
    x1, y1, x2, y2 = box
    if not (0 <= x1 < x2 <= 1000 and 0 <= y1 < y2 <= 1000):
        return None
    dx, dy = x2 - x1, y2 - y1
    if not (dx >= 8 and dy >= 8 and dx * dy <= 60_000):
        return None
    px, py = max(8, dx * 0.25), max(8, dy * 0.25)
    padded = (max(0, x1 - px), max(0, y1 - py), min(1000, x2 + px), min(1000, y2 + py))
    return padded, size


class VLMGrounder:
    """Reuse a visual region only while a fresh, compatible depth component stays there."""

    def __init__(self, log, model, query=query_region):
        self.log = log
        self.model = model
        self.query = query
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vlm-ground")
        self.target = None
        self.future = None
        self.attempts = 0
        self.reference = None
        self.checked = False

    def close(self):
        self.executor.shutdown(wait=False, cancel_futures=True)

    def update(self, target, image, state):
        if target != self.target:
            if self.future is not None:
                self.future.cancel()
            self.target, self.future, self.reference, self.attempts = target, None, None, 0
            self.checked = False
        if target is None or (target != "battery" and not target.endswith(" cube")):
            return
        now = time.monotonic()
        if self.future is not None and self.future.done():
            self._accept_result(now)
        if self.reference is not None and now - self.reference[0] > 50:
            self.reference = None
        if (self.reference is None and self.future is None and self.attempts < 2
                and isinstance(image, str) and image and "head_depth_m" in state):
            self.attempts += 1
            self.source = (now, image, state)
            self.future = self.executor.submit(self.query, self.model, image, target)
            self.log(event="vlm_ground_requested", target=target, attempt=self.attempts)

    def _accept_result(self, now):
        future, self.future = self.future, None
        sent, image, state = self.source
        self.checked = True
        try:
            region = future.result()
        except Exception as exc:
            self.log(event="vlm_ground_result", target=self.target, attempt=self.attempts,
                     status="request_error", error=type(exc).__name__, latency_s=round(now - sent, 2))
            return
        matches = locate(image, state, self.target, region) if region is not None else []
        status = "no_box" if region is None else "no_unique_depth" if len(matches) != 1 else "grounded"
        point = None if len(matches) != 1 else matches[0][0]
        if point is not None:
            self.reference = (now, region, state, point)
        self.log(event="vlm_ground_result", target=self.target, attempt=self.attempts, status=status,
                 latency_s=round(now - sent, 2), region=None if region is None else region[0],
                 contact_w=None if point is None else np.round(point, 4).tolist(), depth_regions=len(matches))

    def point(self, image, state):
        if self.reference is None:
            return None
        _, region, source, expected = self.reference
        before, current = (vector(sample.get("head_camera_pos_w"), 3) for sample in (source, state))
        q0, q1 = (vector(sample.get("head_camera_quat_ros"), 4) for sample in (source, state))
        if (before is None or current is None or q0 is None or q1 is None
                or np.linalg.norm(before - current) > 0.012 or min(np.linalg.norm(q0-q1), np.linalg.norm(q0+q1)) > 0.018):
            return None
        matches = locate(image, state, self.target, region)
        if len(matches) != 1 or np.linalg.norm(matches[0][0] - expected) > 0.025:
            return None
        return matches[0][0]

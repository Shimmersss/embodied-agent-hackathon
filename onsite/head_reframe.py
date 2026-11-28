"""Find a readable opening view for the ordered tape and cube demos."""
from collections import deque
import asyncio
import hashlib
import os
import subprocess

import numpy as np

from body_adjustment import BODY_ACTIONS, LIMITS, OPTIONS, held_actions, measured_state, telemetry

SCENE_LOOKS = int(os.environ.get("ONSITE_SCENE_LOOKS", "3"))
STEP = OPTIONS["look_down"][1]
TOLERANCE = 0.012
WAYPOINTS = ((1, True), (2, True), (1, False), (0, False), (-1, True), (-2, True))


class ScenePlanExhausted(ValueError):
    """The current viewpoint could not produce an initial plan."""


def without_body_actions(reply):
    """Keep auxiliary commands exclusively under the local framing controller."""
    actions = reply.get("actions")
    if not isinstance(actions, dict) or not (BODY_ACTIONS.intersection(actions) or BODY_ACTIONS.intersection(reply)):
        return reply
    return {**{key: value for key, value in reply.items() if key not in BODY_ACTIONS},
            "actions": {key: value for key, value in actions.items() if key not in BODY_ACTIONS}}


async def plan_with_reframe(agent, request, goal, framing):
    try:
        if framing.pending is not None:
            reply = await asyncio.to_thread(framing.advance, request)
            if reply is not None:
                return None, reply
        try:
            instruction = await asyncio.to_thread(agent.step, request, goal)
        except ScenePlanExhausted:
            return None, await asyncio.to_thread(framing.recover, request)
        if agent.awaiting_scene_plan and instruction is not None:
            return None, framing.hold(request)
        return instruction, None
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        framing.log(event="scene_reframe_failed", reason=str(error))
        raise


class HeadReframe:
    def __init__(self, container, meta, b64, log):
        self.container, self.b64, self.log = container, b64, log
        self.horizon = meta.get("action_horizon")
        self.valid_rows = meta.get("valid_rows", self.horizon)
        row_dt = meta.get("row_dt_s")
        if (type(self.horizon) is not int or type(self.valid_rows) is not int
                or not 2 <= self.valid_rows <= self.horizon <= 128
                or type(row_dt) not in (int, float) or not 0.02 <= row_dt <= 0.06
                or (self.valid_rows - 1) * row_dt < 0.8):
            raise ValueError("Head reframing requires a valid synchronous action horizon")
        self.waypoints = None
        self.pending = None

    def _observe(self, request):
        channels = request.get("return_body")
        if (request["embodiment"] != "quanta_x1_pro/gripper-g"
                or not isinstance(channels, dict) or channels.get("head_pose") is not True):
            raise ValueError("Head reframing requires the EX001 G-gripper client with head_pose enabled")
        obs = request["observation"]
        head, _, arms = measured_state(obs)
        front = self.b64(obs["images"]["front"])
        if not front:
            raise ValueError("Head reframing requires a valid front image")
        return head, arms, hashlib.sha256(front.encode()).digest()

    def _reply(self, request, arms, head_actions=None):
        actions = held_actions(arms, self.horizon)
        if head_actions is not None:
            actions["head_pose"] = head_actions
        return {"embodiment": request["embodiment"], "actions": actions,
                "valid_rows": self.valid_rows, "output_source": "harness_head_reframe"}

    def hold(self, request):
        _, arms, _ = self._observe(request)
        return self._reply(request, arms)

    def recover(self, request):
        head, arms, image = self._observe(request)
        if self.waypoints is None:
            lower, upper = LIMITS["head_pose"]
            self.waypoints = deque()
            previous = head[1]
            for offset, review in WAYPOINTS:
                pitch = float(head[1] + offset * STEP)
                if lower <= pitch <= upper and abs(pitch - previous) > 1e-6:
                    self.waypoints.append((pitch, review))
                    previous = pitch
            while self.waypoints and not self.waypoints[-1][1]:
                self.waypoints.pop()
        return self._move(request, head, arms, image)

    def _move(self, request, head, arms, image):
        if not self.waypoints:
            raise ScenePlanExhausted("No readable plan after sweeping the bounded head viewpoints")
        pitch, review = self.waypoints.popleft()
        lower, upper = LIMITS["head_pose"]
        if not lower <= head[1] <= upper or abs(pitch - head[1]) > STEP + TOLERANCE + 1e-6:
            raise ValueError("Measured head pitch is outside the safe reframing step")
        state = telemetry(self.container)
        if not state["healthy"] or state["speed"] is None or state["speed"] > 0.01:
            raise ValueError("Robot readiness or stationary base could not be confirmed for reframing")
        end = float(head[1] + np.clip(pitch - head[1], -STEP, STEP))
        ramp = np.r_[np.linspace(head[1], end, self.valid_rows), np.full(self.horizon - self.valid_rows, end)]
        self.pending = (float(head[0]), pitch, review, image, 0, 0)
        self.log(event="scene_head_adjust", pitch_from=float(head[1]), pitch_to=end, review=review)
        return self._reply(request, arms, np.column_stack((np.full(self.horizon, head[0]), ramp)))

    def advance(self, request):
        """Hold until two distinct frames confirm the new viewpoint. None permits replanning."""
        head, arms, image = self._observe(request)
        yaw, pitch, review, previous, checks, settled = self.pending
        fresh = image != previous
        if abs(head[1] - pitch) <= TOLERANCE + 1e-6 and abs(head[0] - yaw) <= TOLERANCE:
            settled += int(fresh)
        else:
            settled = 0
        if settled >= 2:
            self.pending = None
            self.log(event="scene_head_verified", measured_pitch=float(head[1]), target_pitch=pitch, review=review)
            return None if review else self._move(request, head, arms, image)
        if checks >= 5:
            raise ValueError("Head motion or a fresh settled front image could not be confirmed")
        self.pending = (yaw, pitch, review, image, checks + 1, settled)
        return self._reply(request, arms)

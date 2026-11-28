"""Observation-driven pickup/placement sequencing for named rolls and cubes."""
from __future__ import annotations

import base64
import hashlib
import io
import os
import re
from dataclasses import dataclass

import numpy as np
from PIL import Image


ARMS = {"left": "follow1_pos", "right": "follow2_pos"}
COLOR = r"red|black|earth-yellow|light purple|yellow|purple|orange|green|blue"
TARGET = rf"((?:{COLOR}) (?:tape roll|cube))"
PLACEMENT = re.compile(
    rf"^(?:(?:put|place|stack) the {TARGET} (?:flat )?(?:into|inside|in|onto|on) "
    rf"|pick up the {TARGET} and (?:put it (?:into|inside|in|onto|on) |lay it flat below the rim of ))",
    re.IGNORECASE,
)
MIN_OPEN, CLOSE, CONTRACTION = 0.17, 0.10, 0.12
PROOF_LIFT = 0.025
PROOF_REQUESTS = 5
# Measured jaw opening (normalised by the API range 1.526). Real Demo1 2026-11-27, G gripper: a held tape roll stops
# the jaw at 0.085-0.095 raw (0.056-0.062), an empty closure reaches about 0 (-0.003..0.005 raw). AGENT_JAW_CHECK=1
# uses it on site: a held-width jaw confirms a lifted pickup without the wrist colour test, an empty one vetoes it
# (the wrist test confirmed an empty closure as the black roll in that run).
JAW_EMPTY = 0.012 / 1.526
JAW_HELD_MIN = 0.03 / 1.526


def target_of(command: str) -> str | None:
    match = PLACEMENT.match(command.strip())
    return next((part.lower() for part in match.groups() if part), None) if match else None


def supported_task(task: str) -> bool:
    text = task.lower()
    return ("tape roll" in text and "towel" not in text
            or "cube" in text and ("stack" in text or "pink plate" in text)
            or "方块" in task and ("堆" in task or "盘" in task))


@dataclass(frozen=True)
class VisualEvidence:
    source: str
    center: tuple[float, float]
    image_id: bytes


def _hsv_view(encoded, size):
    """Find the target colour in the central jaw area of a mounted wrist camera."""
    if not encoded:
        return None
    try:
        jpeg = (base64.b64decode(encoded.split(",")[-1], validate=True)
                if isinstance(encoded, str) else bytes(encoded))
        with Image.open(io.BytesIO(jpeg)) as frame:
            hsv = np.asarray(frame.convert("RGB").resize(size).convert("HSV"))
    except (TypeError, ValueError, OSError):
        return None
    return hsv, hashlib.blake2s(jpeg, digest_size=8).digest()


def _target_pixels(hsv, target):
    h, s, v = hsv.transpose(2, 0, 1)
    color = target.removesuffix(" tape roll").removesuffix(" cube")
    chromatic = (s >= 80) & (v >= 43)
    if color == "black":
        selected = (v < 84) & (v > 18) & (s < 105)
    elif color == "earth-yellow" or target == "yellow tape roll":
        selected = (h >= 15) & (h <= 45) & (s >= 23) & (s <= 165) & (v > 100)
    elif color == "red":
        selected = chromatic & ((h < 10) | (h >= 224))
    else:
        low, high = {"light purple": (175, 223), "purple": (175, 223), "orange": (10, 26),
                     "yellow": (27, 53), "green": (54, 94), "blue": (133, 178)}[color]
        selected = chromatic & (h >= low) & (h <= high)
    return selected


def wrist_evidence(encoded, target: str) -> VisualEvidence | None:
    view = _hsv_view(encoded, (120, 90))
    if view is None:
        return None
    hsv, image_id = view
    # The tips meet near the image centre below the optical axis. Exclude the
    # lower corners (finger bodies) and the upper portion (the distant scene).
    selected = _target_pixels(hsv[32:66, 34:86], target)
    ys, xs = np.nonzero(selected)
    if xs.size < 36 or xs.size > selected.size * 0.65 or np.ptp(xs) < 5 or np.ptp(ys) < 4:
        return None
    x, y = (34 + float(xs.mean())) / 120, (32 + float(ys.mean())) / 90
    if not (0.34 <= x <= 0.66 and 0.42 <= y <= 0.71):
        return None
    return VisualEvidence("wrist", (x, y), image_id)


def head_evidence(encoded, state, arm: str, target: str) -> VisualEvidence | None:
    height = np.asarray(state.get("head_height_m", []), dtype=float)
    tip = np.asarray(state.get(f"{arm}_head_tip", []), dtype=float)
    if height.shape != (72, 128) or tip.shape != (3,) or not np.isfinite(tip).all():
        return None
    u, v, z = tip
    if not (0 <= u < 1 and 0 <= v < 1):
        return None
    view = _hsv_view(encoded, (128, 72))
    if view is None:
        return None
    hsv, image_id = view
    xs = (np.arange(128) + 0.5) / 128 - u
    ys = (np.arange(72) + 0.5) / 72 - v
    near_jaws = (xs[None, :] / 0.075) ** 2 + (ys[:, None] / 0.12) ** 2 <= 1
    # A cube sitting on the plate and an upright ring on the bench can already
    # extend above the table. Require a higher surface and proximity to the jaws.
    above_table = 0.036 if target.endswith(" cube") else 0.102
    selected = near_jaws & (height >= above_table) & (np.abs(height - z) <= 0.035) & _target_pixels(hsv, target)
    rows, cols = np.nonzero(selected)
    if rows.size < 5 or rows.size > np.count_nonzero(near_jaws) * 0.60:
        return None
    return VisualEvidence("head_rgbd", (float(xs[cols].mean()), float(ys[rows].mean())), image_id)


def raised_tapes(encoded, state, candidates) -> set[str]:
    """Find visible roll colours above the height of one flat roll."""
    height = np.asarray(state.get("head_height_m", []), dtype=float)
    if height.shape != (72, 128):
        return set()
    view = _hsv_view(encoded, (128, 72))
    if view is None:
        return set()
    hsv, _ = view
    raised = (height >= 0.032) & (height <= 0.065)
    return {colour for colour in candidates if np.count_nonzero(raised & _target_pixels(hsv, f"{colour} tape roll")) >= 12}


@dataclass
class Contact:
    arm: str
    anchor: np.ndarray | None = None
    frames: int = 0
    missing: int = 0
    empty: int = 0
    evidence: VisualEvidence | None = None
    joints: np.ndarray | None = None
    gap_m: float | None = None
    jaw_held: int = 0


class GraspFeedback:
    """Keep the pickup instruction active until a wrist observation follows a lift."""

    def __init__(self, log, tape_rim: str = "", inline_pickup: bool = False, recover_release: bool = False):
        if tape_rim not in ("", "outer", "upper"):
            raise ValueError("The tape grip rim must be outer or upper")
        self.log = log
        self.tape_rim = tape_rim
        self.inline_pickup = inline_pickup
        self.recover_release = recover_release
        self.jaw_check = os.environ.get("AGENT_JAW_CHECK") == "1"
        # AGENT_PICKUP_REWORD=0 (on site): keep the whole placement command on every pickup retry instead of switching
        # to "pick up the X again" after two misses (real Demo1 runs 2, 6, 7: that wording kept closing empty).
        self.reword = os.environ.get("AGENT_PICKUP_REWORD", "1") != "0"
        self.reported_sensors = None
        self.reset()

    def reset(self, target: str | None = None):
        self.target = target
        self.carry = False
        self.retries = 0
        self.contact: Contact | None = None
        self.poses = {}
        self.joints = {}
        self.peak = dict.fromkeys(ARMS, 0.0)
        self.handoff_blocks = 0
        self.handoff_holds = 0
        self.release_count = 0

    def instruction_for(self, command: str, request: dict) -> str:
        target = target_of(command)
        if target != self.target:
            self.reset(target)
            if target:
                self.log(event="grasp_pick_phase", target=target, tape_rim=self.tape_rim or None,
                         inline_pickup=self.inline_pickup)
        if not target:
            return command
        match = PLACEMENT.match(command.strip())
        placement = re.sub(r"^pick up the .*? and (put|lay) it", lambda match: f"{match[1]} the {target}", command.strip(),
                           count=1, flags=re.IGNORECASE) if match.group(2) else command
        held_placement = re.sub(r"^((?:put|place|stack|lay) the) ", r"\1 held ", placement,
                                count=1, flags=re.IGNORECASE)
        if target.endswith(" cube"):
            held_placement = re.sub(r" (?:onto|on) the pink plate\.?$", " in the center of the pink plate",
                                    held_placement, flags=re.IGNORECASE)
        # The combined command can recover from an early empty closure by
        # itself. Keep it for the first retry and change the wording only if
        # the next attempt also fails.
        carry_instruction = command if self.inline_pickup and self.retries < 2 else held_placement

        state = request.get("state") or {}
        old_poses, self.poses = self.poses, {}
        old_joints, self.joints = self.joints, {}
        for arm, field in ARMS.items():
            pose = np.asarray(state.get(field, []), dtype=float).reshape(-1)
            if pose.size < 7 or not np.isfinite(pose[:7]).all():
                continue
            self.poses[arm] = pose[:7]
            joints = np.asarray(state.get(f"{arm}_arm_joints", []), dtype=float).reshape(-1)
            if joints.size == 6 and np.isfinite(joints).all():
                self.joints[arm] = joints
            opening = pose[6]
            self.peak[arm] = max(self.peak[arm], opening)
            old = old_poses.get(arm)
            if (not self.carry and self.contact is None and old is not None and self.peak[arm] >= MIN_OPEN
                    and old[6] > CLOSE >= opening and self.peak[arm] - opening >= CONTRACTION):
                self.contact = Contact(arm, old[:3].copy(), joints=old_joints.get(arm))
                self.log(event="grasp_closure", arm=arm, target=target, source="measured")

        sensors = (tuple(sorted(self.joints)), tuple(arm for arm in ARMS if f"{arm}_finger_gap_m" in state),
                   "head_height_m" in state)
        if any(sensors) and sensors != self.reported_sensors:
            self.reported_sensors = sensors
            self.log(event="grasp_sensors", arms=sensors[0], finger_gaps=sensors[1], head_rgbd=sensors[2])

        if self.carry:
            contact = self.contact
            if self.recover_release and contact is not None and contact.arm in self.poses:
                pose = self.poses[contact.arm]
                gaps = np.asarray(state.get(f"{contact.arm}_finger_gap_m", []), dtype=float).reshape(-1)
                gap = float(gaps[0]) if gaps.size == 1 and np.isfinite(gaps[0]) else None
                # An opened jaw or a closed jaw with no measured object no longer
                # supports a held-object command. Confirm on two robot samples.
                released = pose[6] >= MIN_OPEN or (gap is not None and gap <= 0.006 and pose[6] <= CLOSE)
                self.release_count = self.release_count + 1 if released else 0
                if self.release_count >= 2:
                    self.log(event="grasp_release", target=target, arm=contact.arm,
                             finger_gap_mm=None if gap is None else round(gap * 1000, 1))
                    poses, joints = self.poses, self.joints
                    self.reset(target)
                    self.poses, self.joints = poses, joints
                    return command
            self.handoff_blocks += 1
            return carry_instruction

        contact = self.contact
        if contact is not None and contact.arm in self.poses:
            pose = self.poses[contact.arm]
            if contact.anchor is None:
                contact.anchor = pose[:3].copy()
                contact.joints = self.joints.get(contact.arm)
            contact.frames += 1
            lifted = float(pose[2] - contact.anchor[2])
            gaps = np.asarray(state.get(f"{contact.arm}_finger_gap_m", []), dtype=float).reshape(-1)
            gap = float(gaps[0]) if gaps.size == 1 and np.isfinite(gaps[0]) and gaps[0] >= 0 else None
            low_gap, high_gap = (0.018, 0.040) if target.endswith(" cube") else (0.012, 0.112)
            valid_gap = gap is None or (low_gap <= gap <= high_gap and contact.gap_m is not None
                                         and abs(gap - contact.gap_m) <= 0.008)
            contact.gap_m = gap
            joints = self.joints.get(contact.arm)
            moved = None if contact.joints is None or joints is None else float(np.max(np.abs(joints - contact.joints)))
            views = request.get("views") or {}
            evidence = wrist_evidence(views.get(f"camera_{contact.arm}"), target)
            if evidence is None and gap is not None and valid_gap:
                evidence = head_evidence(views.get("camera_front"), state, contact.arm, target)
            last = contact.evidence
            new_view = evidence and last and evidence.source == last.source and evidence.image_id != last.image_id
            near = new_view and np.linalg.norm(np.subtract(evidence.center, last.center)) <= 0.12
            jaw_empty = self.jaw_check and pose[6] < JAW_EMPTY
            jaw_held = self.jaw_check and JAW_HELD_MIN <= pose[6] <= CLOSE
            contact.jaw_held = contact.jaw_held + 1 if jaw_held else 0
            proof = (near or contact.jaw_held >= 2) and not jaw_empty
            if proof and lifted >= PROOF_LIFT and pose[6] < MIN_OPEN and valid_gap and (moved is None or moved >= 0.01):
                self.carry = True
                self.log(event="grasp_confirmed", arm=contact.arm, target=target, lift_cm=round(100 * lifted, 1),
                         finger_gap_mm=None if gap is None else round(gap * 1000, 1),
                         max_joint_delta_rad=None if moved is None else round(moved, 3),
                         vision=evidence.source if near else "jaw", jaw=round(float(pose[6]) * 1.526, 4))
                return carry_instruction
            if near and jaw_empty and lifted >= PROOF_LIFT:
                self.log(event="grasp_jaw_veto", arm=contact.arm, target=target, jaw=round(float(pose[6]) * 1.526, 4))
            contact.missing = contact.missing + 1 if evidence is None else 0
            contact.evidence = evidence
            closed_empty = (gap is not None and gap <= 0.006 and pose[6] <= CLOSE) or jaw_empty
            contact.empty = contact.empty + 1 if closed_empty else 0
            if (contact.empty >= 2 or contact.frames >= PROOF_REQUESTS or (lifted >= PROOF_LIFT and contact.missing >= 2)
                    or (contact.frames >= 2 and pose[6] >= MIN_OPEN)):
                self.retries += 1
                reason = "fingers closed empty" if contact.empty >= 2 else "pickup not confirmed"
                self.log(event="grasp_retry", arm=contact.arm, target=target, observations=contact.frames,
                         lift_cm=round(100 * lifted, 1),
                         finger_gap_mm=None if gap is None else round(gap * 1000, 1), reason=reason)
                self.contact = None
                self.peak = {arm: self.poses[arm][6] if arm in self.poses else 0.0 for arm in ARMS}
        if self.inline_pickup and (self.retries < 2 or not self.reword):
            return command
        pickup = f"pick up the {target}"
        if self.tape_rim and target.endswith(" tape roll"):
            pickup += f" by its {self.tape_rim} rim"
        return pickup + " again" if self.retries else pickup

    def guard_sim_actions(self, actions: dict) -> dict:
        """Keep the executed simulator rows at the closure until the next observation."""
        if self.target is None or set(self.poses) != set(ARMS):
            return actions
        chunks = {arm: np.asarray(actions.get(field, [])) for arm, field in ARMS.items()}
        if any(chunk.shape != (32, 7) or not np.isfinite(chunk).all() for chunk in chunks.values()):
            return actions
        contact = self.contact
        if self.carry:
            if contact is None or self.handoff_blocks >= 3 or self.handoff_holds >= 2:
                return actions
            chunk, pose = chunks[contact.arm], self.poses[contact.arm]
            opening = float(np.max(chunk[:6, 6]))
            early_open = opening >= max(0.12, pose[6] + 0.08)
            reclose = chunk[-1, 6] <= opening - 0.06
            at_pickup = np.linalg.norm(chunk[0, :3] - pose[:3]) <= 0.025
            if not (early_open and reclose and at_pickup):
                return actions
            # Immediately reopening and reclosing at the pickup pose asks for
            # a new grasp. Keep the confirmed hold and request fresh actions.
            self.handoff_holds += 1
            self.log(event="grasp_handoff_hold", target=self.target, arm=contact.arm)
            limit = -1
        elif contact is None:
            closures = []
            for arm, chunk in chunks.items():
                grip = chunk[:, 6]
                peak = np.maximum.accumulate(np.r_[self.poses[arm][6], grip])[1:]
                found = np.flatnonzero((peak >= MIN_OPEN) & (grip <= CLOSE) & (peak - grip >= CONTRACTION))
                if found.size:
                    closures.append((int(found[0]), arm))
            if not closures:
                return actions
            row, arm = min(closures)
            self.contact = Contact(arm)
            self.log(event="grasp_closure", arm=arm, target=self.target, source="sim_action", row=row)
            # Include a few WALL-X squeeze rows, then hold that exact pose.
            limit = min(row + 2, 31)
        elif contact.anchor is not None:
            chunk = chunks[contact.arm]
            delta = chunk[:, :3] - contact.anchor
            beyond = (np.linalg.norm(delta[:, :2], axis=1) > 0.055) | (delta[:, 2] > 0.080) | (delta[:, 2] < -0.025)
            found = np.flatnonzero(beyond)
            if not found.size:
                return actions
            limit = int(found[0]) - 1
        else:
            return actions
        if limit >= 31:
            return actions
        self.log(event="grasp_guard", target=self.target, arm=self.contact.arm, last_row=limit)
        out = dict(actions)
        for arm, field in ARMS.items():
            chunk = chunks[arm].copy()
            chunk[limit + 1:] = chunk[limit] if limit >= 0 else self.poses[arm].astype(chunk.dtype, copy=False)
            out[field] = chunk
        return out

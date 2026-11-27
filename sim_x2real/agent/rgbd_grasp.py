"""Correct WALL-X's next squeeze using registered RGB-D and measured robot pose."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from grasp_feedback import ARMS, TARGET, _hsv_view, _target_pixels, target_of

PROPS = r"drink bottle|bottle|playing-card box|playing card box|card box|battery|tissue pack|pocket tissue|tissue"
CLOTH = r"(?:white |pink |large |cloth )?towel"
PICK_VERB = r"put|place|stand|pick up|lift|fold|grip|pinch|spread|unfold"
TIP_GAP = {"towel": (0.003, 0.048), "cube": (0.018, 0.037), "tape roll": (0.012, 0.112)}


def grasp_target(command: str, demo: str) -> str | None:
    text = command.strip().lower()
    if named := target_of(text):
        return named
    if match := re.match(rf"^(?:pick up|move|remove) the {TARGET}\b", text):
        return match[1]
    if match := re.match(rf"^(?:{PICK_VERB}) (?:both layers of )?the ({PROPS})\b", text):
        name = match[1]
        return ("drink bottle" if "bottle" in name else "card box" if "box" in name
                else "tissue" if "tissue" in name else name)
    if match := re.match(rf"^(?:{PICK_VERB}) (?:both layers of the |the )?(?:folded )?({CLOTH})\b", text):
        return match[1] if match[1] in ("white towel", "pink towel") else "towel"
    if demo == "d5" and text.startswith(("grip ", "with both arms, pinch ", "fold the held edge ")):
        match = re.search(rf"\b({CLOTH})\b", text)
        return match[1] if match else None
    if demo == "d4" and "lift the towel off" in text:
        return "towel"
    return None


def vector(values, size):
    out = np.asarray(values, dtype=float)
    return out if out.shape == (size,) and np.isfinite(out).all() else None


def rotation(quat):
    q = vector(quat, 4)
    if q is None or not 0.98 <= np.linalg.norm(q) <= 1.02:
        return None
    x, y, z, w = q / np.linalg.norm(q)
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + 2 * (w * cross + cross @ cross)


def rpy_rotation(rpy):
    x, y, z = rpy
    sx, sy, sz = np.sin(rpy)
    cx, cy, cz = np.cos(rpy)
    return np.array([[cy * cz, sx * sy * cz - cx * sz, cx * sy * cz + sx * sz],
                     [cy * sz, sx * sy * sz + cx * cz, cx * sy * sz - sx * cz],
                     [-sy, sx * cy, cx * cy]])


def inward_wrist_rotation(rpy, axis, angle):
    """Compose a small rotation about the measured roll axis in the command frame."""
    x, y, z = axis
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    matrix = (np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * (cross @ cross)) @ rpy_rotation(rpy)
    pitch = np.arcsin(np.clip(-matrix[2, 0], -1, 1))
    if abs(np.cos(pitch)) < 0.10:
        return None
    return np.array([np.arctan2(matrix[2, 1], matrix[2, 2]), pitch, np.arctan2(matrix[1, 0], matrix[0, 0])])


def project_depth(state):
    """Registered depth measures optical Z. The tabletop height is independently calibrated."""
    h = np.asarray(state.get("head_height_m", []), dtype=float)
    depth = np.asarray(state.get("head_depth_m", []), dtype=float)
    k = np.asarray(state.get("head_camera_intrinsics", []), dtype=float)
    pos = vector(state.get("head_camera_pos_w"), 3)
    rot = rotation(state.get("head_camera_quat_ros"))
    rows = vector(state.get("head_camera_sample_rows"), 72)
    cols = vector(state.get("head_camera_sample_cols"), 128)
    if (h.shape != (72, 128) or depth.shape != h.shape or k.shape != (3, 3)
            or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0
            or pos is None or rot is None or rows is None or cols is None):
        return None
    usable = np.isfinite(depth) & (depth > 0.05) & (depth < 3) & np.isfinite(h)
    z = np.where(usable, depth, 0)
    world = np.stack((z * ((cols - k[0, 2]) / k[0, 0])[None, :],
                      z * ((rows - k[1, 2]) / k[1, 1])[:, None], z), axis=-1) @ rot.T + pos
    return world, np.where(usable, h, np.nan)


def colour_mask(hsv, target):
    if target.endswith((" cube", " tape roll")):
        return _target_pixels(hsv, target)
    h, s, v = hsv.transpose(2, 0, 1)
    pale = (v > 115) & (s < 93)
    if target == "pink towel":
        return (v > 110) & (s >= 29) & (s < 155) & ((h <= 26) | (h > 235))
    if target.endswith("towel"):
        return pale & (s < 66) & ((h < 62) | (s < 25))
    if target == "battery":
        return (v < 99) | ((h >= 15) & (h <= 46) & (s > 75) & (v > 120))
    if target == "drink bottle":
        return pale
    if target == "tissue":
        return (h >= 130) & (h <= 188) & (s > 95) & (v > 60)
    return pale


def components(mask, points):
    """Four-connected image regions, kept separate even when they have the same colour."""
    pending = set(zip(*np.nonzero(mask)))
    while pending:
        start = pending.pop()
        component, todo = [start], [start]
        while todo:
            y, x = todo.pop()
            for pixel in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if pixel in pending and np.sum((points[pixel] - points[y, x]) ** 2) <= 0.045 ** 2:
                    pending.remove(pixel)
                    todo.append(pixel)
                    component.append(pixel)
        yield np.array(component).T


def locate(encoded, state, target, region=None):
    """Return observed contact candidates in m. No scene object state is read."""
    frame = _hsv_view(encoded, (128, 72))
    projection = project_depth(state)
    if frame is None or projection is None:
        return []
    world, height = projection
    cloth, cube, tape = target.endswith("towel"), target.endswith(" cube"), target.endswith(" tape roll")
    low, high = ((0.0005, 0.13) if cloth else (0.006, 0.094) if cube else
                 (0.006, 0.14) if tape else
                 {"drink bottle": (0.090, 0.161), "battery": (0.010, 0.041),
                  "card box": (0.040, 0.068), "tissue": (0.006, 0.034)}[target])
    mask = (height >= low) & (height <= high) & colour_mask(frame[0], target)
    if region is not None:
        box, (width, image_height) = region
        x1, y1, x2, y2 = box
        x = np.asarray(state["head_camera_sample_cols"])[None, :] * 1000 / width
        y = np.asarray(state["head_camera_sample_rows"])[:, None] * 1000 / image_height
        mask &= (x >= x1) & (x <= x2) & (y >= y1) & (y <= y2)
    results = []
    for ys, xs in components(mask, world):
        minimum_size = 75 if cloth else 25 if target == "drink bottle" else 4
        if len(ys) < minimum_size:
            continue
        pts = world[ys, xs]
        hs = height[ys, xs]
        bounds = np.quantile(pts[:, :2], (0.01, 0.99), axis=0) if cloth else (pts[:, :2].min(0), pts[:, :2].max(0))
        span = float(np.linalg.norm(np.subtract(bounds[1], bounds[0])))
        limits = ((0.090, 0.63) if cloth else (0.008, 0.062) if cube else
                  (0.022, 0.152) if tape else
                  {"drink bottle": (0.014, 0.117), "battery": (0.020, 0.086),
                   "tissue": (0.025, 0.109), "card box": (0.020, 0.112)}[target])
        if not limits[0] <= span <= limits[1]:
            continue
        if target == "drink bottle" and np.quantile(hs, 0.8) < 0.116:
            continue
        if target == "tissue" and np.quantile(hs, 0.8) < 0.016:
            continue
        if target == "battery":
            h, s, v = frame[0][ys, xs].T
            gold = (h >= 15) & (h <= 46) & (s > 75) & (v > 120)
            # The end cap plus a dark body disambiguate the battery from a
            # black marker, plate rim or camera shadow at a similar height.
            if (region is None and np.count_nonzero(gold) < 3
                    or region is not None and span < 0.030
                    or np.count_nonzero(v < 99) < 8 or np.quantile(hs, 0.8) < 0.024):
                continue
        if cloth:
            if max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1])) < 0.11:
                continue
            # Inset a few mm from the visible edge so the fingers can pinch the fabric.
            edge = np.zeros(mask.shape, dtype=bool)
            edge[ys, xs] = True
            padded = np.pad(edge, 1)
            inside = padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:]
            center = np.mean(pts, axis=0)
            pts = pts[~inside[ys, xs]]
            if len(pts):
                pts += (center - pts) * 0.035
                pts[:, 2] -= np.minimum(hs.max() * 0.04, 0.003)
        elif tape:
            elevated = hs >= np.quantile(hs, 0.72)
            pts = pts[elevated].copy()
            # Keep a contact on visible material, excluding the hole of an upright roll.
            pts[:, 2] -= min(float(np.median(hs[elevated])) * 0.23, 0.014)
        else:
            top = float(np.quantile(hs, 0.85))
            center = np.median(pts, axis=0)
            table_z = float(np.median(pts[:, 2] - hs))
            inset = {"drink bottle": 0.045, "battery": 0.010, "card box": 0.021, "tissue": 0.007}
            center[2] = table_z + max(0.004, top - (0.010 if cube else inset[target]))
            pts = center[None, :]
        if len(pts):
            results.append(pts)
    return results


def wrist_signature(encoded, target):
    frame = _hsv_view(encoded, (120, 90))
    if frame is None:
        return None
    pixels = colour_mask(frame[0][34:65, 42:78], target)
    ys, xs = np.nonzero(pixels)
    if not 15 <= xs.size <= pixels.size * 0.84 or np.ptp(xs) < 3 or np.ptp(ys) < 3:
        return frame[1], None
    return frame[1], np.array([xs.mean() / 36, ys.mean() / 31, xs.size / pixels.size])


def predicted_tip(pose, command, tip, ee, command_frame):
    relative = rpy_rotation(command[3:6]) @ rpy_rotation(pose[3:6]).T
    offset = relative @ (command_frame.T @ (tip - ee))
    return ee + command_frame @ (command[:3] - pose[:3] + offset)


def advance_tail_opening(rows, execute_rows, current, gap, tip, state):
    """Bring a sustained opening into the short prefix for a verified empty jaw."""
    if execute_rows < 2 or gap is None or not 0 <= gap <= 0.010 or current >= 0.17:
        return None
    prefix = rows[:execute_rows, 6]
    if np.max(prefix) >= 0.17:
        return None
    tail = rows[execute_rows:, 6]
    sustained = np.flatnonzero((tail[:-2] >= 0.22) & (tail[1:-1] >= 0.22) & (tail[2:] >= 0.22))
    if not sustained.size:
        return None
    projection = project_depth(state)
    if projection is None:
        return None
    world, height = projection
    table = world[..., 2] - height
    visible = table[np.isfinite(table)]
    if not visible.size or tip[2] - float(np.median(visible)) < 0.04:
        return None
    first = int(sustained[0])
    opening = min(0.32, float(np.max(tail[first:first + 3])))
    adjusted = rows.copy()
    adjusted[:execute_rows, 6] = np.maximum(prefix, np.linspace(current, opening, execute_rows))
    return adjusted, execute_rows + first


def locate_plate(encoded, state, command):
    match = re.search(r"\b(pink|red|blue|yellow) plate\b", command.lower())
    if not match:
        return None
    frame = _hsv_view(encoded, (128, 72))
    projection = project_depth(state)
    if frame is None or projection is None:
        return None
    h, s, v = frame[0].transpose(2, 0, 1)
    colour = match[1]
    mask = {
        "pink": (h <= 24) & (s >= 8) & (s <= 68),
        "red": (h >= 229) & (s >= 95),
        "blue": (h >= 123) & (h <= 147) & (s >= 28),
        "yellow": (h >= 28) & (h <= 53) & (s >= 95),
    }[colour]
    points, height = projection
    flat = (height >= 0.002) & (height <= 0.018) & (v > 123)
    plates = []
    for ys, xs in components(mask & flat, points):
        if len(ys) < 32:
            continue
        region = points[ys, xs]
        low, high = np.quantile(region[:, :2], (0.07, 0.93), axis=0)
        if not np.all((high - low >= 0.055) & (high - low <= 0.23)):
            continue
        plates.append((low, high, float(np.median(region[:, 2]))))
    return plates[0] if len(plates) == 1 else None


@dataclass
class Hand:
    progress: np.ndarray | None = None
    stalled: int = 0
    rejected: int = 0
    anchor: np.ndarray | None = None
    joints_at_grasp: np.ndarray | None = None
    measured_grip: float | None = None
    grip_gap: float | None = None
    wrist: np.ndarray | None = None
    image_id: bytes | None = None
    held: bool = False
    possible_hold: bool = False
    losses: int = 0
    collapsed_gap_samples: int = 0
    grasp_samples: int = 0
    early_opens: int = 0
    planned_open: bool = False
    lost: bool = False
    expected_tip: np.ndarray | None = None
    expected_ee: np.ndarray | None = None
    expected_rpy: np.ndarray | None = None
    gap_before_tail_open: float | None = None
    active_waypoint: np.ndarray | None = None
    active_close_gap: float | None = None
    last_open_row: np.ndarray | None = None
    head_check_joints: np.ndarray | None = None
    head_check_wrist: tuple | None = None
    missing_depth_blocks: int = 0
    wrist_unwind: bool = False


class RGBDGrasp:
    """The bounded wire correction is recalculated from the next robot observation."""

    def __init__(self, log, execute_rows: int, hold_over_plate: bool = False, block_stationary_close: bool = False,
                 measured_pregrasp: bool = False, ring_carry: bool = False, grounder=None,
                 advance_open_prefix: bool = False, active_align: bool = False, active_depth_fallback: bool = False,
                 wrist_recheck: bool = False, wrist_limit: bool = False):
        self.log = log
        self.execute_rows = execute_rows
        self.hold_over_plate = hold_over_plate
        self.block_stationary_close = block_stationary_close
        self.measured_pregrasp = measured_pregrasp
        self.ring_carry = ring_carry
        self.grounder = grounder
        self.advance_open_prefix = advance_open_prefix
        self.active_align = active_align
        self.active_depth_fallback = active_depth_fallback
        self.wrist_recheck = wrist_recheck
        self.wrist_limit = wrist_limit
        self.wrist_sensor_reported = set()
        self.active_arm = None
        self.active_contact = None
        self.active_candidate = None
        self.target = None
        self.hands = {}
        self.pending_log = set()

    def instruction_for(self, command, request, demo):
        target = grasp_target(command, demo)
        if target != self.target:
            # A retry instruction is returned to WALL-X only; the Agent still owns the task step.
            self.target = target
            self.hands = {arm: Hand() for arm in ARMS}
            self.active_arm = self.active_contact = self.active_candidate = None
            self.pending_log.clear()
            if target:
                self.log(event="rgbd_grasp_target", target=target, command=command)
        self.state = request.get("state") or {}
        self.views = request.get("views") or {}
        self.command = command
        if self.grounder is not None:
            self.grounder.update(target, self.views.get("camera_front"), self.state)
        if target is None:
            return command
        retry = False
        for arm in ARMS:
            pose = vector(self.state.get(ARMS[arm]), 7)
            tip = vector(self.state.get(f"{arm}_head_tip_w"), 3)
            if pose is None or tip is None:
                continue
            hand = self.hands[arm]
            self.observe(arm, hand, pose, tip)
            if hand.lost:
                retry = True
                self.hands[arm] = Hand()
        if retry and not target.endswith("towel"):
            return f"Regrasp the {target} before continuing. {command}"
        return command

    def observe(self, arm, hand, pose, tip):
        if hand.expected_tip is not None:
            err = tip - hand.expected_tip
            ee = vector(self.state.get(f"{arm}_head_ee_w"), 3)
            ee_error = None if ee is None else np.round(100 * (ee - hand.expected_ee), 1).tolist()
            rpy_error = (pose[3:6] - hand.expected_rpy + np.pi) % (2 * np.pi) - np.pi
            self.log(event="rgbd_approach_measured", target=self.target, arm=arm,
                     tracking_delta_cm=np.round(100 * err, 1).tolist(), ee_delta_cm=ee_error,
                     angle_delta_rad=np.round(rpy_error, 3).tolist())
            hand.expected_tip = None
        if hand.active_waypoint is not None:
            error = tip - hand.active_waypoint
            self.log(event="vlm_active_measured", target=self.target, arm=arm, tip_w=np.round(tip, 4).tolist(),
                     error_cm=round(100 * float(np.linalg.norm(error)), 2),
                     tip_minus_contact_cm=np.round(100 * error, 2).tolist())
            hand.active_waypoint = None
        gap = vector(self.state.get(f"{arm}_finger_gap_m"), 1)
        gap = None if gap is None else float(gap[0])
        if hand.gap_before_tail_open is not None:
            self.log(event="rgbd_prefix_open_measured", target=self.target, arm=arm,
                     before_mm=round(1000 * hand.gap_before_tail_open, 1),
                     after_mm=None if gap is None else round(1000 * gap, 1),
                     measured_open=round(float(pose[6]), 4))
            hand.gap_before_tail_open = None
        joints = vector(self.state.get(f"{arm}_arm_joints"), 6)
        if hand.active_close_gap is not None:
            before, hand.active_close_gap = hand.active_close_gap, None
            self.log(event="vlm_active_closed_observed", target=self.target, arm=arm,
                     gap_before_mm=round(1000 * before, 1), gap_after_mm=None if gap is None else round(1000 * gap, 1))
            if gap is not None and 0.015 <= gap <= 0.043 and before - gap >= 0.006 and pose[6] < 0.20:
                hand.anchor = tip.copy()
                hand.joints_at_grasp = joints
                hand.measured_grip = pose[6]
                return
        if hand.anchor is None:
            if (arm != self.active_arm and hand.measured_grip is not None
                    and hand.measured_grip > 0.20 and pose[6] < 0.18):
                hand.anchor = tip.copy()
                hand.joints_at_grasp = joints
            hand.measured_grip = pose[6]
            return
        wrist = wrist_signature(self.views.get(f"camera_{arm}"), self.target)
        fresh = bool(wrist and wrist[0] != hand.image_id)
        signature = wrist[1] if wrist else None
        moved = None if joints is None or hand.joints_at_grasp is None else float(np.max(np.abs(joints - hand.joints_at_grasp)))
        lift = float(tip[2] - hand.anchor[2])
        opened = pose[6] > 0.24 and hand.measured_grip is not None and pose[6] > hand.measured_grip + 0.05
        if pose[6] >= 0.24 and hand.planned_open:
            self.log(event="rgbd_commanded_release", target=self.target, arm=arm, lift_cm=round(lift * 100, 1),
                     previously_held=hand.held)
            self.hands[arm] = Hand(measured_grip=pose[6])
            return
        was_held = hand.held
        if not was_held:
            minimum, maximum = next((bounds for kind, bounds in TIP_GAP.items() if self.target.endswith(kind)),
                                    (0.010, 0.085))
            stable = (fresh and signature is not None and hand.wrist is not None
                      and np.linalg.norm(signature[:2] - hand.wrist[:2]) < 0.22)
            hand.possible_hold = (signature is not None and gap is not None and minimum <= gap <= maximum
                                  and lift >= 0.010 and moved is not None and moved >= 0.018 and pose[6] < 0.23)
            if stable and hand.possible_hold and lift >= 0.021:
                hand.held = True
                hand.grip_gap = gap
                self.log(event="rgbd_hold_confirmed", target=self.target, arm=arm, gap_mm=round(gap * 1000, 1),
                         lift_cm=round(lift * 100, 1), joints_rad=round(moved, 3))
            hand.grasp_samples += 1
            if (opened or hand.grasp_samples >= 14) and not hand.held:
                self.hands[arm] = Hand(measured_grip=pose[6])
                return
        elif self.ring_carry and self.target.endswith("tape roll"):
            collapsed = (gap is not None and gap < TIP_GAP["tape roll"][0]
                         and hand.grip_gap - gap >= 0.007 and pose[6] < 0.20 and not hand.planned_open)
            hand.collapsed_gap_samples = hand.collapsed_gap_samples + 1 if collapsed else 0
            if hand.collapsed_gap_samples >= 2:
                hand.lost = True
                self.log(event="rgbd_ring_gap_lost", target=self.target, arm=arm,
                         gap_mm=round(gap * 1000, 1), held_gap_mm=round(hand.grip_gap * 1000, 1),
                         wrist_visible=signature is not None)
                return
        if was_held and fresh:
            wrist_shift = (None if signature is None or hand.wrist is None
                           else float(np.linalg.norm(signature[:2] - hand.wrist[:2])))
            changed_jaws = gap is not None and abs(gap - hand.grip_gap) >= 0.007
            translating = moved is not None and moved >= 0.04
            wrist_lost = signature is None or wrist_shift is not None and wrist_shift > 0.27
            returned = (self.hold_over_plate and changed_jaws and translating and not hand.planned_open
                        and self.object_left_hand(tip, gap, hand))
            loss = returned or wrist_lost and (changed_jaws or translating or opened)
            hand.losses = hand.losses + 1 if loss else 0
            if hand.losses >= (2 if changed_jaws or opened else 3):
                hand.lost = True
                self.log(event="rgbd_hold_lost", target=self.target, arm=arm, jaw_opened=bool(opened),
                         gap_mm=None if gap is None else round(gap * 1000, 1),
                         held_gap_mm=round(hand.grip_gap * 1000, 1), joint_delta_rad=moved,
                         wrist_visible=bool(signature is not None), planned_open=hand.planned_open,
                         head_object_separated=bool(returned))
        if fresh:
            hand.image_id = wrist[0]
            if signature is not None and hand.losses == 0:
                hand.wrist = signature
        hand.measured_grip = pose[6]

    def object_left_hand(self, tip, gap, hand):
        """A table-level object can remain in the wrist image after leaving the fingers."""
        front = self.views.get("camera_front")
        plate = locate_plate(front, self.state, self.command)
        candidates = locate(front, self.state, self.target) if plate is not None else []
        if len(candidates) != 1 or len(candidates[0]) != 1:
            return False
        low, high, surface = plate
        point = candidates[0][0]
        away_from_plate = bool(np.any((point[:2] < low - 0.010) | (point[:2] > high + 0.010)))
        separated = np.linalg.norm(tip - point) > 0.036 or (
            tip[2] < surface + 0.024 and abs(gap - hand.grip_gap) > 0.012)
        return away_from_plate and point[2] < surface + 0.038 and separated

    def protect_carry(self, prefix, pose, tip, ee, ref, plate, hand, arm):
        """Keep a verified object above the table until it reaches the observed plate."""
        low, high, surface = plate
        planned = np.array([predicted_tip(pose, row, tip, ee, ref) for row in prefix])
        outside = np.any((planned[:, :2] < low + 0.005) | (planned[:, :2] > high - 0.005), axis=1)
        if not np.any(outside):
            return None
        clearance = float(np.clip(hand.anchor[2] + 0.036, surface + 0.038, surface + 0.070))
        difference = np.clip(clearance - planned[:, 2], 0, 0.030) * outside
        opens_outside = outside & (prefix[:, 6] >= max(0.24, pose[6] + 0.095))
        if np.max(difference) < 0.004 and not opens_outside.any():
            return None
        fixed = prefix.copy()
        fixed[:, :3] += difference[:, None] * ref[2]
        fixed[opens_outside, 6] = min(pose[6], 0.17)
        self.log(event="rgbd_transport_protected", target=self.target, arm=arm,
                 max_raise_cm=round(float(np.max(difference) * 100), 1), held_open_rows=int(opens_outside.sum()))
        return fixed

    def active_target(self, grounded, front):
        if not self.active_align or self.grounder is None or not self.target.endswith(" cube"):
            return None
        if self.active_arm is None:
            source = "deepseek_rgbd"
            if grounded is None and self.active_depth_fallback and self.grounder.checked:
                candidates = locate(front, self.state, self.target)
                previous = self.active_candidate
                self.active_candidate = candidates[0][0] if len(candidates) == 1 else None
                if (previous is not None and self.active_candidate is not None
                        and np.linalg.norm(self.active_candidate - previous) <= 0.010):
                    grounded = self.active_candidate
                    source = "rgbd_two_observations"
            if grounded is None:
                return None
            arms = []
            for arm in ARMS:
                tip = vector(self.state.get(f"{arm}_head_tip_w"), 3)
                if tip is not None and self.hands[arm].anchor is None:
                    arms.append((float(np.linalg.norm(tip - grounded)), arm))
            if not arms or min(arms)[0] > 0.28:
                return None
            self.active_arm = min(arms)[1]
            self.log(event="vlm_active_arm", target=self.target, arm=self.active_arm, source=source,
                     start_cm=round(100 * min(arms)[0], 2))
        if self.hands[self.active_arm].anchor is not None:
            return None
        if grounded is None and self.active_contact is not None:
            candidate = locate(front, self.state, self.target)
            if len(candidate) == 1 and np.linalg.norm(candidate[0][0] - self.active_contact) <= 0.016:
                grounded = candidate[0][0]
        if grounded is not None:
            self.active_contact = grounded
        return grounded

    def limit_wrist_orientation(self, fixed, pose, ref, hand, arm, horizontal, vertical):
        if not self.wrist_limit:
            return
        limits = vector(self.state.get(f"{arm}_wrist_limit_axis"), 5)
        joints = vector(self.state.get(f"{arm}_arm_joints"), 6)
        if limits is None or joints is None or not 0.95 <= np.linalg.norm(limits[2:]) <= 1.05:
            return
        low, high = limits[:2]
        if high - low < 0.22:
            return
        if arm not in self.wrist_sensor_reported:
            self.wrist_sensor_reported.add(arm)
            self.log(event="rgbd_wrist_limit_sensor", arm=arm, limits_rad=limits[:2].tolist(),
                     axis_world=np.round(limits[2:], 4).tolist())
        if horizontal > 0.055 or vertical <= 0.011:
            return
        joint = joints[5]
        margin = min(joint - low, high - joint)
        if margin <= 0.045:
            hand.wrist_unwind = True
        if not hand.wrist_unwind:
            return
        angle = float(np.clip(np.clip(joint, low + 0.10, high - 0.10) - joint, -0.10, 0.10))
        axis = ref.T @ (limits[2:] / np.linalg.norm(limits[2:]))
        rotations = [inward_wrist_rotation(pose[3:6], axis, share * angle)
                     for share in np.arange(1, len(fixed) + 1) / len(fixed)]
        if any(rpy is None for rpy in rotations):
            return
        fixed[:, 3:6] = rotations
        self.log(event="rgbd_wrist_limit_approach", target=self.target, arm=arm,
                 roll_joint_rad=round(float(joint), 4), margin_rad=round(float(margin), 4),
                 inward_rad=round(angle, 4), axis_world=np.round(limits[2:], 4).tolist())

    def correct_active_prefix(self, prefix, pose, tip, ee, ref, contact, hand, arm):
        """Adjust one measured approach, then require a new measured tip before closing."""
        fixed = prefix.copy()
        if contact is None:
            if self.wrist_recheck and self.recheck_wrist_hold(tip, hand, arm):
                fixed[:, :] = hand.last_open_row
                self.log(event="rgbd_wrist_joint_rechecked", target=self.target, arm=arm,
                         missing_blocks=hand.missing_depth_blocks)
                return fixed
            fixed[:, 6] = np.maximum(prefix[:, 6], pose[6])
            if np.any(fixed[:, 6] != prefix[:, 6]):
                self.log(event="vlm_active_wait_depth", target=self.target, arm=arm)
            return fixed
        gap = vector(self.state.get(f"{arm}_finger_gap_m"), 1)
        gap = None if gap is None else float(gap[0])
        distance = float(np.linalg.norm(contact - tip))
        requested_close = float(np.min(prefix[:, 6])) <= 0.13 and pose[6] - np.min(prefix[:, 6]) >= 0.045
        if distance <= 0.011 and gap is not None and gap >= 0.028 and requested_close:
            fixed[:, :6] = pose[:6]
            hand.active_close_gap = gap
            hand.last_open_row = None
            self.log(event="vlm_active_close", target=self.target, arm=arm, error_cm=round(100 * distance, 2),
                     gap_mm=round(1000 * gap, 1))
            return fixed
        waypoint = contact.copy()
        horizontal = float(np.linalg.norm(contact[:2] - tip[:2]))
        self.limit_wrist_orientation(fixed, pose, ref, hand, arm, horizontal, tip[2] - contact[2])
        if horizontal > 0.022:
            waypoint[2] = max(waypoint[2] + 0.030, tip[2] - 0.018)
        step = waypoint - tip
        step *= min(1.0, 0.030 / max(float(np.linalg.norm(step)), 1e-9))
        fractions = np.arange(1, len(prefix) + 1)[:, None] / len(prefix)
        raw_tips = np.array([predicted_tip(pose, row, tip, ee, ref) for row in fixed])
        correction = (tip + fractions * step - raw_tips) @ ref
        correction *= np.minimum(1, 0.060 / np.maximum(np.linalg.norm(correction, axis=1, keepdims=True), 1e-9))
        offsets = prefix[:, :3] + correction - pose[:3]
        limit = 0.004 * np.arange(1, len(prefix) + 1)[:, None]
        fixed[:, :3] = pose[:3] + offsets * np.minimum(
            1, limit / np.maximum(np.linalg.norm(offsets, axis=1, keepdims=True), 1e-9))
        fixed[:, 6] = np.maximum(prefix[:, 6], np.linspace(pose[6], max(0.32, pose[6]), len(prefix)))
        maximum = float(np.max(np.linalg.norm(fixed[:, :3] - prefix[:, :3], axis=1)))
        hand.active_waypoint = contact.copy()
        end = fixed[-1]
        if self.wrist_recheck:
            hand.last_open_row = end.copy()
            hand.head_check_wrist = wrist_signature(self.views.get(f"camera_{arm}"), self.target)
            hand.head_check_joints = vector(self.state.get(f"{arm}_arm_joints"), 6)
            hand.missing_depth_blocks = 0
        hand.expected_tip = predicted_tip(pose, end, tip, ee, ref)
        hand.expected_ee = ee + ref @ (end[:3] - pose[:3])
        hand.expected_rpy = end[3:6].copy()
        if maximum > 0.0002 or np.any(fixed[:, 6] != prefix[:, 6]):
            self.log(event="vlm_active_prefix", target=self.target, arm=arm, measured_cm=round(100 * distance, 2),
                     xyz_delta_cm=round(100 * maximum, 2), contact_w=np.round(contact, 4).tolist(),
                     tip_minus_contact_cm=np.round(100 * (tip - contact), 2).tolist(),
                     planned_tip_minus_contact_cm=np.round(100 * (hand.expected_tip - contact), 2).tolist(),
                     jaw_changed=bool(np.any(fixed[:, 6] != prefix[:, 6])),
                     prefix_rows=len(prefix))
        return fixed

    def recheck_wrist_hold(self, tip, hand, arm):
        hand.missing_depth_blocks += 1
        if (hand.missing_depth_blocks > 2 or hand.last_open_row is None or self.active_contact is None
                or np.linalg.norm(tip - self.active_contact) > 0.070
                or hand.head_check_wrist is None or hand.head_check_wrist[1] is None
                or hand.head_check_joints is None):
            return False
        current = wrist_signature(self.views.get(f"camera_{arm}"), self.target)
        joints = vector(self.state.get(f"{arm}_arm_joints"), 6)
        return (current is not None and current[0] != hand.head_check_wrist[0] and current[1] is not None
                and joints is not None and np.max(np.abs(joints - hand.head_check_joints)) <= 0.16
                and np.linalg.norm(current[1][:2] - hand.head_check_wrist[1][:2]) <= 0.18)

    def guard(self, actions):
        if self.target is None:
            return actions
        ref = rotation(self.state.get("head_command_quat_w"))
        if ref is None:
            return actions
        out = dict(actions)
        candidates = None
        guidance = None
        front = self.views.get("camera_front")
        if self.active_align and self.grounder is not None:
            grounded = self.grounder.point(front, self.state)
            active = self.active_target(grounded, front)
        else:
            grounded = active = None
        plate = (locate_plate(self.views.get("camera_front"), self.state, self.command)
                 if self.hold_over_plate and any(hand.held for hand in self.hands.values()) else None)
        cloth = self.target.endswith("towel")
        for arm, key in ARMS.items():
            rows = np.asarray(actions.get(key, []))
            pose = vector(self.state.get(key), 7)
            tip = vector(self.state.get(f"{arm}_head_tip_w"), 3)
            ee = vector(self.state.get(f"{arm}_head_ee_w"), 3)
            if (rows.ndim != 2 or rows.shape[1] != 7 or len(rows) < self.execute_rows
                    or not np.isfinite(rows).all() or pose is None or tip is None or ee is None):
                continue
            hand = self.hands[arm]
            prefix = rows[:self.execute_rows]
            if hand.anchor is not None:
                peak_opening = float(np.max(prefix[:, 6]))
                if (self.ring_carry and self.target.endswith("tape roll") and hand.held
                        and tip[2] - hand.anchor[2] >= 0.04 and pose[6] <= 0.05
                        and pose[6] + 0.035 <= peak_opening < 0.18):
                    # Small deliberate jaw movement can unload a pinched rim before it counts as release.
                    out[key] = rows.copy()
                    out[key][:self.execute_rows, 6] = np.minimum(prefix[:, 6], pose[6])
                    hand.planned_open = False
                    self.log(event="rgbd_ring_micro_open_blocked", target=self.target, arm=arm,
                             open_from=round(float(pose[6]), 4), open_to=round(peak_opening, 4))
                    continue
                if hand.held and plate is not None:
                    protected = self.protect_carry(prefix, pose, tip, ee, ref, plate, hand, arm)
                    if protected is not None:
                        out[key] = rows.copy()
                        out[key][:self.execute_rows] = protected
                        hand.planned_open = bool(np.max(protected[:, 6]) >= max(0.24, pose[6] + 0.095))
                        continue
                opening = peak_opening >= max(0.24, pose[6] + 0.095)
                hand.planned_open = opening
                if (opening and (hand.held or hand.possible_hold)
                        and np.linalg.norm(tip[:2] - hand.anchor[:2]) < 0.043 and hand.early_opens < 3):
                    out[key] = rows.copy()
                    out[key][:self.execute_rows, 6] = min(pose[6], 0.17)
                    hand.planned_open = False
                    hand.early_opens += 1
                    self.log(event="rgbd_early_open_blocked", target=self.target, arm=arm)
                continue
            if arm == self.active_arm:
                fixed = self.correct_active_prefix(prefix, pose, tip, ee, ref, active, hand, arm)
                if not np.array_equal(fixed, prefix):
                    out[key] = rows.copy()
                    out[key][:self.execute_rows] = fixed
                continue
            row = int(np.argmin(prefix[:, 6]))
            gap = (vector(self.state.get(f"{arm}_finger_gap_m"), 1)
                   if self.measured_pregrasp or self.advance_open_prefix else None)
            measured_open = (gap is not None and gap[0] >= 0.018
                             and pose[6] < 0.18 and prefix[row, 6] < 0.05)
            squeeze = (prefix[row, 6] <= 0.28 and pose[6] - prefix[row, 6] >= 0.045
                       and (pose[6] >= 0.18 or measured_open))
            future_open = np.flatnonzero(rows[:, 6] >= 0.22)
            late_open = (not (squeeze and measured_open) and pose[6] < 0.17
                         and len(future_open) > 0 and future_open[0] >= self.execute_rows)
            if late_open and self.advance_open_prefix and (self.target == "battery" or self.target.endswith(" cube")):
                measured_gap = None if gap is None else float(gap[0])
                advanced = advance_tail_opening(rows, self.execute_rows, pose[6], measured_gap, tip, self.state)
                if advanced is not None:
                    fixed, source_row = advanced
                    out[key] = fixed
                    hand.gap_before_tail_open = measured_gap
                    self.log(event="rgbd_prefix_open_advanced", target=self.target, arm=arm,
                             source_row=source_row, before=float(np.max(prefix[:, 6])),
                             after=float(np.max(fixed[:self.execute_rows, 6])), gap_mm=round(1000 * measured_gap, 1))
                    continue
            if not squeeze and not late_open:
                continue
            if late_open:
                row = int(future_open[0])
            else:
                near_closed = np.flatnonzero(prefix[:, 6] <= 0.16)
                if near_closed.size:
                    row = int(near_closed[0])
            command = rows[row]
            predicted = predicted_tip(pose, command, tip, ee, ref)
            if candidates is None:
                candidates = locate(front, self.state, self.target)
                point = grounded if self.active_align else (
                    None if self.grounder is None else self.grounder.point(front, self.state))
                if point is not None:
                    matches = [group for group in candidates if np.min(np.linalg.norm(group - point, axis=1)) <= 0.025]
                    if len(matches) == 1:
                        guidance = "vlm_confirmed" if len(candidates) == 1 else "vlm_disambiguated"
                        candidates = matches
                    elif not candidates:
                        candidates = [point[None, :]]
                        guidance = "vlm_fallback"
            if not candidates:
                if arm not in self.pending_log:
                    self.pending_log.add(arm)
                    self.log(event="rgbd_target_unavailable", target=self.target, arm=arm)
                continue
            self.pending_log.discard(arm)
            selected = sorted((float(np.min(np.linalg.norm(c - predicted, axis=1))), i)
                              for i, c in enumerate(candidates))
            error, index = selected[0]
            if len(selected) > 1 and selected[1][0] - error < 0.018:
                self.log(event="rgbd_target_ambiguous", target=self.target, arm=arm, regions=len(selected))
                continue
            contact = candidates[index][int(np.argmin(np.linalg.norm(candidates[index] - predicted, axis=1)))]
            residual = contact - predicted
            if late_open:
                # In synchronous short execution WALL-X may restart earlier than
                # its own planned opening. Carry over only that jaw intent.
                measured_error = float(np.linalg.norm(tip - contact))
                if error <= 0.105 and (error + 0.008 < measured_error or measured_error < 0.085):
                    fixed = rows.copy()
                    opening = min(float(np.max(rows[row:, 6])), 0.32 if cloth else 0.38)
                    fixed[:self.execute_rows, 6] = np.maximum(prefix[:, 6], np.linspace(pose[6], opening, self.execute_rows))
                    out[key] = fixed
                    self.log(event="rgbd_late_open_advanced", target=self.target, arm=arm, row=row,
                             guidance=guidance,
                             predicted_cm=round(error * 100, 1), measured_cm=round(measured_error * 100, 1))
                continue
            tolerance = 0.014 if cloth else 0.011 if self.target.endswith(" cube") else 0.017
            if error <= tolerance:
                measured_error = float(np.linalg.norm(tip - contact))
                if guidance and measured_error > tolerance:
                    out[key] = rows.copy()
                    out[key][:self.execute_rows, 6] = np.maximum(prefix[:, 6], max(0.24, pose[6]))
                    self.log(event="vlm_close_deferred", target=self.target, arm=arm, guidance=guidance,
                             predicted_cm=round(error * 100, 1), measured_cm=round(measured_error * 100, 1))
                    continue
                self.log(event="rgbd_squeeze_aligned", target=self.target, arm=arm, row=row,
                         predicted_delta_cm=np.round(-100 * residual, 1).tolist(),
                         measured_tip_error_cm=round(100 * measured_error, 1))
                continue
            if error > (0.115 if cloth else 0.125):
                translation = float(np.linalg.norm(command[:3] - pose[:3]))
                if self.measured_pregrasp:
                    # Preserve the planned approach, but hold an open command until contact is plausible.
                    out[key] = rows.copy()
                    out[key][:self.execute_rows, 6] = np.maximum(prefix[:, 6], max(0.18, pose[6]))
                    self.log(event="rgbd_pregrasp_close_held", target=self.target, arm=arm,
                             predicted_cm=round(100 * error, 1), translation_mm=round(1000 * translation, 1),
                             measured_gate=bool(measured_open), gap_mm=None if gap is None else round(1000 * gap[0], 1))
                elif self.block_stationary_close and translation < 0.007:
                    # A near-stationary wrist can still close far from the target.
                    # Preserve small position/orientation changes while withholding that closure.
                    out[key] = rows.copy()
                    out[key][:self.execute_rows, 6] = np.maximum(prefix[:, 6], pose[6])
                    self.log(event="rgbd_stationary_close_blocked", target=self.target, arm=arm,
                             predicted_cm=round(100 * error, 1), translation_mm=round(1000 * translation, 1))
                elif hand.rejected < 2 and translation >= 0.007:
                    hand.rejected += 1
                    out[key] = rows.copy()
                    out[key][:self.execute_rows] = pose
                    self.log(event="rgbd_air_close_blocked", target=self.target, arm=arm,
                             guidance=guidance,
                             predicted_delta_cm=np.round(-100 * residual, 1).tolist())
                continue
            hand.stalled = hand.stalled + 1 if hand.progress is not None and np.linalg.norm(tip - hand.progress) < 0.003 else 0
            hand.progress = tip.copy()
            if hand.stalled >= 3:
                self.log(event="rgbd_alignment_stalled", target=self.target, arm=arm,
                         predicted_delta_cm=np.round(-100 * residual, 1).tolist())
                continue
            adjust = ref.T @ residual
            fixed = rows.copy()
            fractions = np.linspace(0.4, 1.0, self.execute_rows)[:, None]
            wanted = prefix[:, :3] + fractions * adjust
            # Limit total translation relative to the measured EE, not just the correction.
            # Keep the jaws open until a fresh view confirms that the squeeze will land.
            delta = wanted - pose[:3]
            max_path = np.minimum(0.005 * np.arange(1, self.execute_rows + 1), 0.04)
            gain = np.minimum(1, max_path / np.maximum(np.linalg.norm(delta, axis=1), 1e-9))
            fixed[:self.execute_rows, :3] = pose[:3] + gain[:, None] * delta
            fixed[:self.execute_rows, 6] = np.maximum(prefix[:, 6], max(0.24, pose[6]))
            out[key] = fixed
            expected = predicted + ref @ (fixed[row, :3] - command[:3])
            last = fixed[self.execute_rows - 1]
            hand.expected_tip = predicted_tip(pose, last, tip, ee, ref)
            hand.expected_ee = ee + ref @ (last[:3] - pose[:3])
            hand.expected_rpy = last[3:6].copy()
            self.log(event="rgbd_pregrasp_adjusted", target=self.target, arm=arm, row=row,
                     guidance=guidance,
                     contact_w=np.round(contact, 4).tolist(), tip_w=np.round(tip, 4).tolist(),
                     predicted_delta_cm=np.round(-100 * residual, 1).tolist(),
                     residual_cm=round(100 * np.linalg.norm(expected - contact), 1))
        return actions if all(out[k] is actions[k] for k in actions) else out

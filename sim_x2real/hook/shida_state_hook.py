"""Privileged world-state export for the scripted mock WALLX (sim debugging only).

Loaded via MANAENV_DEPENDENCY_SITE_PACKAGES -> shida_state_hook.pth. Patches
ManaEnv's PolicySpaceImpl after it is imported (no official file is edited):
  * decode_response(..., env=...) remembers the live env;
  * get_actions(request) dumps robot/object poses to SHIDA_STATE_FILE right
    before each policy request, so the mock plans on fresh state.
Real WALLX never sees this file.
"""
from __future__ import annotations

import importlib.abc
import importlib.util
import json
import math
import os
import sys
import time

TARGET = "manaenv.policy.policy_implementation.policy_space"
CAMERA_TARGET = "manaenv.assets.robots.ex001"
STATE_FILE = os.environ.get("SHIDA_STATE_FILE", "/home/chase/LZX/shida/state/world.json")
GRASP_SENSORS = os.environ.get("SHIDA_GRASP_SENSORS", "0") == "1"
HEAD_DEPTH = os.environ.get("SHIDA_HEAD_DEPTH", "0") == "1"
TRACE_HEAD_DEPTH = os.environ.get("AGENT_HEAD_DEPTH_TRACE", "0") == "1"
WRIST_LIMIT_OBSERVATION = os.environ.get("AGENT_RGBD_WRIST_LIMIT", "0") == "1"
_ENV = {"env": None}


def _np(t):
    try:
        return t.detach().cpu().numpy().astype(float).round(5).tolist()
    except Exception:
        return None


def dump_world(env, tag: str) -> None:
    try:
        u = getattr(env, "unwrapped", env)
        scene = u.scene
        robot = scene["robot"]
        out = {"t": time.time(), "tag": tag,
               "step": int(getattr(u, "common_step_counter", -1)),
               "robot_root": {"pos": _np(robot.data.root_pos_w[0]), "quat_xyzw": _np(robot.data.root_quat_w[0])}}
        names = list(robot.body_names)
        for body in ("lift_link", "left_arm_gripper_base_link", "right_arm_gripper_base_link", "base_platform_link"):
            if body in names:
                i = names.index(body)
                out[body] = {"pos": _np(robot.data.body_pos_w[0, i]), "quat_xyzw": _np(robot.data.body_quat_w[0, i])}
        out["bodies"] = {n: _np(robot.data.body_pos_w[0, i]) for i, n in enumerate(names)}
        for key in ("_left_ee_ref", "_right_ee_ref"):
            ref = getattr(u, key, None)
            if isinstance(ref, tuple) and len(ref) == 2:
                out[key] = {"pos": _np(ref[0][0]), "quat_xyzw": _np(ref[1][0])}
        for fr in ("left_ee_frame", "right_ee_frame"):
            try:
                ee = scene[fr]
                out[fr] = {"pos": _np(ee.data.target_pos_w[0, 0]), "quat_xyzw": _np(ee.data.target_quat_w[0, 0])}
            except Exception:
                pass
        objs = {}
        for name, obj in getattr(scene, "rigid_objects", {}).items():
            objs[name] = {"pos": _np(obj.data.root_pos_w[0]), "quat_xyzw": _np(obj.data.root_quat_w[0])}
        out["objects"] = objs
        arts = {}
        for name, art in getattr(scene, "articulations", {}).items():
            if name != "robot":
                arts[name] = {"pos": _np(art.data.root_pos_w[0]), "quat_xyzw": _np(art.data.root_quat_w[0])}
        out["articulations"] = arts
        defs = {}
        for name, dobj in getattr(scene, "deformable_objects", {}).items():
            pos = dobj.data.nodal_pos_w
            pos = pos.torch if hasattr(pos, "torch") else pos
            defs[name] = {"nodes": _np(pos[0])}
        out["deformables"] = defs
        try:
            out["joints"] = dict(zip(robot.joint_names, _np(robot.data.joint_pos[0])))
        except Exception:
            pass
        os.makedirs(os.path.dirname(STATE_FILE), exist_ok=True)
        tmp = STATE_FILE + ".tmp"
        with open(tmp, "w") as f:
            json.dump(out, f)
        os.replace(tmp, STATE_FILE)
        return out
    except Exception as exc:  # never break the evaluation
        print(f"[shida_state_hook] dump failed: {exc!r}", flush=True)
        return None


def grasp_proprioception(world: dict) -> dict:
    """Add only robot observations, using the articulated finger transforms."""
    joints, bodies = world.get("joints", {}), world.get("bodies", {})
    state = {}
    for arm in ("left", "right"):
        a = bodies.get(f"{arm}_arm_gripper_left_tip_link")
        b = bodies.get(f"{arm}_arm_gripper_right_tip_link")
        if a is not None and b is not None:
            state[f"{arm}_finger_gap_m"] = [math.dist(a, b)]
        angles = [joints.get(f"{arm}_arm_joint{i}") for i in range(1, 7)]
        if all(angle is not None for angle in angles):
            state[f"{arm}_arm_joints"] = angles
    return state


def wrist_limits_observation(env):
    """Report each wrist-roll joint's limits and measured world rotation axis."""
    from manaenv.utils.tensor_utils import as_torch

    u = getattr(env, "unwrapped", env)
    robot = u.scene["robot"]
    jacobians = as_torch(robot.root_physx_view.get_jacobians())
    fixed = robot.is_fixed_base
    state = {}
    for arm in ("left", "right"):
        joint = robot.joint_names.index(f"{arm}_arm_joint6")
        body = robot.body_names.index(f"{arm}_arm_gripper_base_link")
        axis = _np(jacobians[0, body - int(fixed), 3:6, joint + (0 if fixed else 6)])
        bounds = _np(robot.data.soft_joint_pos_limits[0, joint])
        if axis is not None and bounds is not None:
            state[f"{arm}_wrist_limit_axis"] = bounds + axis
    return state


def _head_depth_observation(env, world: dict) -> dict:
    """Project the live head-camera depth and fingertip poses into one view."""
    import numpy as np
    from shida_cases import TZ

    data = getattr(env, "unwrapped", env).scene["head_camera"].data

    def array(value):
        return getattr(value, "torch", value)[0].detach().cpu().numpy()

    depth = array(data.output["distance_to_image_plane"]).squeeze()
    if depth.ndim != 2 or not depth.size:
        return {}
    pos, k = array(data.pos_w), array(data.intrinsic_matrices)
    quaternion = array(data.quat_w_ros)
    x, y, z, w = quaternion
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    rotation = np.eye(3) + 2 * w * cross + 2 * (cross @ cross)
    h, w = depth.shape
    rows = ((np.arange(72) + 0.5) * h / 72).astype(int)
    cols = ((np.arange(128) + 0.5) * w / 128).astype(int)
    samples = depth[np.ix_(rows, cols)]
    xs, ys = (cols - k[0, 2]) / k[0, 0], (rows - k[1, 2]) / k[1, 1]
    ray_z = rotation[2, 0] * xs[None, :] + rotation[2, 1] * ys[:, None] + rotation[2, 2]
    usable = np.isfinite(samples) & (samples > 0.05) & (samples < 3.0)
    if not np.any(usable):
        return {}
    height = np.where(usable, pos[2] - TZ + np.where(usable, samples, 0) * ray_z, np.nan)
    out = {"head_height_m": height.astype(np.float32)}
    if TRACE_HEAD_DEPTH:
        out.update(head_depth_m=samples, head_camera_pos_w=pos, head_camera_quat_ros=quaternion,
                   head_camera_intrinsics=k, head_camera_sample_rows=rows, head_camera_sample_cols=cols)
        lift = world.get("lift_link", {})
        if lift.get("quat_xyzw") is not None:
            out["head_command_quat_w"] = np.asarray(lift["quat_xyzw"])
    bodies = world.get("bodies", {})
    for arm in ("left", "right"):
        a = bodies.get(f"{arm}_arm_gripper_left_tip_link")
        b = bodies.get(f"{arm}_arm_gripper_right_tip_link")
        if a is not None and b is not None:
            tip = (np.asarray(a) + np.asarray(b)) / 2
            if TRACE_HEAD_DEPTH:
                out[f"{arm}_head_tip_w"] = tip
                ee = world.get(f"{arm}_ee_frame", {})
                if ee.get("pos") is not None:
                    out[f"{arm}_head_ee_w"] = np.asarray(ee["pos"])
            q = rotation.T @ (tip - pos)
            if q[2] > 0.05:
                u, v, _ = k @ (q / q[2])
                out[f"{arm}_head_tip"] = [u / w, v / h, tip[2] - TZ]
    return out


def _enable_head_depth(module):
    cls = module.EX001Embodiment
    init = cls.__init__

    def configure_depth(self, *args, **kwargs):
        init(self, *args, **kwargs)
        if self.camera_config is not None:
            camera = self.camera_config.head_camera
            camera.data_types = list(dict.fromkeys([*camera.data_types, "distance_to_image_plane"]))
            # The mount moves with the head. IsaacLab otherwise keeps the pose from initialization.
            camera.update_latest_camera_pose = True

    cls.__init__ = configure_depth


def _patch(module) -> None:
    cls = module.PolicySpaceImpl
    if getattr(cls, "_shida_patched", False):
        return
    orig_decode, orig_get = cls.decode_response, cls.get_actions

    def decode_response(self, *args, **kwargs):
        env = kwargs.get("env")
        if env is not None:
            _ENV["env"] = env
            dump_world(env, "post_decode")
        return orig_decode(self, *args, **kwargs)

    def get_actions(self, request):
        if os.environ.get("SHIDA_CASE", "").startswith("d5c"):
            import shida_case_runtime
            if shida_case_runtime.waiting_for_towels():
                request["obs"]["instruction"] = "conformance check"
                return orig_get(self, request)
        if _ENV["env"] is not None:
            world = dump_world(_ENV["env"], "pre_request")
            if world is not None and GRASP_SENSORS:
                try:
                    request["obs"]["state"].update(grasp_proprioception(world))
                    if WRIST_LIMIT_OBSERVATION:
                        request["obs"]["state"].update(wrist_limits_observation(_ENV["env"]))
                except Exception as exc:
                    print(f"[shida_state_hook] grasp observation failed: {exc!r}", flush=True)
            if world is not None and HEAD_DEPTH:
                try:
                    request["obs"]["state"].update(_head_depth_observation(_ENV["env"], world))
                except Exception as exc:
                    print(f"[shida_state_hook] head depth failed: {exc!r}", flush=True)
            if world is not None and os.environ.get("SHIDA_CASE"):
                try:
                    import shida_case_runtime
                    shida_case_runtime.on_request(_ENV["env"], world)
                except Exception as exc:   # never break the evaluation
                    print(f"[shida_state_hook] case runtime failed: {exc!r}", flush=True)
        return orig_get(self, request)

    cls.decode_response, cls.get_actions, cls._shida_patched = decode_response, get_actions, True
    print("[shida_state_hook] PolicySpaceImpl patched", flush=True)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != TARGET and not (HEAD_DEPTH and name == CAMERA_TARGET):
            return None
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(name)
        finally:
            sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            return spec
        loader = spec.loader
        orig_exec = loader.exec_module

        def exec_module(mod):
            orig_exec(mod)
            if name == TARGET:
                _patch(mod)
            else:
                _enable_head_depth(mod)

        loader.exec_module = exec_module
        return spec


if not any(isinstance(f, _Finder) for f in sys.meta_path):
    sys.meta_path.insert(0, _Finder())
    try:                       # a fresh sim process must never expose the previous run's world
        os.remove(STATE_FILE)
    except OSError:
        pass

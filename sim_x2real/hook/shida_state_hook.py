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
import os
import sys
import time

TARGET = "manaenv.policy.policy_implementation.policy_space"
STATE_FILE = os.environ.get("SHIDA_STATE_FILE", "/home/chase/LZX/shida/state/world.json")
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

    def get_actions(self, *args, **kwargs):
        if _ENV["env"] is not None:
            world = dump_world(_ENV["env"], "pre_request")
            if world is not None and os.environ.get("SHIDA_CASE"):
                try:
                    import shida_case_runtime
                    shida_case_runtime.on_request(_ENV["env"], world)
                except Exception as exc:   # never break the evaluation
                    print(f"[shida_state_hook] case runtime failed: {exc!r}", flush=True)
        return orig_get(self, *args, **kwargs)

    cls.decode_response, cls.get_actions, cls._shida_patched = decode_response, get_actions, True
    print("[shida_state_hook] PolicySpaceImpl patched", flush=True)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != TARGET:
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
            _patch(mod)

        loader.exec_module = exec_module
        return spec


if not any(isinstance(f, _Finder) for f in sys.meta_path):
    sys.meta_path.insert(0, _Finder())
    try:                       # a fresh sim process must never expose the previous run's world
        os.remove(STATE_FILE)
    except OSError:
        pass

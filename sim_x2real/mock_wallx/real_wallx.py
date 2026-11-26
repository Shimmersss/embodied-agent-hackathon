"""Bridge: X2Real native WALLX protocol (what the gateway / agent_proxy speak) <-> real WALLX public API.

Listens where mock_wallx.py would (ws://127.0.0.1:<port>, default 8003) and forwards every request to
wss://maas-api.x2robot.com/v1/vla/wallx (public_v2, embodiment quanta_x1_pro/gripper-g, sync mode).

Conversions (sim side is ManaEnv's ex001 whole-body wire):
  sim follow1_pos(left)/follow2_pos(right)[7] = xyz offset from the reset-home EE pose in lift_link frame
      + euler_xyz of (R * R_home^-1) + gripper 0 (closed) .. 1 (open)
  API state/actions = absolute gripper_base_link pose in the robot base frame (m, rad; rpy with
      R = Rz(yaw) Ry(pitch) Rx(roll) = scipy "xyz") + gripper 0 .. 1.526 (G gripper).
  Frame (WALLX_FRAME): "lift" (default) = lift_link frame, home EE ~(0.349, +-0.266, 0.181). The API's training
  workspace for ex_normal is x [-0.12, 0.90], y [-0.72, 0.72], z [-0.25, 0.85]; the floor-based "base" frame
  (home z 0.917) is flagged state_coordinate_origin_ood, so it is kept only for comparison.
Head, lift and base stay where they are (return_body all false); WALLX moves only the arms.
"Return both arms to the home position." is not sent to WALLX: the bridge moves both arms back to the reset
pose itself (speed-limited), like the real robot client's homing command.

Key: $WALLX_KEY_FILE (default /home/chase/LZX/shida/agent/.wallx_key). It is never logged.
Log: $WALLX_LOG (jsonl, one line per request).
WALLX_SIM_OFFSET_L / WALLX_SIM_OFFSET_R: optional x,y,z translation in metres for simulated API targets.
"""
from __future__ import annotations

import base64
import json
import os
import sys
import time
from uuid import uuid4

import msgpack
import msgpack_numpy
import numpy as np
from scipy.spatial.transform import Rotation as R
from websockets.exceptions import ConnectionClosed
from websockets.sync.client import connect
from websockets.sync.server import serve

URL = os.environ.get("WALLX_ENDPOINT", "wss://maas-api.x2robot.com/v1/vla/wallx")
KEY_FILE = os.environ.get("WALLX_KEY_FILE", "/home/chase/LZX/shida/agent/.wallx_key")
RECV_TIMEOUT_S = float(os.environ.get("WALLX_RECV_TIMEOUT_S", "90"))
EMBODIMENT = os.environ.get("WALLX_EMBODIMENT", "quanta_x1_pro/gripper-g")
GRIP_MAX = 4.6 if EMBODIMENT.endswith("gripper-h") else 1.526
LOG = os.environ.get("WALLX_LOG", "/home/chase/LZX/shida/state/wallx_log.jsonl")
H = 32
HOME = {"left": np.array([0.34902, 0.266, 0.181]), "right": np.array([0.34902, -0.266, 0.181])}  # lift frame
LIFT_X, LIFT_Z0 = -0.0389, 0.3585          # lift_link in base frame = (LIFT_X, 0, LIFT_Z0 + lift joint)
FRAME = os.environ.get("WALLX_FRAME", "lift")
HOME_INST = "Return both arms to the home position."
HOME_VMAX, HOME_WMAX, DT = 0.20, 1.2, 1.0 / 30.0
# Head and lift are commanded to a fixed pose, lift at 0.379 m. Head pitch 0.45 -> 0.24 rad (2026-11-25): the
# organiser's "head to zero" command is pitch 0.24 ("better not move the head"), and the sim head view at 0.24
# matches the organiser's first-person video (far table edge ~12 % from the top, curtain above, near edge out of
# view); at 0.45 the far edge was out of view and the grippers filled half the image.
HEAD_CMD = np.array([0.0, float(os.environ.get("SHIDA_HEAD_PITCH", "0.24"))])
LIFT_CMD = float(os.environ.get("SHIDA_LIFT", "0.379"))
# Rows the sim executes per chunk (policy execute_horizon). Below 32 the bridge uses training-time RTC: the next
# request carries the previous chunk (row 0 + the rows not executed yet) so the new chunk continues it smoothly.
# The sim pauses during inference, so no rows run meanwhile: inference_delay 1 and execution starts at row 0.
# On-site end-to-end test (agent/onsite_sim.sh): WALLX_ENDPOINT is our onsite harness instead of the WALLX API.
#   WALLX_IMG_FORMAT=b64 sends JPEG Base64 strings like the real robot client (the official harness requires them);
#   WALLX_ONSITE=1: the harness closing the session with code 1000 means "agent judged the task complete" ->
#   write SHIDA_AGENT_DONE_FILE (the sim ends the episode, as the operator would in WebUI) and never reconnect.
IMG_FMT = os.environ.get("WALLX_IMG_FORMAT", "bytes")
ONSITE = os.environ.get("WALLX_ONSITE", "") == "1"
ONSITE_SETTLE = ONSITE and os.environ.get("WALLX_ONSITE_SETTLE") == "1"
DONE_FILE = os.environ.get("SHIDA_AGENT_DONE_FILE", "")
SESSION = {"complete": False, "settle_chunks": 0, "settle_ready": 0}


class TaskComplete(Exception):
    pass


EXEC = int(os.environ.get("WALLX_EXEC", "32"))
USE_RTC = EXEC <= H - 2 and os.environ.get("WALLX_RTC", "1") != "0"
USE_HISTORY = os.environ.get("WALLX_USE_HISTORY") == "1"
RTC = {"inst": None, "prev": None}
ARMS = (("left", "follow1_pos", "left_ee"), ("right", "follow2_pos", "right_ee"))
SIM_TARGET_OFFSETS = {}
for arm, env_name in (("left", "WALLX_SIM_OFFSET_L"), ("right", "WALLX_SIM_OFFSET_R")):
    value = os.environ.get(env_name)
    if value:
        translation = np.asarray(value.split(","), dtype=float)
        if translation.shape != (3,) or not np.isfinite(translation).all():
            raise ValueError(f"{env_name} must contain three finite x,y,z values in metres")
        SIM_TARGET_OFFSETS[arm] = translation


def log(**kw):
    kw["t"] = round(time.time(), 3)
    try:
        with open(LOG, "a") as f:
            f.write(json.dumps(kw) + "\n")
    except OSError:
        pass


def offset(lift: float) -> np.ndarray:
    return np.array([LIFT_X, 0.0, LIFT_Z0 + lift]) if FRAME == "base" else np.zeros(3)


def sim_to_api(row: np.ndarray, arm: str, lift: float) -> dict:
    row = np.asarray(row, float).reshape(-1)
    pos = offset(lift) + HOME[arm] + row[0:3]
    rpy = R.from_euler("xyz", row[3:6]).as_euler("xyz")       # home rotation is identity
    return {"position": pos.tolist(), "rotation_rpy": rpy.tolist(), "gripper": float(np.clip(row[6], 0, 1) * GRIP_MAX)}


def api_to_sim(block: dict, arm: str, lift: float) -> np.ndarray:
    p = np.asarray(block["position"], float).reshape(-1, 3)
    rpy = np.asarray(block["rotation_rpy"], float).reshape(-1, 3)
    g = np.asarray(block["gripper"], float).reshape(-1)
    n = min(len(p), len(rpy), len(g))
    out = np.zeros((n, 7), np.float32)
    pos = p[:n] - offset(lift) - HOME[arm]
    if arm in SIM_TARGET_OFFSETS:
        pos += SIM_TARGET_OFFSETS[arm]
    out[:, 0:3] = pos
    out[:, 3:6] = R.from_euler("xyz", rpy[:n]).as_euler("xyz")
    out[:, 6] = np.clip(g[:n] / GRIP_MAX, 0.0, 1.0)
    return out


def _jpeg(v):
    if isinstance(v, (bytes, bytearray)):
        b = bytes(v)
    else:
        s = str(v)
        if s.startswith("data:"):
            s = s.split(",", 1)[1]
        b = base64.b64decode(s)
    return base64.b64encode(b).decode("ascii") if IMG_FMT == "b64" else b


class Api:
    def __init__(self):
        self.ws = None
        self.key = open(KEY_FILE).read().strip()

    def _connect(self):
        self.close()
        self.ws = connect(URL, additional_headers={"Authorization": "Bearer " + self.key}, max_size=None,
                          open_timeout=30, compression=None, ping_interval=None)
        meta = msgpack.unpackb(self.ws.recv(timeout=30), raw=False, object_hook=msgpack_numpy.decode)
        log(event="api_connect", model=meta.get("model"), version=meta.get("model_version"))

    def infer(self, payload):
        last = None
        for attempt in range(4):
            try:
                if self.ws is None:
                    self._connect()
                self.ws.send(msgpack.packb(payload, use_bin_type=True, default=msgpack_numpy.encode))
                return msgpack.unpackb(self.ws.recv(timeout=RECV_TIMEOUT_S), raw=False, object_hook=msgpack_numpy.decode)
            except ConnectionClosed as exc:
                if ONSITE and exc.rcvd is not None and exc.rcvd.code == 1000:
                    self.ws = None
                    raise TaskComplete(exc.rcvd.reason)
                last = exc
                log(event="api_retry", attempt=attempt, err=f"{type(exc).__name__}: {str(exc)[:160]}")
                self.close()
                time.sleep(2 + 3 * attempt)
            except Exception as exc:     # 502 / timeouts: reconnect and retry
                last = exc
                log(event="api_retry", attempt=attempt, err=f"{type(exc).__name__}: {str(exc)[:160]}")
                self.close()
                time.sleep(2 + 3 * attempt)
        raise RuntimeError(f"WALLX API failed: {last}")

    def close(self):
        if self.ws is not None:
            try:
                self.ws.close()
            except Exception:
                pass
            self.ws = None


API = None


def hold(state, lift, head):
    """Keep every arm where it is now (used for the conformance check and when the API is unreachable)."""
    resp = {}
    for arm, field, _ in ARMS:
        row = np.asarray(state.get(field, np.r_[np.zeros(6), 1.0]), np.float32).reshape(-1)[:7]
        resp[field] = np.tile(row, (H, 1))
    resp.update(velocity_decomposed_odom=np.zeros((H, 3), np.float32), lift=np.full((H, 1), LIFT_CMD, np.float32),
                head_pos=np.tile(HEAD_CMD.astype(np.float32), (H, 1)))
    return resp


def go_home(state, lift, head):
    """Speed-limited straight move of both arms back to the reset pose (sim offsets -> 0); gripper kept."""
    out = hold(state, lift, head)
    for arm, field, _ in ARMS:
        s = np.asarray(state[field], float).reshape(-1)[:7]
        dist = float(np.linalg.norm(s[:3]))
        rot = R.from_euler("xyz", s[3:6])
        ang = rot.magnitude()
        frac = min(1.0, HOME_VMAX * H * DT / max(dist, 1e-9), HOME_WMAX * H * DT / max(ang, 1e-9))
        for i in range(H):
            k = frac * (i + 1) / H
            out[field][i, 0:3] = s[:3] * (1 - k)
            out[field][i, 3:6] = R.from_rotvec(rot.as_rotvec() * (1 - k)).as_euler("xyz")
            out[field][i, 6] = s[6]
    return out


PROBE_DIR = os.environ.get("WALLX_PROBE_DIR", "")      # view probe: save the camera images, hold still, no API call
PROBE = {"n": 0}


def handle(req, history_session=None):
    state = req.get("state") or {}
    lift = float(np.asarray(state.get("lift", [0.379]), float).reshape(-1)[0])
    head = np.asarray(state.get("head_pos", [0.0, 0.45]), float).reshape(-1)[:2]
    inst = (req.get("instruction") or "").strip()
    if PROBE_DIR:
        # 2026-11-25: compare the sim's head view at the home pose with the organiser's real first-person video
        PROBE["n"] += 1
        os.makedirs(PROBE_DIR, exist_ok=True)
        for k, v in (req.get("views") or {}).items():          # the gateway already sends JPEG (bytes or Base64)
            s_ = str(v) if not isinstance(v, (bytes, bytearray)) else None
            data = bytes(v) if s_ is None else base64.b64decode(s_.split(",", 1)[-1])
            with open(os.path.join(PROBE_DIR, f"{PROBE['n']:02d}_{k}.jpg"), "wb") as fh:
                fh.write(data)
        log(event="probe", n=PROBE["n"], head=head.tolist(), lift=lift,
            ee={f: np.asarray(state.get(f, [0] * 7), float).round(4).tolist() for f in ("follow1_pos", "follow2_pos")})
        return hold(state, lift, head)
    if SESSION["complete"]:                      # the onsite agent ended the session: hold until the sim stops
        return hold(state, lift, head)
    if ONSITE_SETTLE and SESSION["settle_chunks"] < 16 and SESSION["settle_ready"] < 2:
        # The simulator starts with its head pitched up. The field client is
        # already positioned before the first observation is sent.
        ready = float(np.max(np.abs(head - HEAD_CMD))) < 0.02 and abs(lift - LIFT_CMD) < 0.01
        SESSION["settle_ready"] = SESSION["settle_ready"] + 1 if ready else 0
        SESSION["settle_chunks"] += 1
        log(event="onsite_settle", chunk=SESSION["settle_chunks"], head_rad=head.tolist(), lift_m=lift, ready=ready)
        if SESSION["settle_ready"] < 2:
            return hold(state, lift, head)
    if not inst or inst == "conformance check":
        RTC["prev"] = None
        return hold(state, lift, head)
    if inst.split(":", 1)[-1].strip() == HOME_INST:     # also "Try again: Return both arms ..."
        RTC["prev"] = None
        return go_home(state, lift, head)
    views = req.get("views") or {}
    payload = {
        "embodiment": EMBODIMENT, "normalization": "provided", "instruction": inst,
        "observation": {
            "images": {"front": _jpeg(views["camera_front"]), "left_wrist": _jpeg(views["camera_left"]),
                       "right_wrist": _jpeg(views["camera_right"])},
            "state": {api: sim_to_api(state[field], arm, lift) for arm, field, api in ARMS},
        },
        "return_body": {"car_pose": False, "head_pose": False, "lift": False},
    }
    if ONSITE:
        joints = {f"follow{i}_joints": np.asarray(state[f"{arm}_arm_joints"], float).tolist()
                  for i, (arm, _, _) in enumerate(ARMS, 1) if f"{arm}_arm_joints" in state}
        if joints:
            payload["observation"]["extra_state"] = joints
    if history_session is not None:
        payload.update(use_history=True, session_id=history_session)
    rtc = bool(USE_RTC and RTC["prev"] is not None and RTC["inst"] == inst)
    if rtc:
        payload.update(use_rtc=True, inference_delay=1, prev_action_chunk={
            arm: {k: [v[0]] + list(v[EXEC:]) for k, v in blk.items()} for arm, blk in RTC["prev"].items()})
    t0 = time.time()
    try:
        resp = API.infer(payload)
    except TaskComplete as done:
        SESSION["complete"] = True
        log(event="onsite_complete", reason=str(done))
        if DONE_FILE:
            with open(DONE_FILE, "w") as fh:
                fh.write(json.dumps({"complete": True, "via": "onsite harness", "t": time.time()}))
        return hold(state, lift, head)
    except Exception as exc:
        log(event="api_down", instruction=inst, err=str(exc)[:200])
        return hold(state, lift, head)
    ms = round((time.time() - t0) * 1000)
    if not isinstance(resp, dict) or "error" in resp:
        RTC["prev"] = None
        log(event="api_error", instruction=inst, ms=ms, error=(resp or {}).get("error") if isinstance(resp, dict) else str(resp)[:200])
        return hold(state, lift, head)
    RTC["inst"] = inst
    RTC["prev"] = {api: {k: np.asarray(resp["actions"][api][k], float).tolist()
                         for k in ("position", "rotation_rpy", "gripper")} for _, _, api in ARMS}
    out = hold(state, lift, head)
    summary = {}
    for arm, field, api in ARMS:
        rows = api_to_sim(resp["actions"][api], arm, lift)
        chunk = np.repeat(rows[-1:], H, axis=0)
        chunk[:min(H, len(rows))] = rows[:H]
        out[field] = chunk
        s = np.asarray(state[field], float).reshape(-1)
        summary[arm] = {"state": np.round(s, 3).tolist(), "first": np.round(chunk[0], 3).tolist(),
                        "last": np.round(chunk[-1], 3).tolist(),
                        "travel_cm": round(float(np.linalg.norm(chunk[-1, :3] - s[:3])) * 100, 1)}
        if os.environ.get("WALLX_TRACE_EXEC") == "1" or os.environ.get("AGENT_HEAD_DEPTH_TRACE") == "1":
            prefix = chunk[:EXEC]
            opened = np.flatnonzero(chunk[:, 6] >= 0.17)
            summary[arm].update(executed_last=np.round(prefix[-1], 4).tolist(),
                                executed_open_max=round(float(np.max(prefix[:, 6])), 4),
                                first_open_row=int(opened[0]) if opened.size else None)
    if os.environ.get("WALLX_LOG_IMGHASH"):     # speed test: detect stale camera frames (same bytes twice)
        import hashlib
        summary["img"] = {k: hashlib.md5(str(v).encode() if isinstance(v, str) else v).hexdigest()[:8]
                          for k, v in payload["observation"]["images"].items()}
    log(event="chunk", instruction=inst, ms=ms, rtc=rtc, rtc_info=resp.get("rtc"), valid_rows=resp.get("valid_rows"),
        history=resp.get("history") if history_session is not None else None,
        warnings=resp.get("input_warnings") or None, grip_check=resp.get("grip_check"), **summary)
    return out


def handler(ws):
    history_session = uuid4().hex if USE_HISTORY else None
    ws.send(msgpack.packb({"server": "real_wallx_bridge", "action_horizon": H}))
    for raw in ws:
        req = msgpack.unpackb(raw, object_hook=msgpack_numpy.decode)
        ws.send(msgpack.packb(handle(req, history_session), default=msgpack_numpy.encode))


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8003
    API = Api()
    log(event="bridge_start", port=port, embodiment=EMBODIMENT, frame=FRAME, exec_rows=EXEC, rtc=USE_RTC,
        recv_timeout_s=RECV_TIMEOUT_S, use_history=USE_HISTORY,
        sim_target_offsets_m={arm: xyz.tolist() for arm, xyz in SIM_TARGET_OFFSETS.items()})
    with serve(handler, "127.0.0.1", port, max_size=None, compression=None) as s:
        s.serve_forever()

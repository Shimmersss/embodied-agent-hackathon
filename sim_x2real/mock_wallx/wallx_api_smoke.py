"""One-shot check of the real WALLX public API (handshake + one inference).

Key is read from $WALLX_KEY_FILE (default shida/agent/.wallx_key) and never printed.
Usage: python wallx_api_smoke.py front.jpg left.jpg right.jpg ["instruction"]
"""
import os
import sys
import time

import msgpack
import msgpack_numpy
import numpy as np
from websockets.sync.client import connect

URL = os.environ.get("WALLX_ENDPOINT", "wss://maas-api.x2robot.com/v1/vla/wallx")
KEY = open(os.environ.get("WALLX_KEY_FILE", "/home/chase/LZX/shida/agent/.wallx_key")).read().strip()


def main():
    f, l, r = (open(p, "rb").read() for p in sys.argv[1:4])
    inst = sys.argv[4] if len(sys.argv) > 4 else "pick up the red tape"
    payload = {
        "embodiment": "quanta_x1_pro/gripper-g", "normalization": "provided", "instruction": inst,
        "observation": {
            "images": {"front": f, "left_wrist": l, "right_wrist": r},
            "state": {"left_ee": {"position": [0.310, 0.266, 0.917], "rotation_rpy": [0.0, 0.0, 0.0], "gripper": 0.0},
                      "right_ee": {"position": [0.310, -0.266, 0.917], "rotation_rpy": [0.0, 0.0, 0.0], "gripper": 0.0}},
        },
        "return_body": {"car_pose": False, "head_pose": False, "lift": False},
    }
    t0 = time.time()
    with connect(URL, additional_headers={"Authorization": "Bearer " + KEY}, max_size=None, open_timeout=30, compression=None) as ws:
        meta = msgpack.unpackb(ws.recv(timeout=30), raw=False, object_hook=msgpack_numpy.decode)
        print("handshake", {k: v for k, v in meta.items() if not isinstance(v, (bytes, bytearray))}, round(time.time() - t0, 2), "s")
        for i in range(2):
            t1 = time.time()
            ws.send(msgpack.packb(payload, use_bin_type=True, default=msgpack_numpy.encode))
            resp = msgpack.unpackb(ws.recv(timeout=120), raw=False, object_hook=msgpack_numpy.decode)
            print(f"infer {i}", round(time.time() - t1, 2), "s")
            if "error" in resp:
                print("error", resp["error"])
                return
            print("keys", list(resp), list(resp["actions"]))
            for arm in ("left_ee", "right_ee"):
                a = resp["actions"][arm]
                p, rpy, g = (np.asarray(a[k], float) for k in ("position", "rotation_rpy", "gripper"))
                print(arm, "shape", p.shape, rpy.shape, g.shape)
                for j in (0, 5, 15, 31):
                    print(f"  [{j}] pos {np.round(p[j], 3)} rpy {np.round(rpy[j], 3)} g {g[j]:.3f}")


if __name__ == "__main__":
    main()

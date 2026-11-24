"""Pretend to be the robot client: send a few public_v2 observations to a running harness and summarise the replies.

usage: python smoke_client.py ws://127.0.0.1:8001 front.jpg left.jpg right.jpg ["task text"] [n_requests]
The arm state is a fixed plausible pose; this checks the wiring (auth, protocol, agent thread), not the task.
"""
import base64
import sys
import time

import msgpack
import msgpack_numpy
import numpy as np
from websockets.sync.client import connect

msgpack_numpy.patch()


def main():
    url, f, l, r = sys.argv[1:5]
    goal = sys.argv[5] if len(sys.argv) > 5 else "Put the tape roll into the brown box."
    n = int(sys.argv[6]) if len(sys.argv) > 6 else 4
    img = {k: base64.b64encode(open(p, "rb").read()).decode() for k, p in (("front", f), ("left_wrist", l), ("right_wrist", r))}
    obs = {"embodiment": "quanta_x1_pro/gripper-g", "normalization": "provided", "instruction": goal,
           "observation": {"images": img,
                           "state": {"left_ee": {"position": [0.349, 0.266, 0.181], "rotation_rpy": [0.0, 0.0, 0.0], "gripper": 0.0},
                                     "right_ee": {"position": [0.349, -0.266, 0.181], "rotation_rpy": [0.0, 0.0, 0.0], "gripper": 0.0}}}}
    with connect(url, max_size=None, compression=None, open_timeout=30) as ws:
        meta = msgpack.unpackb(ws.recv(timeout=60), raw=False)
        print("metadata keys:", sorted(meta)[:6])
        for i in range(n):
            t0 = time.time()
            ws.send(msgpack.packb(obs, use_bin_type=True))
            rep = msgpack.unpackb(ws.recv(timeout=90), raw=False)
            if "error" in rep:
                print(i, "error", rep["error"])
                continue
            p = np.asarray(rep["actions"]["right_ee"]["position"])
            print(i, f"{time.time() - t0:.2f}s", "rows", p.shape, "right first", np.round(p[0], 3), "last", np.round(p[-1], 3))


if __name__ == "__main__":
    main()

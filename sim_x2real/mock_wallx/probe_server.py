"""Probe: a native-WallX-compatible websocket server that logs requests and returns zero actions."""
import json, sys, time
import msgpack, msgpack_numpy, numpy as np
from websockets.sync.server import serve

H = 32
LOG = sys.argv[1] if len(sys.argv) > 1 else "probe_requests.jsonl"

def describe(v):
    a = np.asarray(v)
    return {"shape": list(a.shape), "dtype": str(a.dtype), "value": a.round(4).tolist() if a.size <= 16 else None}

def handler(ws):
    ws.send(msgpack.packb({"server": "mock_wallx_probe", "action_horizon": H}))
    n = 0
    for raw in ws:
        req = msgpack.unpackb(raw, object_hook=msgpack_numpy.decode)
        rec = {"n": n, "t": time.time(), "keys": sorted(req),
               "state": {k: describe(v) for k, v in (req.get("state") or {}).items()},
               "views": {k: len(v) for k, v in (req.get("views") or {}).items()},
               "instruction": req.get("instruction")}
        with open(LOG, "a") as f:
            f.write(json.dumps(rec) + "\n")
        z = lambda w: np.zeros((H, w), np.float32)
        resp = {"follow1_pos": z(7), "follow2_pos": z(7), "velocity_decomposed_odom": z(3),
                "lift": np.tile(np.asarray(req["state"].get("lift", [0.0]), np.float32).reshape(1, -1), (H, 1)),
                "head_pos": np.tile(np.asarray(req["state"].get("head_pos", [0.0, 0.0]), np.float32).reshape(1, -1), (H, 1))}
        ws.send(msgpack.packb(resp, default=msgpack_numpy.encode))
        n += 1

with serve(handler, "127.0.0.1", 8002, max_size=None, compression=None) as s:
    s.serve_forever()

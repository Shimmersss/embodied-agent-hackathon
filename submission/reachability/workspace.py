"""Tabletop workspace maps: minimum achievable approach tilt at each (x, y).

Value = smallest angle (deg) between the gripper approach axis and the desired
direction, with the TCP exactly at the point and no arm/table collision;
NaN = unreachable.
"""
from multiprocessing import Pool
import numpy as np
import kin

STEP = 0.03
XS = np.round(np.arange(0.06, 0.94, STEP), 3)
YS = np.round(np.arange(-0.60, 0.601, STEP), 3)
MODES = {
    "topdown_z02": (0.02, lambda arm, x, y: (0, 0, -1)),   # fingertips at the tabletop
    "topdown_z15": (0.15, lambda arm, x, y: (0, 0, -1)),   # carry / drop height
    "horizontal_z06": (0.06, lambda arm, x, y: (x - kin.MOUNT[arm][0], y - kin.MOUNT[arm][1], 0.0)),
}


def row(args):
    arm, gripper, mode, ix = args
    z, desired = MODES[mode]
    rng = np.random.default_rng(ix)
    x = XS[ix]
    out, seed = [], None
    for y in YS:
        ok, tilt, q, _ = kin.min_tilt(arm, gripper, (x, y, z), desired(arm, x, y),
                                      seeds=[seed] if seed is not None else None,
                                      n_random=6, rng=rng)
        seed = q if ok else seed
        out.append(tilt if ok else np.nan)
    return arm, gripper, mode, ix, out


if __name__ == "__main__":
    jobs = [(a, g, m, ix) for g in ("G", "H") for a in ("left", "right")
            for m in MODES for ix in range(len(XS))]
    res = {}
    with Pool(11) as pool:
        for i, (a, g, m, ix, out) in enumerate(pool.imap_unordered(row, jobs, chunksize=1)):
            res.setdefault(f"{g}__{a}__{m}", np.full((len(XS), len(YS)), np.nan))[ix] = out
            if i % 60 == 0:
                print(f"{i}/{len(jobs)}", flush=True)
    np.savez("workspace_maps.npz", xs=XS, ys=YS, **res)
    print("done", flush=True)

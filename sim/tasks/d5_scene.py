"""D5 scene: two crumpled towels (white, pink) at the table sides, brown box at the far centre, card in a corner."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from qx import scene as S
from qx.task import T
from qx.cloth import equality_xml

HEAPS = {"towel_white": (0.80, 0.52), "towel_pink": (0.80, -0.52)}
BOX = (0.865, 0.0)
CARD = (1.02, 0.21)


def build():
    objs = S.storage_box(BOX, yaw=np.pi / 2) + S.color_card("towel", CARD)
    dims = {}
    for n, (x, y) in HEAPS.items():
        tw, dims[n] = S.towel(n, (x, y), dims=(0.34, 0.72), z=0.60)
        objs += tw
    world = "".join(f'<body name="crumple_{n}" mocap="true" pos="{x} {y} {T + 0.62}"/>' for n, (x, y) in HEAPS.items())
    nx, ny = dims["towel_white"]
    seed_v = {"towel_white": 4 * ny + 9, "towel_pink": 8 * ny + 15}      # off-centre pinch -> irregular heaps
    top = equality_xml(any_vertex="towel_white_0",
                       crumplers=[(f"crumple_{n}", f"{n}_{seed_v[n]}") for n in HEAPS])
    return objs, world, top, dims


CACHE = os.path.join(os.path.dirname(__file__), "..", "videos", ".d5_crumpled_state.npz")


def crumple(t, seed=3):
    """Pre-roll (not recorded): hang each towel from one point, lower it in a loose spiral, let go.
    The resulting state is cached so the same crumpled heaps are reused on reruns."""
    import hashlib, mujoco
    m, d = t.m, t.d
    key = hashlib.md5((t.xml + open(__file__).read()).encode()).hexdigest() + str(seed)
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    if os.path.exists(CACHE):
        z = np.load(CACHE)
        if str(z["key"]) == key:
            mujoco.mj_setState(m, d, z["state"], spec)
            mujoco.mj_forward(m, d)
            return
    _crumple(t, seed)
    st = np.zeros(mujoco.mj_stateSize(m, spec))
    mujoco.mj_getState(m, d, st, spec)
    np.savez(CACHE, key=key, state=st)


def _crumple(t, seed):
    rng = np.random.default_rng(seed)
    m, d = t.m, t.d
    mids = {n: m.body(f"crumple_{n}").mocapid[0] for n in HEAPS}
    start = {n: d.mocap_pos[i].copy() for n, i in mids.items()}
    t.r.wait(0.6)
    steps = 160
    ph = rng.uniform(0, 2 * np.pi, 2)
    for k in range(steps):
        s = (k + 1) / steps
        for j, (n, i) in enumerate(mids.items()):
            c = np.array(HEAPS[n])
            r = 0.05 * s
            a = ph[j] + 3.0 * s
            out = np.sign(c[1]) * 0.03 * s                      # drift outward, away from the spread zone
            d.mocap_pos[i] = [c[0] + r * np.cos(a), c[1] + out + r * np.sin(a), (1 - s) * start[n][2] + s * (T + 0.20)]
        t.r.tick()
    for n in HEAPS:
        d.eq_active[m.equality(f"crumple_{n}").id] = 0
        d.mocap_pos[mids[n]] = [0, 0, 3.0]
    t.r.wait(1.5)

"""Head-camera perception.

The robot only uses what the head RGB-D camera renders:
  * instance masks come from MuJoCo's segmentation render (stands in for an instance
    segmentation model; it gives *which pixels belong to one object*, not what it is);
  * 3-D positions / sizes / yaw come from the depth image;
  * colours come from the RGB image, and the colour card is read from RGB pixels.
"""
import numpy as np
import mujoco
from scipy.optimize import linear_sum_assignment

W, H = 640, 480


class Camera:
    def __init__(self, model, name="head"):
        self.m = model
        self.name = name
        self.cid = model.camera(name).id
        self.rgb_r = mujoco.Renderer(model, H, W)
        self.dep_r = mujoco.Renderer(model, H, W)
        self.dep_r.enable_depth_rendering()
        self.seg_r = mujoco.Renderer(model, H, W)
        self.seg_r.enable_segmentation_rendering()

    def capture(self, d):
        for r in (self.rgb_r, self.dep_r, self.seg_r):
            r.update_scene(d, self.name)
        rgb = self.rgb_r.render().astype(np.float32) / 255
        depth = self.dep_r.render().copy()
        seg_full = self.seg_r.render().copy()
        seg = seg_full[..., 0].copy()                # object id per pixel (-1 = none)
        segtype = seg_full[..., 1].copy()            # object type (geom / flex / ...)
        seg = np.where(segtype == int(mujoco.mjtObj.mjOBJ_GEOM), seg, -1)
        fovy = np.radians(self.m.cam_fovy[self.cid])
        f = (H / 2) / np.tan(fovy / 2)
        u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
        xc = (u - W / 2) / f * depth
        yc = -(v - H / 2) / f * depth
        pc = np.stack([xc, yc, -depth], -1)
        R = d.cam_xmat[self.cid].reshape(3, 3)
        pw = pc @ R.T + d.cam_xpos[self.cid]
        return dict(rgb=rgb, depth=depth, seg=seg, segtype=segtype, segid=seg_full[..., 0].copy(), xyz=pw)


def instances(model, obs, bodies, min_px=30):
    """Per-object measurements from the head camera for the given body names."""
    seg, xyz, rgb = obs["seg"], obs["xyz"], obs["rgb"]
    gb = model.geom_bodyid
    body_of_px = np.where(seg >= 0, gb[np.clip(seg, 0, None)], -1)
    out = {}
    for name in bodies:
        bid = model.body(name).id
        mask = body_of_px == bid
        if mask.sum() < min_px:
            continue
        P = xyz[mask]
        col = np.median(rgb[mask], 0)
        top = np.percentile(P[:, 2], 95)
        # footprint from the upper part of the visible surface (avoids side-wall pixels)
        sel = P[:, 2] > top - 0.006
        Q = P[sel] if sel.sum() > 20 else P
        c = Q[:, :2].mean(0)
        A = Q[:, :2] - c
        evals, evecs = np.linalg.eigh(A.T @ A / len(A))
        major, minor = evecs[:, 1], evecs[:, 0]
        a, b = A @ major, A @ minor
        lo_a, hi_a = np.percentile(a, [1, 99]); lo_b, hi_b = np.percentile(b, [1, 99])
        c = c + major * (lo_a + hi_a) / 2 + minor * (lo_b + hi_b) / 2   # extent midpoint
        ext_major, ext_minor = hi_a - lo_a, hi_b - lo_b
        out[name] = dict(center=np.array([c[0], c[1], top]), color=col, top=top,
                         yaw_major=float(np.arctan2(major[1], major[0])),
                         size=(ext_major, ext_minor), npx=int(mask.sum()), mask=mask)
    return out


def read_card(model, obs, card_body="card", min_frac=0.12):
    """Read colour bars top->bottom from the card pixels.

    The card lies flat; 'top' is its far edge (largest world x). Pixels are binned along x,
    neighbouring bins with the same colour are merged into bars."""
    seg, xyz, rgb = obs["seg"], obs["xyz"], obs["rgb"]
    gb = model.geom_bodyid
    bid = model.body(card_body).id
    mask = np.where(seg >= 0, gb[np.clip(seg, 0, None)], -1) == bid
    P, Cc = xyz[mask], rgb[mask]
    order = np.argsort(-P[:, 0])
    P, Cc = P[order], Cc[order]
    x0, x1 = P[0, 0], P[-1, 0]
    nb = 24
    edges = np.linspace(x0, x1, nb + 1)
    bins = []
    for i in range(nb):
        sel = (P[:, 0] <= edges[i]) & (P[:, 0] > edges[i + 1]) if i < nb - 1 else (P[:, 0] <= edges[i])
        if sel.sum() > 3:
            bins.append(np.median(Cc[sel], 0))
    bars = []
    for c in bins:
        if bars and np.linalg.norm(bars[-1][0] / bars[-1][1] - c) < 0.18:
            bars[-1][0] += c; bars[-1][1] += 1
        else:
            bars.append([c.copy(), 1])
    total = sum(b[1] for b in bars)
    bars = [b[0] / b[1] for b in bars if b[1] / total >= min_frac]
    return bars


def _feat(c):
    c = np.asarray(c, float)
    s = c.sum() + 1e-6
    return np.array([c[0] / s, c[1] / s, c[2] / s, 0.6 * c.mean()])


def match_colors(bar_colors, inst):
    """Assign each card bar to the object whose observed colour is closest."""
    names = list(inst)
    cost = np.array([[np.linalg.norm(_feat(b) - _feat(inst[n]["color"])) for n in names]
                     for b in bar_colors])
    r, c = linear_sum_assignment(cost)
    return [names[j] for j in c[np.argsort(r)]], cost


def color_name(rgb):
    """Coarse colour name (for logs / overlays)."""
    r, g, b = rgb
    mx, mn = max(rgb), min(rgb)
    if mx < 0.18:
        return "black"
    if mn > 0.75:
        return "white"
    h = mujoco_hue(rgb)
    sat = (mx - mn) / (mx + 1e-6)
    if sat < 0.25:
        return "white" if mx > 0.6 else "grey"
    if h < 15 or h >= 340:
        return "pink" if mn > 0.45 else "red"
    if h < 40:
        return "orange" if mx > 0.6 and mn < 0.4 else "dirty_yellow"
    if h < 70:
        return "yellow"
    if h < 170:
        return "green"
    if h < 255:
        return "blue"
    if h < 300:
        return "purple"
    return "pink"


def mujoco_hue(rgb):
    r, g, b = rgb
    mx, mn = max(rgb), min(rgb)
    if mx - mn < 1e-6:
        return 0.0
    if mx == r:
        h = (g - b) / (mx - mn) % 6
    elif mx == g:
        h = (b - r) / (mx - mn) + 2
    else:
        h = (r - g) / (mx - mn) + 4
    return 60 * h


def rect_yaw(inst_entry, obs):
    """Edge direction of a box-like object's top face (min-area rectangle), in [0, pi/2)."""
    P = obs["xyz"][inst_entry["mask"]]
    top = inst_entry["top"]
    Q = P[P[:, 2] > top - 0.003][:, :2]
    if len(Q) < 10:
        Q = P[:, :2]
    Q = Q - Q.mean(0)
    best = (1e9, 0.0)
    for a in np.radians(np.arange(0, 90, 1.0)):
        u = np.array([np.cos(a), np.sin(a)]); v = np.array([-u[1], u[0]])
        area = np.ptp(Q @ u) * np.ptp(Q @ v)
        if area < best[0]:
            best = (area, a)
    return best[1]


def flex_instances(model, obs, names, min_px=50):
    """Visible region, centroid and colour of each cloth (flex) object."""
    out = {}
    for n in names:
        fid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, n)
        mask = (obs["segtype"] == int(mujoco.mjtObj.mjOBJ_FLEX)) & (obs["segid"] == fid)
        if mask.sum() < min_px:
            continue
        P = obs["xyz"][mask]
        out[n] = dict(center=np.median(P, 0), color=np.median(obs["rgb"][mask], 0), npx=int(mask.sum()),
                      top=float(np.percentile(P[:, 2], 95)), mask=mask)
    return out

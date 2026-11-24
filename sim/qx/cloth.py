"""Cloth grasping for the flex towels.

A parallel gripper pinching cloth is approximated by point constraints: when a gripper closes
at the cloth, the cloth vertices within PINCH_R of the finger pinch point (both layers if the
towel is folded) are attached to the gripper with MuJoCo 'connect' equalities; opening the
gripper removes them. Everything else (draping, folding, self-contact) is simulated physics."""
import numpy as np
import mujoco

SLOTS = 8
PINCH_R = 0.025


def equality_xml(sides=("left", "right"), any_vertex="towel_0", crumplers=()):
    s = "<equality>"
    for c, v in crumplers:
        s += f'<connect name="{c}" body1="{c}" body2="{v}" anchor="0 0 0" active="true" solref="0.02 1"/>'
    for side in sides:
        for k in range(SLOTS):
            s += f'<connect name="{side}_cg{k}" body1="{side}_arm_gripper_base_link" body2="{any_vertex}" anchor="0 0 0" active="false" solref="0.01 1"/>'
    return s + "</equality>"


class ClothHands:
    def __init__(self, task, towels):
        self.r, self.m, self.d = task.r, task.m, task.d
        self.towels = towels              # {name: (nx, ny)}
        self.vbody = {}
        for n, (nx, ny) in towels.items():
            self.vbody[n] = np.array([self.m.body(f"{n}_{i}").id for i in range(nx * ny)])
        self.eq = {s: [self.m.equality(f"{s}_cg{k}").id for k in range(SLOTS)] for s in ("left", "right")}
        self.held = {"left": [], "right": []}

    def verts(self, name):
        return self.d.xpos[self.vbody[name]]

    def vid(self, name, ix, iy):
        return ix * self.towels[name][1] + iy

    def pinch_point(self, side):
        sid = self.m.site(f"{side}_tcp").id
        return self.d.site_xpos[sid].copy()

    def attach(self, side, name=None, radius=PINCH_R, prefer=None):
        """Attach cloth vertices near the pinch point. Returns number attached."""
        self.detach(side)
        p = self.pinch_point(side)
        cands = []
        for n in ([name] if name else self.towels):
            V = self.verts(n)
            dist = np.linalg.norm(V - p, axis=1)
            for i in np.argsort(dist)[:SLOTS * 3]:
                if dist[i] <= radius:
                    cands.append((dist[i], n, int(i)))
        if prefer:
            cands = [c for c in cands if (c[1], c[2]) in prefer] + [c for c in cands if (c[1], c[2]) not in prefer]
        cands = sorted(cands)[:SLOTS] if not prefer else cands[:SLOTS]
        gb = self.m.body(f"{side}_arm_gripper_base_link").id
        R, pg = self.d.xmat[gb].reshape(3, 3), self.d.xpos[gb]
        for k, (dist, n, i) in enumerate(cands):
            e = self.eq[side][k]
            vb = self.vbody[n][i]
            self.m.eq_obj2id[e] = vb
            self.m.eq_data[e, 0:3] = R.T @ (self.d.xpos[vb] - pg)
            self.m.eq_data[e, 3:6] = 0
            self.d.eq_active[e] = 1
        self.held[side] = [(n, i) for _, n, i in cands]
        return len(cands)

    def detach(self, side):
        for e in self.eq[side]:
            self.d.eq_active[e] = 0
        self.held[side] = []

    def attach_ids(self, side, name, ids):
        """Attach specific vertices (e.g. a corner and its neighbours) to the gripper."""
        self.detach(side)
        gb = self.m.body(f"{side}_arm_gripper_base_link").id
        R, pg = self.d.xmat[gb].reshape(3, 3), self.d.xpos[gb]
        for k, i in enumerate(list(ids)[:SLOTS]):
            e = self.eq[side][k]
            vb = self.vbody[name][i]
            self.m.eq_obj2id[e] = vb
            self.m.eq_data[e, 0:3] = R.T @ (self.d.xpos[vb] - pg)
            self.m.eq_data[e, 3:6] = 0
            self.d.eq_active[e] = 1
        self.held[side] = [(name, i) for i in list(ids)[:SLOTS]]
        return len(self.held[side])

    def neighbours(self, name, i, ring=1):
        nx, ny = self.towels[name]
        ix, iy = divmod(i, ny)
        out = [i]
        for dx in range(-ring, ring + 1):
            for dy in range(-ring, ring + 1):
                jx, jy = ix + dx, iy + dy
                if (dx or dy) and 0 <= jx < nx and 0 <= jy < ny:
                    out.append(jx * ny + jy)
        return out

    def corners(self, name):
        nx, ny = self.towels[name]
        return {"A": 0, "B": ny - 1, "C": (nx - 1) * ny, "D": nx * ny - 1}

    def pair(self, name, c):
        """The other corner on the same long edge (long edges run along iy)."""
        nx, ny = self.towels[name]
        return {0: ny - 1, ny - 1: 0, (nx - 1) * ny: nx * ny - 1, nx * ny - 1: (nx - 1) * ny}[c]

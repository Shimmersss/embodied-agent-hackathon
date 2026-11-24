"""Low-level control for the simulated Quanta X1 Pro: IK, Cartesian moves, gripper, recording."""
import numpy as np
import mujoco

SIDES = ("left", "right")
CTRL_DT = 0.02          # IK / control update period (s)
FPS = 30


def rot_topdown(yaw, tilt=0.0, tilt_dir=None):
    """Gripper frame for a top-down grasp: approach -z, fingers close along (cos yaw, sin yaw).

    Gripper frame columns: x = approach, y = closing axis, z = x cross y.
    Optional tilt (rad) leans the approach toward tilt_dir (unit xy vector)."""
    x = np.array([0.0, 0.0, -1.0])
    if tilt and tilt_dir is not None:
        t = np.array([tilt_dir[0], tilt_dir[1], 0.0])
        t /= np.linalg.norm(t)
        x = np.cos(tilt) * x + np.sin(tilt) * t
    y = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    y = y - x * np.dot(x, y)
    y /= np.linalg.norm(y)
    z = np.cross(x, y)
    return np.column_stack([x, y, z])


def rot_err(R, Rd):
    """Orientation error vector (world frame) taking R to Rd."""
    E = Rd @ R.T
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, E.flatten())
    if q[0] < 0:
        q = -q
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, q, 1.0)
    return v


class Robot:
    def __init__(self, model, data, record=True, width=640, height=480, camera="head"):
        self.m, self.d = model, data
        self.ik_d = mujoco.MjData(model)
        self.record = record
        self.frames = []
        self.camera = camera
        self.renderer = mujoco.Renderer(model, height, width) if record else None
        self._next_frame = 0.0
        self.qadr, self.dadr, self.act, self.lo, self.hi = {}, {}, {}, {}, {}
        for s in SIDES:
            js = [model.joint(f"{s}_arm_joint{k}") for k in range(1, 7)]
            self.qadr[s] = np.array([j.qposadr[0] for j in js])
            self.dadr[s] = np.array([j.dofadr[0] for j in js])
            self.act[s] = np.array([model.actuator(f"{s}_j{k}").id for k in range(1, 7)])
            self.lo[s] = np.array([j.range[0] for j in js])
            self.hi[s] = np.array([j.range[1] for j in js])
        self.grip_act = {s: model.actuator(f"{s}_grip").id for s in SIDES}
        self.finger_q = {s: model.joint(f"{s}_arm_gripper_left_joint").qposadr[0] for s in SIDES}
        self.tcp = {s: model.site(f"{s}_tcp").id for s in SIDES}
        self.qcmd = {s: data.qpos[self.qadr[s]].copy() for s in SIDES}
        self.hooks = []           # callables run every control tick (e.g. cloth grasp welds)
        self.log = []

    # ------------------------------------------------------------------ basics
    def set_head(self, yaw, pitch):
        self.d.ctrl[self.m.actuator("head_yaw").id] = yaw
        self.d.ctrl[self.m.actuator("head_pitch").id] = pitch

    def set_q(self, side, q):
        self.qcmd[side] = np.array(q, float)
        self.d.ctrl[self.act[side]] = self.qcmd[side]

    def teleport(self, side, q):
        self.d.qpos[self.qadr[side]] = q
        self.d.qvel[self.dadr[side]] = 0
        self.set_q(side, q)

    def step(self, seconds):
        n = max(1, int(round(seconds / self.m.opt.timestep)))
        for _ in range(n):
            mujoco.mj_step(self.m, self.d)
            if self.record and self.d.time >= self._next_frame:
                self.renderer.update_scene(self.d, self.camera)
                self.frames.append(self.renderer.render().copy())
                self._next_frame += 1.0 / FPS

    def tick(self):
        for h in self.hooks:
            h(self)
        self.step(CTRL_DT)

    def wait(self, seconds):
        for _ in range(int(round(seconds / CTRL_DT))):
            self.tick()

    # ------------------------------------------------------------------- state
    def tcp_pose(self, side, data=None):
        d = data or self.d
        sid = self.tcp[side]
        return d.site_xpos[sid].copy(), d.site_xmat[sid].reshape(3, 3).copy()

    def finger_gap(self, side):
        return 2 * self.d.qpos[self.finger_q[side]]

    # --------------------------------------------------------------------- IK
    def ik(self, side, pos, R, q0=None, iters=200, tol_p=1e-3, tol_r=1e-2, w_rot=0.3):
        m, d = self.m, self.ik_d
        d.qpos[:] = self.d.qpos
        q = (self.qcmd[side] if q0 is None else np.array(q0, float)).copy()
        adr, dadr = self.qadr[side], self.dadr[side]
        jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        ok = False
        for it in range(iters):
            d.qpos[adr] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            p, Rc = self.tcp_pose(side, d)
            ep = pos - p
            er = rot_err(Rc, R)
            if np.linalg.norm(ep) < tol_p and np.linalg.norm(er) < tol_r:
                ok = True
                break
            mujoco.mj_jacSite(m, d, jacp, jacr, self.tcp[side])
            J = np.vstack([jacp[:, dadr], w_rot * jacr[:, dadr]])
            e = np.concatenate([ep, w_rot * er])
            lam = 1e-3
            dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), e)
            step = np.linalg.norm(dq)
            if step > 0.3:
                dq *= 0.3 / step
            q = np.clip(q + dq, self.lo[side] + 1e-4, self.hi[side] - 1e-4)
        return ok, q, (np.linalg.norm(ep), np.linalg.norm(er))

    def ik_multi(self, side, pos, R, seeds=()):
        best = None
        for q0 in [self.qcmd[side], *seeds]:
            ok, q, err = self.ik(side, pos, R, q0)
            if ok:
                return True, q
            if best is None or err[0] + 0.1 * err[1] < best[1]:
                best = (q, err[0] + 0.1 * err[1])
        rng = np.random.default_rng(0)
        for _ in range(12):
            q0 = rng.uniform(self.lo[side], self.hi[side])
            ok, q, err = self.ik(side, pos, R, q0, iters=300)
            if ok:
                return True, q
        return False, best[0]

    # ----------------------------------------------------------------- motion
    def best_R(self, side, pos, R):
        """Closing axis is symmetric: pick R or R rotated 180 deg about the approach axis,
        whichever is reachable with the smaller joint change."""
        cands = []
        for Rc in (R, R @ np.diag([1.0, -1.0, -1.0])):
            ok, q = self.ik_multi(side, np.asarray(pos), Rc)
            if ok:
                cands.append((np.abs(q - self.qcmd[side]).sum(), Rc))
        if not cands:
            return R
        return min(cands, key=lambda c: c[0])[1]

    def pose_for(self, side, p, yaw=0.0, tilts=(0, 20, 35, 50, 65, 80)):
        """Least-tilted reachable gripper orientation at p (approach leans away from the shoulder)."""
        sh = np.array([0.192, 0.266 if side == "left" else -0.266])
        rad = np.asarray(p[:2]) - sh
        rad /= np.linalg.norm(rad)
        for tl in tilts:
            for yw in (yaw, yaw + np.pi / 2, yaw + np.pi / 4, yaw - np.pi / 4):
                R = rot_topdown(yw, np.radians(tl), rad)
                for Rc in (R, R @ np.diag([1.0, -1.0, -1.0])):
                    ok, _ = self.ik_multi(side, np.asarray(p), Rc)
                    if ok:
                        return Rc
        raise RuntimeError(f"no reachable orientation for {side} at {np.round(p, 3)}")

    def move(self, targets, duration=1.5, strict=True, sym=True):
        """Straight-line Cartesian move for one or both arms.

        targets: {side: (pos, R)}; positions interpolated linearly, orientations by slerp,
        with a smooth (minimum-jerk) time profile; IK solved every control tick."""
        starts = {}
        for s, (p, R) in list(targets.items()):
            if sym:
                R = self.best_R(s, p, R)
            ok, qf = self.ik_multi(s, np.asarray(p), R)
            if not ok and strict:
                raise RuntimeError(f"IK failed for {s} arm at {np.round(p, 3)}")
            p0, R0 = self.tcp_pose(s)
            # use commanded pose as the start (avoids drift from tracking error)
            self.ik_d.qpos[:] = self.d.qpos
            self.ik_d.qpos[self.qadr[s]] = self.qcmd[s]
            mujoco.mj_kinematics(self.m, self.ik_d)
            p0, R0 = self.tcp_pose(s, self.ik_d)
            q0 = np.zeros(4); q1 = np.zeros(4)
            mujoco.mju_mat2Quat(q0, R0.flatten()); mujoco.mju_mat2Quat(q1, np.asarray(R).flatten())
            if np.dot(q0, q1) < 0:
                q1 = -q1
            starts[s] = (p0, q0, np.asarray(p, float), q1)
        n = max(1, int(round(duration / CTRL_DT)))
        for i in range(1, n + 1):
            t = i / n
            a = 10 * t ** 3 - 15 * t ** 4 + 6 * t ** 5
            for s, (p0, q0, p1, q1) in starts.items():
                p = (1 - a) * p0 + a * p1
                qq = _slerp(q0, q1, a)
                R = np.zeros(9); mujoco.mju_quat2Mat(R, qq)
                ok, q, _ = self.ik(s, p, R.reshape(3, 3), iters=30)
                self.set_q(s, q)
            self.tick()

    def move_joints(self, targets, duration=2.0):
        starts = {s: self.qcmd[s].copy() for s in targets}
        n = max(1, int(round(duration / CTRL_DT)))
        for i in range(1, n + 1):
            t = i / n
            a = 10 * t ** 3 - 15 * t ** 4 + 6 * t ** 5
            for s, qf in targets.items():
                self.set_q(s, (1 - a) * starts[s] + a * np.asarray(qf))
            self.tick()

    def grip(self, side, width, duration=0.6):
        """width = commanded finger gap (m); negative closes with force."""
        self.d.ctrl[self.grip_act[side]] = width / 2
        self.wait(duration)

    def settle(self, seconds=0.3):
        self.wait(seconds)


def _slerp(q0, q1, t):
    d = np.clip(np.dot(q0, q1), -1, 1)
    if d > 0.9995:
        q = q0 + t * (q1 - q0)
        return q / np.linalg.norm(q)
    th = np.arccos(d)
    return (np.sin((1 - t) * th) * q0 + np.sin(t * th) * q1) / np.sin(th)

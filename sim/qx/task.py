"""Shared task machinery: setup, perception calls, pick / place primitives, video export."""
import os
import numpy as np
import mujoco
import imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont

from . import scene as S
from . import vision as V
from .robot import Robot, rot_topdown, FPS

T = S.TABLE_Z
FONT = "/System/Library/Fonts/STHeiti Medium.ttc"
OPEN = 0.0975


class Task:
    def __init__(self, objects_xml, title, head_pitch=0.86, extra_world="", extra_top="", presim=None, settle=1.5):
        self.xml = S.build(objects_xml, extra_world=extra_world, extra_top=extra_top)
        self.m = mujoco.MjModel.from_xml_string(self.xml)
        self.d = mujoco.MjData(self.m)
        self.r = Robot(self.m, self.d)
        self.cam = V.Camera(self.m)
        self.title = title
        self.caps = []                 # (frame_index, caption)
        self.events = []               # log of what happened (for the success report)
        self.r.set_head(0.0, head_pitch)
        self.home_q = {}
        for s, y in (("left", 0.40), ("right", -0.40)):
            ok, q = self.r.ik_multi(s, np.array([0.30, y, T + 0.25]), rot_topdown(np.pi / 2))
            assert ok, "home IK failed"
            self.home_q[s] = q
            self.r.teleport(s, q)
        for s in ("left", "right"):
            self.r.d.ctrl[self.r.grip_act[s]] = OPEN / 2
        self.r.record = False
        if presim is not None:
            presim(self)                # e.g. crumple the towels (not recorded)
        self.r.wait(settle)             # let objects settle before recording
        self.r.record = True
        self.r._next_frame = self.d.time

    # ---------------------------------------------------------------- logging
    def caption(self, text):
        self.caps.append((len(self.r.frames), text))
        print(f"[{self.d.time:6.2f}s] {text}")

    def log(self, **kw):
        kw["t"] = round(self.d.time, 2)
        self.events.append(kw)

    # ------------------------------------------------------------- perception
    def observe(self, bodies):
        obs = self.cam.capture(self.d)
        return obs, V.instances(self.m, obs, bodies)

    def go_home(self, sides=("left", "right"), duration=1.5):
        self.r.move_joints({s: self.home_q[s] for s in sides}, duration)

    # ------------------------------------------------------------- contacts
    def body_contacts(self, bid):
        out = set()
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            b1, b2 = self.m.geom_bodyid[c.geom1], self.m.geom_bodyid[c.geom2]
            if b1 == bid:
                out.add(b2)
            elif b2 == bid:
                out.add(b1)
        return out

    def finger_bodies(self, side):
        return {self.m.body(f"{side}_arm_gripper_{f}_link").id for f in ("left", "right")}

    def holding(self, side, bid):
        return bool(self.body_contacts(bid) & self.finger_bodies(side))

    # ------------------------------------------------------------- primitives
    def pick(self, side, name, center, yaw, grasp_z, open_w=OPEN, approach=0.10, R=None, retries=2):
        """Top-down grasp at (center.xy, grasp_z) with closing axis along yaw."""
        bid = self.m.body(name).id
        R = rot_topdown(yaw) if R is None else R
        p = np.array([center[0], center[1], grasp_z])
        self.r.grip(side, open_w, 0.2)
        self.r.move({side: (p + [0, 0, approach], R)}, 1.4)                      # M3 align
        self.r.move({side: (p, R)}, 0.9)
        self.r.grip(side, -0.06, 0.6)                                             # G close
        ok = self.holding(side, bid) and self.r.finger_gap(side) > 0.004
        self.log(action="grasp", side=side, obj=name, ok=bool(ok), gap=round(self.r.finger_gap(side), 4))
        return ok

    def lift(self, side, dz=0.12, duration=0.8):
        p, R = self.r.tcp_pose(side)
        self.r.move({side: (p + [0, 0, dz], R)}, duration)

    def carry(self, side, xy, z, duration=1.4, R=None):
        p, R0 = self.r.tcp_pose(side)
        self.r.move({side: (np.array([xy[0], xy[1], z]), R0 if R is None else R)}, duration)

    def lower_until_contact(self, side, bid, z_min, speed=0.04, ignore=(), fast_to=None):
        """F1 Touch_Detect: descend until the held object touches something else."""
        fingers = self.finger_bodies(side) | {bid} | set(ignore)
        if fast_to is not None:
            p, R = self.r.tcp_pose(side)
            if p[2] > fast_to:
                self.r.move({side: (np.array([p[0], p[1], fast_to]), R)}, 0.9, sym=False)
        p, R = self.r.tcp_pose(side)
        z = self.r.tcp_pose(side)[0][2]
        target = p.copy()
        ok, q = self.r.ik_multi(side, target, R)
        dz = speed * 0.02
        while z > z_min:
            z -= dz
            target[2] = z
            ok, q, _ = self.r.ik(side, target, R, iters=30)
            self.r.set_q(side, q)
            self.r.tick()
            hit = self.body_contacts(bid) - fingers
            if hit:
                names = [self.m.body(h).name for h in hit]
                self.log(action="touch", side=side, z=round(z, 4), with_=names)
                return z, names
        return z, []

    def release(self, side, open_w=OPEN, dz=0.10):
        self.r.grip(side, open_w, 0.4)
        self.lift(side, dz, 0.7)

    # ------------------------------------------------------------------ video
    def save(self, path, fps=FPS):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        font = ImageFont.truetype(FONT, 22)
        font_s = ImageFont.truetype(FONT, 16)
        caps = sorted(self.caps)
        w = imageio.get_writer(path, fps=fps, codec="libx264", quality=8, macro_block_size=8)
        ci, cur = 0, ""
        for i, fr in enumerate(self.r.frames):
            while ci < len(caps) and caps[ci][0] <= i:
                cur = caps[ci][1]; ci += 1
            im = Image.fromarray(fr)
            dr = ImageDraw.Draw(im, "RGBA")
            dr.rectangle([0, 0, 640, 30], fill=(0, 0, 0, 140))
            dr.text((10, 5), self.title, font=font_s, fill=(255, 255, 255, 255))
            dr.text((560, 5), f"{i / fps:5.1f}s", font=font_s, fill=(255, 255, 255, 255))
            if cur:
                dr.rectangle([0, 440, 640, 480], fill=(0, 0, 0, 150))
                dr.text((10, 447), cur, font=font, fill=(255, 255, 255, 255))
            w.append_data(np.asarray(im))
        w.close()
        return path

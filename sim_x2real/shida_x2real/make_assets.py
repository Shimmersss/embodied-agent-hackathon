"""Generate USD props for the 石大极客队 D1–D5 scenes (sizes/colours from sim/qx/scene.py).

Run with usd-core:  python make_assets.py <out_dir>
Each file: defaultPrim /World (Xform, RigidBodyAPI + MassAPI), child geometry with
CollisionAPI, a UsdPreviewSurface colour and a physics material.
"""
import math
import sys
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "hook"))
from shida_cases import BOX_H, BOX_L, BOX_W, BOX_WALL, D5_GRID, D5_SIZE

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "shida_assets_usd")
OUT.mkdir(parents=True, exist_ok=True)

COL = {
    "tape_red": (0.80, 0.05, 0.25), "tape_black": (0.06, 0.06, 0.07),
    "tape_dirty_yellow": (0.86, 0.70, 0.50), "tape_purple": (0.45, 0.12, 0.62),
    "cube_red": (0.92, 0.18, 0.14), "cube_yellow": (0.98, 0.82, 0.05),
    "cube_green": (0.55, 0.92, 0.10), "cube_blue": (0.35, 0.60, 0.95),
    "plate_blue": (0.35, 0.72, 0.88), "plate_red": (0.92, 0.10, 0.18),
    "plate_yellow": (0.98, 0.84, 0.05), "plate_pink": (0.98, 0.70, 0.72),
    "box": (0.70, 0.55, 0.38),
    "table": (0.0284, 0.2918, 0.2384),  # linear RGB from the median #2F9386 in 官方桌面颜色.jpg
    "leg": (0.5, 0.5, 0.5),
    "paper": (0.97, 0.97, 0.95), "core": (0.95, 0.94, 0.92),
    "tape_orange": (0.98, 0.45, 0.05), "cube_orange": (0.98, 0.50, 0.08), "table_dark": (0.17, 0.17, 0.18),
}
CARD = {
    "tape": [(1, 0, 0), (0, 0, 0), (0.839, 0.627, 0.114), (0.439, 0.188, 0.627)],
    "cube": [(1, 0, 0), (1, 1, 0), (0, 0.69, 0.314), (0, 0.69, 0.941)],
}


class Prop:
    def __init__(self, name, mass, kinematic=False, friction=0.9):
        self.name = name
        self.stage = Usd.Stage.CreateNew(str(OUT / f"{name}.usd"))
        UsdGeom.SetStageMetersPerUnit(self.stage, 1.0)
        UsdGeom.SetStageUpAxis(self.stage, UsdGeom.Tokens.z)
        self.root = UsdGeom.Xform.Define(self.stage, "/World")
        self.stage.SetDefaultPrim(self.root.GetPrim())
        rb = UsdPhysics.RigidBodyAPI.Apply(self.root.GetPrim())
        if kinematic:
            rb.CreateKinematicEnabledAttr(True)
        UsdPhysics.MassAPI.Apply(self.root.GetPrim()).CreateMassAttr(mass)
        UsdGeom.Scope.Define(self.stage, "/World/Looks")
        pm = UsdShade.Material.Define(self.stage, "/World/Looks/PhysicsMaterial")
        api = UsdPhysics.MaterialAPI.Apply(pm.GetPrim())
        api.CreateStaticFrictionAttr(friction)
        api.CreateDynamicFrictionAttr(friction)
        api.CreateRestitutionAttr(0.0)
        self.phys_mat = pm
        self.mats = {}
        self.n = 0

    def mat(self, rgb, rough=0.6):
        key = tuple(round(c, 3) for c in rgb)
        if key not in self.mats:
            path = f"/World/Looks/color_{len(self.mats)}"
            m = UsdShade.Material.Define(self.stage, path)
            sh = UsdShade.Shader.Define(self.stage, path + "/Shader")
            sh.CreateIdAttr("UsdPreviewSurface")
            sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
            sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough)
            m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
            self.mats[key] = m
        return self.mats[key]

    def _finish(self, prim, rgb, collide, rough=0.6):
        UsdShade.MaterialBindingAPI.Apply(prim)
        UsdShade.MaterialBindingAPI(prim).Bind(self.mat(rgb, rough))
        if collide:
            UsdPhysics.CollisionAPI.Apply(prim)
            UsdShade.MaterialBindingAPI(prim).Bind(self.phys_mat, UsdShade.Tokens.weakerThanDescendants, "physics")
        UsdGeom.Gprim(prim).CreateDisplayColorAttr([Gf.Vec3f(*rgb)])

    def box(self, size, pos=(0, 0, 0), rgb=(1, 1, 1), collide=True, rot_z=0.0, rot_y=0.0, visible=True, rough=0.6, rot_x=0.0):
        self.n += 1
        c = UsdGeom.Cube.Define(self.stage, f"/World/g{self.n}")
        c.CreateSizeAttr(1.0)
        xf = UsdGeom.XformCommonAPI(c)
        xf.SetTranslate(Gf.Vec3d(*pos))
        xf.SetRotate(Gf.Vec3f(math.degrees(rot_x), math.degrees(rot_y), math.degrees(rot_z)), UsdGeom.XformCommonAPI.RotationOrderXYZ)
        xf.SetScale(Gf.Vec3f(*size))
        c.CreateExtentAttr([(-0.5, -0.5, -0.5), (0.5, 0.5, 0.5)])
        self._finish(c.GetPrim(), rgb, collide, rough)
        if not visible:
            c.CreatePurposeAttr(UsdGeom.Tokens.guide)
        return c

    def cyl(self, r, h, pos=(0, 0, 0), rgb=(1, 1, 1), collide=True, axis="Z", rough=0.6):
        self.n += 1
        c = UsdGeom.Cylinder.Define(self.stage, f"/World/g{self.n}")
        c.CreateRadiusAttr(r)
        c.CreateHeightAttr(h)
        c.CreateAxisAttr(axis)
        ext = {"Z": [(-r, -r, -h / 2), (r, r, h / 2)], "X": [(-h / 2, -r, -r), (h / 2, r, r)]}[axis]
        c.CreateExtentAttr(ext)
        UsdGeom.XformCommonAPI(c).SetTranslate(Gf.Vec3d(*pos))
        self._finish(c.GetPrim(), rgb, collide, rough)
        return c

    def ring_mesh(self, r_out, r_in, h, rgb, seg=48):
        """Visual-only tape roll ring (outer + inner wall + two annular faces)."""
        self.n += 1
        pts, faces, counts = [], [], []
        for i in range(seg):
            a = 2 * math.pi * i / seg
            ca, sa = math.cos(a), math.sin(a)
            for r in (r_out, r_in):
                for z in (-h / 2, h / 2):
                    pts.append(Gf.Vec3f(r * ca, r * sa, z))
        idx = lambda i, ring, top: (i % seg) * 4 + ring * 2 + top
        for i in range(seg):
            j = i + 1
            for quad in ((idx(i, 0, 0), idx(j, 0, 0), idx(j, 0, 1), idx(i, 0, 1)),   # outer wall
                         (idx(i, 1, 0), idx(i, 1, 1), idx(j, 1, 1), idx(j, 1, 0)),   # inner wall
                         (idx(i, 0, 1), idx(j, 0, 1), idx(j, 1, 1), idx(i, 1, 1)),   # top
                         (idx(i, 0, 0), idx(i, 1, 0), idx(j, 1, 0), idx(j, 0, 0))):  # bottom
                faces.extend(quad)
                counts.append(4)
        m = UsdGeom.Mesh.Define(self.stage, f"/World/g{self.n}")
        m.CreatePointsAttr(pts)
        m.CreateFaceVertexIndicesAttr(faces)
        m.CreateFaceVertexCountsAttr(counts)
        m.CreateSubdivisionSchemeAttr("none")
        m.CreateExtentAttr([(-r_out, -r_out, -h / 2), (r_out, r_out, h / 2)])
        self._finish(m.GetPrim(), rgb, collide=False, rough=0.35)

    def save(self):
        self.stage.GetRootLayer().Save()
        print("wrote", OUT / f"{self.name}.usd")


# ---------------------------------------------------------------- table (origin = floor below table centre)
TABLE_Z, TX, TY = 0.75, 0.85, 1.40
p = Prop("shida_table", 40.0, kinematic=True, friction=0.8)
p.box((TX, TY, 0.03), (0, 0, TABLE_Z - 0.015), COL["table"], rough=0.8)
for sx in (-1, 1):
    for sy in (-1, 1):
        p.box((0.05, 0.05, TABLE_Z - 0.03), (sx * (TX / 2 - 0.05), sy * (TY / 2 - 0.05), (TABLE_Z - 0.03) / 2), COL["leg"])
p.save()
p = Prop("shida_table_dark", 40.0, kinematic=True, friction=0.8)   # Case 6: dark grey table mat
p.box((TX, TY, 0.03), (0, 0, TABLE_Z - 0.015), COL["table_dark"], rough=0.9)
for sx in (-1, 1):
    for sy in (-1, 1):
        p.box((0.05, 0.05, TABLE_Z - 0.03), (sx * (TX / 2 - 0.05), sy * (TY / 2 - 0.05), (TABLE_Z - 0.03) / 2), COL["leg"])
p.save()

# ---------------------------------------------------------------- D3 cubes (2.5 cm), origin at centre
for c in ("cube_red", "cube_yellow", "cube_green", "cube_blue", "cube_orange"):
    p = Prop(c, 0.010, friction=1.2)
    p.box((0.025, 0.025, 0.025), rgb=COL[c], rough=0.5)
    p.save()

# ---------------------------------------------------------------- plates (r 0.062 base + flared rim), origin at bottom centre
for c in ("plate_pink", "plate_blue", "plate_red", "plate_yellow"):
    p = Prop(c, 0.08, friction=0.9)
    p.cyl(0.062, 0.003, (0, 0, 0.0015), COL[c])
    n, r = 28, 0.076
    tilt = math.atan2(0.011, 0.028)
    for i in range(n):
        a = 2 * math.pi * i / n
        p.box((0.029, 2 * math.pi * r / n + 0.002, 0.0016), (r * math.cos(a), r * math.sin(a), 0.0055),
              COL[c], rot_z=a, rot_y=-tilt)
    p.save()

# ---------------------------------------------------------------- colour-order cards (kinematic, origin at centre)
BAR = {"R": (1, 0, 0), "K": (0, 0, 0), "E": (0.839, 0.627, 0.114), "P": (0.439, 0.188, 0.627),   # E = earth yellow
       "Y": (1, 1, 0), "G": (0, 0.69, 0.314), "B": (0, 0.69, 0.941), "W": (1, 1, 1), "N": (1, 0.6, 0.6)}
CARD_ORDERS = ["RKEP", "PREK", "KPRE", "RYGB", "BGYR", "YRBG",     # A-board cards (top to bottom)
               "EPRK", "PEK", "PRE", "RKE", "GBRY", "YBG", "BRGY", "RGB",   # B-board-like variants (shida_cases)
               "RY", "GB", "W", "N", "WN", "NW"]                                                    # D5 towels: white / pink
for order in CARD_ORDERS:
    CARD["o" + order] = [BAR[c] for c in order]
# D5 towel cards as the team printed them (photos/毛巾颜色顺序.png, 2026-11-25): the bars fill the whole sheet
# (no margin), top half white with a thin black frame, bottom half pink (or the reverse). 10 x 14.4 cm (the photo's
# 427 : 616 aspect; the printed size is assumed). Origin at centre, +x = far edge = top of the card.
D5_CARDS = {"oW", "oN", "oWN", "oNW"}
# Bars sit 2 mm above the paper (BAR_Z = centre). At 0.4 mm they vanished at the head pitch 0.24 viewing angle
# (the renderer's depth precision; the D5 card showed as plain white paper); 2 mm is invisible in the image.
BAR_T, BAR_Z = 0.001, 0.0025
CARD_X, CARD_Y, FRAME = 0.10, 0.144, 0.002
for kind in D5_CARDS:
    p = Prop(f"card_{kind}", 0.01, kinematic=True)
    p.box((CARD_X, CARD_Y, 0.001), (0, 0, 0.0005), BAR["W"])
    bar_count = len(kind) - 1
    bar_x = CARD_X / bar_count
    for i, c in enumerate(kind[1:]):
        x = (bar_count / 2 - i - 0.5) * bar_x
        if c == "N":
            p.box((bar_x, CARD_Y, BAR_T), (x, 0, BAR_Z), BAR["N"], collide=False)
        else:                                        # white half: black frame on its four edges
            for size, pos in (((FRAME, CARD_Y, BAR_T), (x + bar_x / 2 - FRAME / 2, 0)),
                              ((FRAME, CARD_Y, BAR_T), (x - bar_x / 2 + FRAME / 2, 0)),
                              ((bar_x, FRAME, BAR_T), (x, CARD_Y / 2 - FRAME / 2)),
                              ((bar_x, FRAME, BAR_T), (x, -CARD_Y / 2 + FRAME / 2))):
                p.box(size, (pos[0], pos[1], BAR_Z + 0.0002), BAR["K"], collide=False)
    p.save()
for kind, cols in CARD.items():
    if kind in D5_CARDS:
        continue
    p = Prop(f"card_{kind}", 0.01, kinematic=True)
    nb = len(cols)
    p.box((0.016 * nb + 0.02, 0.08, 0.001), (0, 0, 0.0005), COL["paper"])
    for i, rgb in enumerate(cols):       # bar 0 = far edge (+x) = "top" of the card
        x = (nb / 2 - i - 0.5) * 0.016
        p.box((0.012, 0.06, BAR_T), (x, 0, BAR_Z), rgb, collide=False)
    p.save()

# ---------------------------------------------------------------- tape rolls (r_out 0.045, r_in 0.029), origin at centre
for name in ("tape_red", "tape_black", "tape_dirty_yellow", "tape_purple", "tape_orange"):
    w = 0.025 if name == "tape_purple" else 0.02
    p = Prop(name, 0.06, friction=1.0)
    p.ring_mesh(0.045, 0.029, w, COL[name])
    n, rm, th = 16, 0.037, 0.016
    for i in range(n):            # invisible collision segments around the ring
        a = 2 * math.pi * i / n
        p.box((th, 2 * math.pi * rm / n + 0.003, w), (rm * math.cos(a), rm * math.sin(a), 0), COL[name],
              rot_z=a, visible=False)
    p.save()

# ---------------------------------------------------------------- storage box 25x18x7.5 cm (kinematic), origin at bottom centre
L, W, H, t = BOX_L, BOX_W, BOX_H, BOX_WALL
# dynamic: a kinematic box shoved the free robot base. 2.0 -> 0.3 kg (2026-11-25): the base is now held in place
# (shida_case_runtime.hold_base), and a real corrugated box weighs ~0.2-0.3 kg, so an arm brushing its wall moves it.
p = Prop("storage_box", 0.3, kinematic=False, friction=0.8)
p.box((L, W, t), (0, 0, t / 2), COL["box"], rough=0.9)
p.box((t, W, H), (L / 2 - t / 2, 0, H / 2), COL["box"], rough=0.9)
p.box((t, W, H), (-L / 2 + t / 2, 0, H / 2), COL["box"], rough=0.9)
p.box((L, t, H), (0, W / 2 - t / 2, H / 2), COL["box"], rough=0.9)
p.box((L, t, H), (0, -W / 2 + t / 2, H / 2), COL["box"], rough=0.9)
p.save()

# ---------------------------------------------------------------- D5C6 crumpled white plastic bag
# A faceted shell over a small movable collider. The bag is a visual distractor and is supposed to stay put.
p = Prop("plastic_bag", 0.012, friction=0.58)
p.box((0.095, 0.081, 0.031), (0, 0, -0.006), visible=False)
rim = [(-.060, -.014, -.013), (-.039, -.046, -.014), (-.008, -.038, -.008),
       (.021, -.052, -.012), (.058, -.027, -.016), (.047, .005, -.005),
       (.060, .035, -.013), (.018, .043, -.018), (-.014, .035, -.008),
       (-.040, .049, -.012), (-.057, .024, -.016), (-.044, .004, -.008)]
ridge = [(x * .55 + .005, y * .65, z + rise)
         for (x, y, z), rise in zip(rim, (.041, .027, .036, .026, .042, .039, .034, .022, .038, .029, .040, .035))]
n = len(rim)
points = rim + ridge + [(.010, -.005, .012)]
faces = []
for i in range(n):
    j = (i + 1) % n
    faces += [(i, j, n + i), (n + i, j, n + j), (2 * n, n + i, n + j)]
mesh = UsdGeom.Mesh.Define(p.stage, "/World/folded_bag")
mesh.CreatePointsAttr(points)
mesh.CreateFaceVertexIndicesAttr([v for face in faces for v in face])
mesh.CreateFaceVertexCountsAttr([3] * len(faces))
mesh.CreateExtentAttr([(-.060, -.052, -.018), (.060, .049, .029)])
mesh.CreateSubdivisionSchemeAttr("none")
mesh.CreateDoubleSidedAttr(True)
p._finish(mesh.GetPrim(), (0.93, 0.94, 0.95), collide=False, rough=0.28)
p.save()

# ---------------------------------------------------------------- D2 items
# small drink bottle 14 cm, origin at bottom centre. Mass 0.02 -> 0.28 kg (2026-11-25): at 20 g the bottle was thrown up
# to 73 cm and off the table (97-214 cm) whenever the stiff arm touched it (d2c2/d2c3/d2c6) - a contact-solver
# artefact of a very light body. The team confirmed the real bottle is FULL of water: ~250 ml + bottle = 0.28 kg.
p = Prop("bottle", 0.28, friction=0.9)
p.cyl(0.025, 0.07, (0, 0, 0.035), (0.95, 0.95, 0.93))
p.cyl(0.0255, 0.024, (0, 0, 0.045), (0.30, 0.62, 0.32), collide=False)
p.cyl(0.021, 0.036, (0, 0, 0.088), (0.95, 0.95, 0.93))
p.cyl(0.023, 0.024, (0, 0, 0.118), (0.95, 0.95, 0.93))
p.cyl(0.018, 0.016, (0, 0, 0.137), (0.80, 0.80, 0.80))
p.save()
p = Prop("card_box", 0.10, friction=0.8)         # playing-card box 9x5.8x1.8 cm, origin at centre
p.box((0.09, 0.058, 0.018), rgb=(0.93, 0.92, 0.88))
p.box((0.072, 0.044, 0.0006), (0, 0, 0.0092), (0.20, 0.25, 0.55), collide=False)
p.save()
p = Prop("battery", 0.14, friction=0.8)          # D-size battery lying along x, origin at centre
p.cyl(0.01615, 0.059, rgb=(0.08, 0.08, 0.08), axis="X", collide=False)
_ap = 0.01615 * math.cos(math.pi / 8)            # octagonal-prism collider so the battery does not roll away
p.box((0.059, 2 * _ap, 2 * _ap), rgb=(0.08, 0.08, 0.08), visible=False)
p.box((0.059, 2 * _ap, 2 * _ap), rgb=(0.08, 0.08, 0.08), visible=False, rot_x=math.pi / 4)
p.cyl(0.0165, 0.016, (0.0215, 0, 0), (0.85, 0.65, 0.20), collide=False, axis="X")
p.save()
p = Prop("tissue", 0.03, friction=1.0)           # pocket tissue pack 7.3x5.4x2 cm, origin at centre
p.box((0.073, 0.054, 0.02), rgb=(0.12, 0.30, 0.80))
p.box((0.06, 0.014, 0.0006), (0, 0, 0.0103), (0.55, 0.80, 0.95), collide=False)
p.save()

p = Prop("marker", 0.02, friction=0.8)           # D2 Case 6 distractor: black marker lying along x, origin at centre
p.cyl(0.0105, 0.115, rgb=(0.06, 0.06, 0.07), axis="X", collide=False)
p.cyl(0.0115, 0.035, (0.045, 0, 0), (0.10, 0.10, 0.11), collide=False, axis="X")
_ap = 0.0115 * math.cos(math.pi / 8)
p.box((0.13, 2 * _ap, 2 * _ap), rgb=(0.06, 0.06, 0.07), visible=False)
p.box((0.13, 2 * _ap, 2 * _ap), rgb=(0.06, 0.06, 0.07), visible=False, rot_x=math.pi / 4)
p.save()
p = Prop("hand_towel", 0.02, friction=1.0)       # D4 Case 6 distractor: small folded white hand towel (rigid), origin at centre
p.box((0.16, 0.11, 0.012), rgb=(0.96, 0.94, 0.86), rough=0.95)
for k in range(5):
    p.box((0.002, 0.11, 0.0008), (-0.06 + 0.03 * k, 0, 0.0063), (0.88, 0.86, 0.78), collide=False)
p.save()

# ---------------------------------------------------------------- D4 towel: plain triangle-grid mesh (no physics APIs;
# IsaacLab turns it into an FEM surface deformable at spawn). Vertex index = j * NX + i (i along x, j along y).
TOWEL_X, TOWEL_Y, TOWEL_D = 0.30, 0.40, 0.02       # organiser's advice: 400 x 300 mm towel
NX, NY = int(round(TOWEL_X / TOWEL_D)) + 1, int(round(TOWEL_Y / TOWEL_D)) + 1


# Towel colours (linear, for the shader). History: the first values were the photos' sRGB numbers used as linear
# (both towels rendered near-grey and alike); then the photos' colours linearised -- but the photos were taken in
# warm light, and the white towel rendered tan, like cardboard (r10 d4c1). Now: white = ivory, a little warmer and
# brighter than the light grey table; pink = clearly peach-pink, the hue difference between the two photos kept.
WHITE_TOWEL, PINK_TOWEL = (0.82, 0.80, 0.72), (0.86, 0.52, 0.42)


def towel(name, fold=0.0, color=WHITE_TOWEL, size=(TOWEL_X, TOWEL_Y), grid=(NX, NY)):
    """Author a flat textile mesh or the historical D4 folded corner."""
    length_x, length_y = size
    nx, ny = grid
    st = Usd.Stage.CreateNew(str(OUT / f"{name}.usd"))
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(st, "/World")
    st.SetDefaultPrim(root.GetPrim())
    pts = []
    for j in range(ny):
        for i in range(nx):
            x, y, z = -length_x / 2 + i * length_x / (nx - 1), -length_y / 2 + j * length_y / (ny - 1), 0.0
            u, v = x + length_x / 2, length_y / 2 - y          # distances from the near-left corner
            if fold and u + v < fold:                         # reflect across u + v = fold, lay on top
                u, v = fold - v, fold - u
                x, y, z = u - length_x / 2, length_y / 2 - v, 0.006
            pts.append(Gf.Vec3f(x, y, z))
    tris = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            a, b, c, d = j * nx + i, j * nx + i + 1, (j + 1) * nx + i + 1, (j + 1) * nx + i
            tris += ([a, b, c, a, c, d] if (i + j) % 2 == 0 else [a, b, d, b, c, d])
    m = UsdGeom.Mesh.Define(st, "/World/towel")
    m.CreatePointsAttr(pts)
    m.CreateFaceVertexIndicesAttr(tris)
    m.CreateFaceVertexCountsAttr([3] * (len(tris) // 3))
    m.CreateSubdivisionSchemeAttr("none")
    m.CreateDoubleSidedAttr(True)
    m.CreateExtentAttr([(-length_x / 2, -length_y / 2, 0), (length_x / 2, length_y / 2, 0.006)])
    m.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    mat = UsdShade.Material.Define(st, "/World/Looks/towel_cloth")
    sh = UsdShade.Shader.Define(st, "/World/Looks/towel_cloth/Shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.95)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(m.GetPrim())
    UsdShade.MaterialBindingAPI(m.GetPrim()).Bind(mat)
    st.GetRootLayer().Save()
    print("wrote", OUT / f"{name}.usd", f"grid {nx}x{ny}, {len(tris) // 3} triangles")


towel("towel")
towel("towel_folded", fold=0.12)
towel("towel_pink", color=PINK_TOWEL)
towel("towel_d5_white", size=D5_SIZE, grid=D5_GRID)
towel("towel_d5_pink", color=PINK_TOWEL, size=D5_SIZE, grid=D5_GRID)

"""Scene builder: table + props for the five demos (sizes from the submission's measurements).

World frame = robot base frame: x forward, y left, z up. Tabletop at z = TABLE_Z.
"""
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROBOT_XML = os.path.join(HERE, "..", "robot", "quanta.xml")
TABLE_Z = 0.75
TABLE_X0, TABLE_X1 = 0.30, 1.15      # near / far edge
TABLE_Y = 0.70                         # half width
TABLE_RGBA = "0.24 0.40 0.22 1"        # olive-green tabletop as in the prop photos

# colours (approximate photo colours, linear-ish RGB for rendering)
C = {
    "tape_red": "0.80 0.05 0.25 1", "tape_black": "0.06 0.06 0.07 1",
    "tape_dirty_yellow": "0.86 0.70 0.50 1", "tape_purple": "0.45 0.12 0.62 1",
    "cube_red": "0.92 0.18 0.14 1", "cube_yellow": "0.98 0.82 0.05 1",
    "cube_green": "0.55 0.92 0.10 1", "cube_blue": "0.35 0.60 0.95 1",
    "plate_blue": "0.35 0.72 0.88 1", "plate_red": "0.92 0.10 0.18 1",
    "plate_yellow": "0.98 0.84 0.05 1", "plate_pink": "0.98 0.70 0.72 1",
    "box": "0.70 0.55 0.38 1", "towel_white": "0.96 0.94 0.86 1",
    "towel_pink": "0.98 0.80 0.74 1",
}
# colour-sequence card bars (from submission/photos/*颜色顺序.png)
CARD = {
    "tape": ["1 0 0 1", "0 0 0 1", "0.839 0.627 0.114 1", "0.439 0.188 0.627 1"],
    "cube": ["1 0 0 1", "1 1 0 1", "0 0.69 0.314 1", "0 0.69 0.941 1"],
    "towel": ["1 1 1 1", "1 0.6 0.6 1"],
}


def _f(v):
    return " ".join(f"{x:.5g}" for x in v)


def _quat_z(yaw):
    return f"{np.cos(yaw / 2):.6f} 0 0 {np.sin(yaw / 2):.6f}"


def table():
    h = 0.015
    cx, cy = (TABLE_X0 + TABLE_X1) / 2, 0
    s = f"""
    <body name="table" pos="{cx} {cy} {TABLE_Z - h}">
      <geom name="tabletop" type="box" size="{(TABLE_X1 - TABLE_X0) / 2} {TABLE_Y} {h}" rgba="{TABLE_RGBA}"
            friction="0.8 0.01 0.001" material="table_mat"/>"""
    for sx in (-1, 1):
        for sy in (-1, 1):
            if sx < 0:
                continue  # front legs only at the far side: robot base slides under the near edge
            s += f"""
      <geom type="box" size="0.025 0.025 {(TABLE_Z - h) / 2}" pos="{sx * ((TABLE_X1 - TABLE_X0) / 2 - 0.04)} {sy * (TABLE_Y - 0.04)} {-(TABLE_Z - h) / 2 - h}" rgba="0.5 0.5 0.5 1"/>"""
    s += "\n    </body>"
    return s


def tape(name, pos, width=0.02, yaw=0.0):
    """Satin ribbon roll lying flat: outer D 9 cm, paper core visible on top."""
    hh = width / 2
    return f"""
    <body name="{name}" pos="{pos[0]} {pos[1]} {TABLE_Z + hh + 0.0005}" quat="{_quat_z(yaw)}">
      <freejoint/>
      <geom name="{name}" type="cylinder" size="0.045 {hh}" rgba="{C[name]}" mass="0.06"
            friction="1.0 0.01 0.001" condim="4" material="satin"/>
      <geom type="cylinder" size="0.029 0.0004" pos="0 0 {hh}" rgba="0.95 0.94 0.92 1" contype="0" conaffinity="0" mass="0"/>
      <geom type="cylinder" size="0.029 0.0004" pos="0 0 {-hh}" rgba="0.95 0.94 0.92 1" contype="0" conaffinity="0" mass="0"/>
      <geom type="cylinder" size="0.004 0.0006" pos="0 0 {hh}" rgba="0.55 0.55 0.55 1" contype="0" conaffinity="0" mass="0"/>
    </body>"""


def cube(name, pos, yaw=0.0):
    a = 0.0125
    return f"""
    <body name="{name}" pos="{pos[0]} {pos[1]} {TABLE_Z + a + 0.0005}" quat="{_quat_z(yaw)}">
      <freejoint/>
      <geom name="{name}" type="box" size="{a} {a} {a}" rgba="{C[name]}" mass="0.006"
            friction="1.2 0.01 0.001" condim="4"/>
    </body>"""


def plate(name, pos):
    """Paper plate: D 18 cm, H 1.2 cm, flat bottom D ~12 cm, sloped rim."""
    s = f"""
    <body name="{name}" pos="{pos[0]} {pos[1]} {TABLE_Z + 0.001}">
      <freejoint/>
      <geom name="{name}" type="cylinder" size="0.062 0.001" rgba="{C[name]}" mass="0.006" friction="0.9 0.01 0.001"/>"""
    n = 28
    for i in range(n):
        a = 2 * np.pi * i / n
        r = 0.076
        s += f"""
      <geom type="box" size="0.0145 {2 * np.pi * r / n / 2 + 0.001:.4f} 0.0008" pos="{r * np.cos(a):.4f} {r * np.sin(a):.4f} 0.0055"
            euler="0 {-np.arctan2(0.011, 0.028):.4f} {a:.4f}" rgba="{C[name]}" mass="0.0002"/>"""
    s += "\n    </body>"
    return s


def storage_box(pos, yaw=0.0, name="box"):
    """Brown corrugated box, outer 25 x 18 x 7.5 cm, wall 4 mm, open top."""
    L, W, H, t = 0.25, 0.18, 0.075, 0.004
    col = C["box"]
    return f"""
    <body name="{name}" pos="{pos[0]} {pos[1]} {TABLE_Z}" quat="{_quat_z(yaw)}">
      <freejoint/>
      <geom name="{name}_bottom" type="box" size="{L / 2} {W / 2} {t / 2}" pos="0 0 {t / 2}" rgba="{col}" mass="0.28" material="cardboard"/>
      <geom name="{name}_wall_xp" type="box" size="{t / 2} {W / 2} {H / 2}" pos="{L / 2 - t / 2} 0 {H / 2}" rgba="{col}" mass="0.03" material="cardboard"/>
      <geom name="{name}_wall_xn" type="box" size="{t / 2} {W / 2} {H / 2}" pos="{-L / 2 + t / 2} 0 {H / 2}" rgba="{col}" mass="0.03" material="cardboard"/>
      <geom name="{name}_wall_yp" type="box" size="{L / 2} {t / 2} {H / 2}" pos="0 {W / 2 - t / 2} {H / 2}" rgba="{col}" mass="0.03" material="cardboard"/>
      <geom name="{name}_wall_yn" type="box" size="{L / 2} {t / 2} {H / 2}" pos="0 {-W / 2 + t / 2} {H / 2}" rgba="{col}" mass="0.03" material="cardboard"/>
    </body>"""


def battery(pos, yaw=0.0, name="battery"):
    """Size-D cell lying on its side: D 3.23 cm, L 5.9 cm (black body, gold cap)."""
    r, hl = 0.01615, 0.0295
    q = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
    # lie along local x: rotate cylinder axis (z) to x
    return f"""
    <body name="{name}" pos="{pos[0]} {pos[1]} {TABLE_Z + r + 0.0005}" quat="{_f(q)}">
      <freejoint/>
      <geom name="{name}" type="cylinder" size="{r} {hl}" euler="0 1.5708 0" rgba="0.08 0.08 0.08 1" mass="0.14"
            friction="0.8 0.01 0.001" condim="4"/>
      <geom type="cylinder" size="{r + 0.0003} 0.008" pos="{hl - 0.008} 0 0" euler="0 1.5708 0" rgba="0.85 0.65 0.20 1" contype="0" conaffinity="0" mass="0"/>
      <geom type="cylinder" size="0.005 0.001" pos="{hl + 0.001} 0 0" euler="0 1.5708 0" rgba="0.8 0.8 0.8 1" contype="0" conaffinity="0" mass="0"/>
    </body>"""


def bottle(pos, name="bottle"):
    """Empty 220 g lactic drink bottle: D 5 cm, H 14.5 cm, white with green print."""
    return f"""
    <body name="{name}" pos="{pos[0]} {pos[1]} {TABLE_Z}">
      <freejoint/>
      <geom name="{name}" type="cylinder" size="0.025 0.035" pos="0 0 0.035" rgba="0.95 0.95 0.93 1" mass="0.012" friction="0.9 0.01 0.001" condim="4"/>
      <geom type="cylinder" size="0.0255 0.012" pos="0 0 0.045" rgba="0.30 0.62 0.32 1" contype="0" conaffinity="0" mass="0"/>
      <geom type="cylinder" size="0.021 0.018" pos="0 0 0.088" rgba="0.95 0.95 0.93 1" mass="0.003"/>
      <geom type="cylinder" size="0.023 0.012" pos="0 0 0.118" rgba="0.95 0.95 0.93 1" mass="0.002"/>
      <geom type="cylinder" size="0.018 0.008" pos="0 0 0.137" rgba="0.80 0.80 0.80 1" mass="0.001"/>
    </body>"""


def card_box(pos, yaw=0.0, name="card_box"):
    """Playing-card box lying flat: 9 x 5.8 x 1.8 cm."""
    return f"""
    <body name="{name}" pos="{pos[0]} {pos[1]} {TABLE_Z + 0.009 + 0.0005}" quat="{_quat_z(yaw)}">
      <freejoint/>
      <geom name="{name}" type="box" size="0.045 0.029 0.009" rgba="0.93 0.92 0.88 1" mass="0.10" friction="0.8 0.01 0.001" condim="4"/>
      <geom type="box" size="0.036 0.022 0.0003" pos="0 0 0.009" rgba="0.20 0.25 0.55 1" contype="0" conaffinity="0" mass="0"/>
      <geom type="box" size="0.012 0.008 0.0004" pos="-0.012 0.004 0.009" rgba="0.75 0.15 0.15 1" contype="0" conaffinity="0" mass="0"/>
    </body>"""


def tissue(pos, yaw=0.0, name="tissue"):
    """Pocket tissue pack: 7.3 x 5.4 x 2 cm, blue."""
    return f"""
    <body name="{name}" pos="{pos[0]} {pos[1]} {TABLE_Z + 0.01 + 0.0005}" quat="{_quat_z(yaw)}">
      <freejoint/>
      <geom name="{name}" type="box" size="0.0365 0.027 0.01" rgba="0.12 0.30 0.80 1" mass="0.03" friction="1.0 0.01 0.001" condim="4"/>
      <geom type="box" size="0.03 0.007 0.0003" pos="0 0 0.01" rgba="0.55 0.80 0.95 1" contype="0" conaffinity="0" mass="0"/>
    </body>"""


def color_card(kind, pos, bar=(0.030, 0.008), yaw=0.0):
    """Small colour-sequence slip in a corner. Bars listed top->bottom; 'top' = far edge."""
    cols = CARD[kind]
    n = len(cols)
    s = f"""
    <body name="card" pos="{pos[0]} {pos[1]} {TABLE_Z + 0.0004}" quat="{_quat_z(yaw)}">"""
    for i, c in enumerate(cols):
        x = (n / 2 - i - 0.5) * bar[1] * 2
        s += f"""
      <geom name="card_bar{i}" type="box" size="{bar[1]} {bar[0]} 0.0004" pos="{x:.4f} 0 0" rgba="{c}" contype="0" conaffinity="0"/>"""
    s += "\n    </body>"
    return s


def towel(name, pos, dims=(0.34, 0.72), spacing=0.03, z=0.004, radius=0.006):
    """Cotton towel (72 x 34 cm) as a 2-D flex grid; dims = (x-extent, y-extent).

    Vertex (ix, iy) is body f"{name}_{ix * ny + iy}"; corners: 0, ny-1, (nx-1)*ny, nx*ny-1."""
    nx, ny = int(round(dims[0] / spacing)) + 1, int(round(dims[1] / spacing)) + 1
    sx, sy = dims[0] / (nx - 1), dims[1] / (ny - 1)
    return f"""
    <flexcomp name="{name}" type="grid" count="{nx} {ny} 1" spacing="{sx:.5f} {sy:.5f} 0.02"
              pos="{pos[0]} {pos[1]} {TABLE_Z + z}" radius="{radius}" dim="2" mass="0.12" rgba="{C[name]}">
      <contact condim="3" solref="0.004 1" solimp="0.95 0.99 0.0001" selfcollide="auto" friction="0.5 0.01 0.001"
               contype="4" conaffinity="5"/>
      <edge equality="true" damping="0.001"/>
    </flexcomp>""", (nx, ny)


ASSETS = """
    <texture name="grid_floor" type="2d" builtin="checker" rgb1="0.55 0.55 0.57" rgb2="0.50 0.50 0.52" width="512" height="512"/>
    <material name="floor_mat" texture="grid_floor" texrepeat="8 8" reflectance="0.05"/>
    <texture name="table_tex" type="2d" builtin="flat" rgb1="0.24 0.40 0.22" width="64" height="64" random="0.04" mark="random" markrgb="0.27 0.44 0.25"/>
    <material name="table_mat" texture="table_tex" texrepeat="6 6" reflectance="0.15" specular="0.4"/>
    <material name="satin" reflectance="0.05" specular="0.8" shininess="0.8"/>
    <material name="cardboard" specular="0.05" shininess="0.1"/>
"""


def build(objects_xml, extra_world="", extra_top=""):
    with open(ROBOT_XML) as f:
        robot = f.read()
    robot = robot.replace("<compiler", '<compiler meshdir="' + os.path.join(HERE, "..", "robot") + '"', 1)
    robot = robot.replace('meshdir="."', "", 1)
    header = f"""
  <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10" noslip_iterations="2"/>
  <visual><global offwidth="1280" offheight="960"/><quality shadowsize="4096"/>
          <headlight ambient="0.28 0.28 0.28" diffuse="0.38 0.38 0.38" specular="0.05 0.05 0.05"/></visual>
  {extra_top}"""
    world = f"""
    <light pos="0.6 0.3 2.6" dir="0 -0.1 -1" diffuse="0.55 0.55 0.55" castshadow="true"/>
    <light pos="1.5 1.0 2.0" dir="-0.5 -0.4 -1" diffuse="0.25 0.25 0.25" castshadow="false"/>
    <geom name="floor" type="plane" size="4 4 0.1" material="floor_mat"/>
    {table()}
    {objects_xml}
    {extra_world}
"""
    robot = robot.replace("<asset>", "<asset>" + ASSETS, 1)
    robot = robot.replace("<worldbody>", "<worldbody>" + world, 1)
    robot = robot.replace("<asset>", header + "\n  <asset>", 1)
    return robot

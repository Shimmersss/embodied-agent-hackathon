"""Convert the official Quanta X1 (ex001) URDF export into a controllable MJCF.

Input : robot/ex001_mj.xml  (MuJoCo export of the SDK URDF, meshes decimated)
Output: robot/quanta.xml    (robot only; task scenes are added by qx/scene.py)

Changes vs. the URDF:
  - wheels, lift and gripper-motor joints removed (lift fixed at LIFT metres);
  - head yaw/pitch and both 6-DOF arms get position actuators (URDF effort limits);
  - finger pads (box geoms) added for contact; all URDF meshes are visual only;
  - right finger is coupled to the left finger (parallel gripper, one actuator);
  - TCP site between the finger pads, head RGB-D camera on the colour frame.
"""
import sys
import xml.etree.ElementTree as ET

LIFT = 0.59          # shoulder 0.20 m above a 0.75 m table (see submission/reachability)
SRC, DST = "robot/ex001_mj.xml", "robot/quanta.xml"

tree = ET.parse(SRC)
root = tree.getroot()
wb = root.find("worldbody")
parent = {c: p for p in root.iter() for c in p}


def body(name):
    return next(b for b in root.iter("body") if b.get("name") == name)


# --- remove joints that are not controlled ---------------------------------
for jn in ["right_wheel_joint", "left_wheel_joint", "lift_joint",
           "left_arm_gripper", "right_arm_gripper"]:
    j = next(j for j in root.iter("joint") if j.get("name") == jn)
    parent[j].remove(j)
lift = body("lift_link")
lift.set("pos", f"-0.0385 0 {0.36 + LIFT}")

# --- all URDF meshes: visual only, dark grey/white like the real robot ------
for g in root.iter("geom"):
    g.set("contype", "0"); g.set("conaffinity", "0"); g.set("group", "1")
    if g.get("mesh", "").startswith("arm_link") or g.get("mesh", "").startswith("gripper"):
        g.set("rgba", "0.82 0.83 0.85 1")
    elif g.get("mesh", "") in ("chassis_base_link", "lift_link"):
        g.set("rgba", "0.93 0.93 0.94 1")

# --- arms: gravity compensation, pads, TCP ----------------------------------
for side in ("left", "right"):
    for k in range(1, 7):
        body(f"{side}_arm_link{k}").set("gravcomp", "1")
    gb = body(f"{side}_arm_gripper_base_link")
    gb.set("gravcomp", "1")
    for b in gb.iter("body"):
        b.set("gravcomp", "1")
    # collision proxy for the gripper housing (keeps it out of objects)
    ET.SubElement(gb, "geom", name=f"{side}_palm", type="box", pos="0.045 0 0",
                  size="0.045 0.035 0.028", rgba="0 0 0 0", contype="2", conaffinity="1",
                  group="3", mass="0")
    ET.SubElement(gb, "site", name=f"{side}_tcp", pos="0.150 0 0", size="0.004",
                  rgba="1 0 0 0", group="4")
    ET.SubElement(gb, "site", name=f"{side}_tip", pos="0.163 0 0", size="0.003",
                  rgba="0 1 0 0", group="4")
    # pads: left finger sits on +y, right finger on -y (inner faces at y=+-q)
    for fn, sgn in (("left", 1), ("right", -1)):
        fb = body(f"{side}_arm_gripper_{fn}_link")
        zoff = 0.018 if fn == "left" else -0.018
        ET.SubElement(fb, "geom", name=f"{side}_pad_{fn}", type="box",
                      pos=f"0.062 {sgn * 0.004} {zoff}", size="0.020 0.004 0.011",
                      rgba="0.2 0.2 0.2 0", friction="1.6 0.02 0.001", condim="4",
                      solref="0.004 1", solimp="0.95 0.99 0.001", priority="1",
                      contype="2", conaffinity="1", group="3", mass="0.01")

# --- head camera (colour frame: x forward, z up) ----------------------------
cf = body("camera_head_front_color_frame")
ET.SubElement(cf, "camera", name="head", pos="0 0 0", xyaxes="0 -1 0 0 0 1", fovy="62")
for side in ("left", "right"):
    gc = body(f"{side}_arm_gripper_camera_color_frame")
    ET.SubElement(gc, "camera", name=f"{side}_wrist", xyaxes="-1 0 0 0 -1 0", fovy="70")

# --- actuators / equality -----------------------------------------------------
act = ET.SubElement(root, "actuator")
ET.SubElement(act, "position", name="head_yaw", joint="head_yaw_joint", kp="40", dampratio="1",
              ctrlrange="-1.5708 1.5708", forcerange="-9 9")
ET.SubElement(act, "position", name="head_pitch", joint="head_pitch_joint", kp="40", dampratio="1",
              ctrlrange="-0.1745 1.2217", forcerange="-9 9")
for side in ("left", "right"):
    for k in range(1, 7):
        big = k <= 3
        ET.SubElement(act, "position", name=f"{side}_j{k}", joint=f"{side}_arm_joint{k}",
                      kp="600" if big else "150", dampratio="1",
                      forcerange="-30 30" if big else "-9 9", inheritrange="1")
    ET.SubElement(act, "position", name=f"{side}_grip", joint=f"{side}_arm_gripper_left_joint",
                  kp="400", dampratio="1", ctrlrange="-0.03 0.04875", forcerange="-15 15")
for old in root.findall("equality"):
    root.remove(old)
eq = ET.SubElement(root, "equality")
for side in ("left", "right"):
    ET.SubElement(eq, "joint", joint1=f"{side}_arm_gripper_right_joint",
                  joint2=f"{side}_arm_gripper_left_joint", polycoef="0 -1 0 0 0",
                  solref="0.005 1")

# finger joints: armature + damping for stable squeezing
for j in root.iter("joint"):
    n = j.get("name", "")
    if "gripper" in n:
        j.set("armature", "0.01"); j.set("damping", "5")
    elif "arm_joint" in n:
        j.set("armature", "0.05"); j.set("damping", "1")
    elif "head" in n:
        j.set("armature", "0.01"); j.set("damping", "0.5")

root.find("compiler").set("meshdir", ".")
tree.write(DST)
print("wrote", DST)

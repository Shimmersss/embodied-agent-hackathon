"""Generate X2Real scene/task/suite YAML for 石大极客队 D1-D3 (Quanta X1, robot at origin, table top 0.75).

Layouts are kept inside the measured top-down reach of Quanta X1 at lift 0.379
(x 0.36-0.52 m, |y| <= 0.28 m, TCP z <= 0.86 m). Writes into ./defination/.
"""
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "defination"
(ROOT / "shida").mkdir(parents=True, exist_ok=True)
TZ = 0.75
HDR = (ROOT / "_suite_header.yaml").read_text()


def q(yaw):
    return [0.0, 0.0, round(math.sin(yaw / 2), 5), round(math.cos(yaw / 2), 5)]


# id: (asset, x, y, z_origin, yaw, tags)
LAYOUTS = {
    "d3": {
        "instr": "Stack the cubes on the pink plate in the card's colour order from bottom to top - red, yellow, green, blue.",
        "goal": "Stack four cubes on the pink plate in the colour order shown on the card.",
        "objects": {
            "cube_red": ("shida_cube_red", 0.44, 0.20, TZ + 0.0135, 0.5, ["block"]),
            "cube_yellow": ("shida_cube_yellow", 0.50, 0.23, TZ + 0.0135, -0.3, ["block"]),
            "cube_green": ("shida_cube_green", 0.44, -0.20, TZ + 0.0135, 0.2, ["block"]),
            "cube_blue": ("shida_cube_blue", 0.50, -0.23, TZ + 0.0135, 0.7, ["block"]),
            "plate_pink": ("shida_plate_pink", 0.385, 0.0, TZ + 0.002, 0.0, ["plate"]),
            "card": ("shida_card_cube", 0.62, 0.32, TZ + 0.0002, 0.0, ["card"]),
        },
        "episode_s": 480,
    },
    "d1": {
        "instr": "Put the tape rolls into the brown box in the card's colour order from top to bottom - red, black, earth yellow, purple.",
        "goal": "Pick the four tape rolls into the box in the order shown on the card.",
        "objects": {
            "tape_red": ("shida_tape_red", 0.43, 0.27, TZ + 0.0105, 0.0, ["tape"]),
            "tape_purple": ("shida_tape_purple", 0.53, 0.20, TZ + 0.013, 0.0, ["tape"]),
            "tape_black": ("shida_tape_black", 0.43, -0.27, TZ + 0.0105, 0.0, ["tape"]),
            "tape_dirty_yellow": ("shida_tape_dirty_yellow", 0.53, -0.20, TZ + 0.0105, 0.0, ["tape"]),
            "box": ("shida_storage_box", 0.42, 0.0, TZ + 0.0005, math.pi / 2, ["box"]),
            "card": ("shida_card_tape", 0.62, 0.34, TZ + 0.0002, 0.0, ["card"]),
        },
        "episode_s": 480,
    },
    "d4": {
        "instr": "Lift the towel off the items and leave it on one side of the table, then put all four items (red tape, playing-card box, battery, tissue pack) into the brown box.",
        "goal": "Uncover the four items hidden under the towel and store them in the box.",
        "objects": {
            "card_box": ("shida_card_box", 0.38, 0.02, TZ + 0.0095, 0.0, ["box"]),
            "tape_red": ("shida_tape_red", 0.48, 0.02, TZ + 0.0105, 0.0, ["tape"]),
            "tissue": ("shida_tissue", 0.38, -0.10, TZ + 0.0105, 0.0, ["tissue"]),
            "battery": ("shida_battery", 0.48, -0.10, TZ + 0.0172, 0.0, ["battery"]),
            "box": ("shida_storage_box", 0.43, -0.27, TZ + 0.0005, 0.0, ["box"]),
            "towel": ("shida_towel", 0.43, -0.03, TZ + 0.05, 0.0, ["cloth", "towel"]),
        },
        "episode_s": 480,
        "gpu": True,
    },
    "d2": {
        "instr": "Sort the desk trash onto the plates by category: recyclables (drink bottle, card box) on the blue plate, hazardous (battery) on the red plate, other (tissue pack) on the yellow plate. Keep the bottle upright.",
        "goal": "Sort four items onto the three category plates.",
        "objects": {
            "bottle": ("shida_bottle", 0.37, 0.15, TZ + 0.0005, 0.0, ["bottle"]),
            "card_box": ("shida_card_box", 0.37, 0.30, TZ + 0.0095, 0.5, ["box"]),
            "battery": ("shida_battery", 0.37, -0.09, TZ + 0.0172, -0.6, ["battery"]),
            "tissue": ("shida_tissue", 0.37, -0.28, TZ + 0.0105, 0.3, ["tissue"]),
            "plate_blue": ("shida_plate_blue", 0.52, 0.20, TZ + 0.002, 0.0, ["plate"]),
            "plate_red": ("shida_plate_red", 0.52, 0.0, TZ + 0.002, 0.0, ["plate"]),
            "plate_yellow": ("shida_plate_yellow", 0.52, -0.20, TZ + 0.002, 0.0, ["plate"]),
        },
        "episode_s": 480,
    },
}


def zone(name, obj, ref, xy, z, vel=0.05, steps=15, latch=True, footprint=False):
    s = f"""          - {name}:
              _func: object_position_in_zone
              object_cfg: {obj}
              reference_cfg: {ref}
"""
    if footprint:
        s += "              reference_footprint_zone: true\n              xy_inset_ratio: 0.05\n"
    else:
        s += f"              x_range: [{-xy}, {xy}]\n              y_range: [{-xy}, {xy}]\n"
    s += f"""              z_range: [{z[0]:.4f}, {z[1]:.4f}]
              velocity_threshold: {vel}
              consecutive_steps: {steps}
"""
    if latch:
        s += "              _latch: true\n"
    return s


def stages(demo):
    """[(stage_id, label, success_terms_yaml)]"""
    if demo == "d3":
        out = []
        for k, c in enumerate(["cube_red", "cube_yellow", "cube_green", "cube_blue"], 1):
            z = 0.003 + 0.0125 + 0.025 * (k - 1)
            out.append((f"layer{k}", f"layer {k}: {c} stacked", zone(f"{c}_on_layer{k}", c, "plate_pink", 0.045, (z - 0.01, z + 0.01))))
        keep = "".join(zone(f"{c}_still_layer{k}", c, "plate_pink", 0.045, (0.0055 + 0.025 * k, 0.0255 + 0.025 * k), steps=1, latch=False)
                       for k, c in enumerate(["cube_red", "cube_yellow", "cube_green", "cube_blue"]))
        return out, keep
    if demo == "d1":
        out = []
        for k, t in enumerate(["tape_red", "tape_black", "tape_dirty_yellow", "tape_purple"], 1):
            out.append((f"tape{k}", f"{t} in box", zone(f"{t}_in_box", t, "box", 0, (-0.01, 0.10), footprint=True)))
        keep = "".join(zone(f"{t}_still_in_box", t, "box", 0, (-0.01, 0.10), steps=1, latch=False, footprint=True)
                       for t in ["tape_red", "tape_black", "tape_dirty_yellow", "tape_purple"])
        return out, keep
    if demo == "d4":
        items = ["tape_red", "card_box", "battery", "tissue"]
        clear = f"""          - towel_clear_of_items:
              _func: shida_terms.towel_clear_of_items
              cloth_name: towel
              item_names: {items}
              radius: 0.05
              z_above: 0.04
              _latch: true
"""
        out = [("towel_off", "towel lifted off all items", clear)]
        for it in items[:-1]:
            out.append((f"{it}_boxed", f"{it} in box", zone(f"{it}_in_box", it, "box", 0, (-0.01, 0.10), footprint=True)))
        final = "".join(zone(f"{it}_in_box_final", it, "box", 0, (-0.01, 0.10), footprint=True) for it in items)
        final += clear.replace("towel_clear_of_items:", "towel_still_clear:")
        out.append((f"{items[-1]}_boxed_all_kept", f"{items[-1]} in box; all four in box, towel off", final))
        return out, None
    if demo == "d2":
        out = [
            ("bottle", "bottle upright on blue plate", zone("bottle_on_blue_upright", "bottle", "plate_blue", 0.07, (-0.004, 0.015))),
            ("card_box", "card box on blue plate", zone("card_box_on_blue", "card_box", "plate_blue", 0.07, (0.0, 0.03))),
            ("battery", "battery on red plate", zone("battery_on_red", "battery", "plate_red", 0.07, (0.005, 0.04))),
            ("tissue", "tissue on yellow plate", zone("tissue_on_yellow", "tissue", "plate_yellow", 0.07, (0.0, 0.03))),
        ]
        keep = (zone("bottle_still_upright", "bottle", "plate_blue", 0.07, (-0.004, 0.015), steps=1, latch=False)
                + zone("card_box_still_on_blue", "card_box", "plate_blue", 0.07, (0.0, 0.03), steps=1, latch=False)
                + zone("battery_still_on_red", "battery", "plate_red", 0.07, (0.005, 0.04), steps=1, latch=False)
                + zone("tissue_still_on_yellow", "tissue", "plate_yellow", 0.07, (0.0, 0.03), steps=1, latch=False))
        return out, keep


def write(demo):
    L = LAYOUTS[demo]
    objs = "".join(f"- {{id: {i}, asset: {{type: asset_id, id: {a}}}, semantic_tags: {tags}}}\n"
                   for i, (a, x, y, z, yaw, tags) in L["objects"].items())
    objs = "- {id: table, asset: {type: asset_id, id: shida_table}, semantic_tags: [table]}\n" + objs
    nodes = "    table:\n      object: table\n      placement: {type: pose, poses: [{id: fixed, position: [0.725, 0.0, 0.0], orientation: [0.0, 0.0, 0.0, 1.0]}]}\n"
    for i, (a, x, y, z, yaw, tags) in L["objects"].items():
        nodes += f"    {i}:\n      object: {i}\n      placement: {{type: pose, poses: [{{id: fixed, position: [{x}, {y}, {round(z, 4)}], orientation: {q(yaw)}}}]}}\n"
    (ROOT / "shida" / f"{demo}_scene.yaml").write_text(f"""# 石大极客队 {demo.upper()} — Quanta X1 tabletop scene (generated by gen_tasks.py)
definition:
  scene_type: shida_{demo}_scene
  seed: 42
  nums: 1
  sim_fps: 240
  render_decremental: 8
  simulation_decimation: 4
  metadata: {{name: shida_{demo}, split: id, semantic_goal: "{L['goal']}"}}
render_settings: {{gen_method: 0, tags: green_booth}}
background:
  id: booth
  asset: {{type: asset_id, id: shida_green_booth}}
  asset_module: shida_assets
  pose: {{position: [0.0, 0.0, 0.0], orientation: [0.0, 0.0, 0.0, 1.0]}}
objects:
{objs}layout:
  surfaces:
    tabletop:
      type: manual
      shape: rectangle
      frame: world
      center: [0.725, 0.0, 0.75]
      x_axis: [1.0, 0.0, 0.0]
      y_axis: [0.0, 1.0, 0.0]
      normal: [0.0, 0.0, 1.0]
      bounds: {{x: [-0.425, 0.425], y: [-0.7, 0.7]}}
  nodes:
{nodes}""")
    instr = L["instr"]
    first_obj = [k for k in L["objects"] if k != "card"][-1]
    (ROOT / "shida" / f"{demo}_stage_base.yaml").write_text(f"""direct_task_generator:
  definition:
    task_type: shida_{demo}_stage_base
    episode_length_s: 3600.0
    max_steps_per_episode: 100000
    prompt: "{instr}"
  component_sections:
    instruction_component: {{instruction: "{instr}", topic: shida_{demo}}}
    termination_component: {{terms: {{mdp.time_out: {{time_out: true}}}}}}
    event_component: {{terms: {{mdp.reset_scene_to_default: {{mode: reset, reset_joint_targets: true}}}}}}
    viewer_component: {{terms: {{look_at_object: {{lookat_object: {first_obj}, offset: [-1.0, 0.0, 1.0]}}}}}}
""")
    st, keep = stages(demo)
    for sid, label, terms in st:
        (ROOT / "shida" / f"{demo}_{sid}.yaml").write_text(f"""include: shida/{demo}_stage_base.yaml
direct_task_generator:
  definition: {{task_type: shida_{demo}_{sid}, stage_timeout_steps: 9000}}
  component_sections:
    termination_component:
      terms:
        success:
          terms:
{terms}    log_component: {{entries: {{progress: {{trigger: success, value: "{label}"}}}}}}
""")
    if keep:
      (ROOT / "shida" / f"{demo}_retract.yaml").write_text(f"""include: shida/{demo}_stage_base.yaml
direct_task_generator:
  definition: {{task_type: shida_{demo}_retract, stage_success_min_steps: 0, stage_timeout_steps: 9000}}
  component_sections:
    termination_component:
      terms:
        success:
          terms:
          - arms_retracted:
              _func: articulation_joints_near_default
              asset_cfg: robot
              joint_names: [left_arm_joint1, left_arm_joint2, left_arm_joint3, left_arm_joint4, left_arm_joint5, left_arm_joint6,
                            right_arm_joint1, right_arm_joint2, right_arm_joint3, right_arm_joint4, right_arm_joint5, right_arm_joint6]
              atol: 0.3
              consecutive_steps: 10
{keep}    log_component: {{entries: {{progress: {{trigger: success, value: "arms home, result kept"}}}}}}
""")
    ids = [sid for sid, _, _ in st] + (["retract"] if keep else [])
    nodes = "".join(f"  - {{id: {sid}, include: shida/{demo}_{sid}.yaml, score: 2}}\n" for sid in ids)
    edges = "".join(f"  - {{src: {a}, dst: {b}}}\n" for a, b in zip(ids, ids[1:]))
    (ROOT / "shida" / f"{demo}_task.yaml").write_text(f"""# 石大极客队 {demo.upper()} task (generated by gen_tasks.py): {len(ids)} sequential stages x 2 pts = 10.
graph_task_generator:
  definition:
    task_type: shida_{demo}
    episode_length_s: {L['episode_s']}.0
    max_steps_per_episode: 100000
    prompt: "{instr}"
    component_sections:
      instruction_component: {{instruction: "{instr}", topic: shida_{demo}}}
      log_component: {{entries: {{instruction_text: {{trigger: enter, value: "{instr}"}}}}}}
      overlay_component:
        evaluation: true
        entries:
        - {{log_key: instruction_text, label: Instruction, font_size: 22}}
  nodes:
{nodes}  edges:
{edges}""")
    sec = L["episode_s"]
    hdr = HDR.replace("include: runtime/solver/physx_cpu_async.yaml", "include: shida/physx_gpu.yaml") if L.get("gpu") else HDR
    (ROOT / f"shida_{demo}_suite.yaml").write_text(hdr + f"""robot_orders:
- robot_generator:
    include: robot/ex001_wholebody_g.yaml
    name: EX001-WB-G
    asset_name: ex001
    gripper_variant: G
scene_orders:
- include: shida/{demo}_scene.yaml
task_orders:
- include: shida/{demo}_task.yaml
assembly_orders:
- assembly_generator:
    name: shida_quanta_{demo}_env
    scene_generator_name: shida_{demo}_scene
    robot_generator_name: EX001-WB-G
    task_generator_name: shida_{demo}
    num_envs: 1
rollout:
- env_ref: shida_quanta_{demo}_env
  num_episodes: 1
  episode_length_s: {sec}
  max_steps: {sec * 30}
  num_parallel_envs: 1
  show_evaluation_overlay: true
  planner:
    PolicyPlanner:
      policy_cfg:
        include: shida/policy_wallx_quanta.yaml
output:
- type: benchmark
  save_path: /home/chase/LZX/outputs/shida_{demo}
  report_format: json
  record_video: true
""")
    print("generated", demo)


(ROOT / "shida" / "physx_gpu.yaml").write_text("""# GPU PhysX runtime for the cloth (FEM surface deformable) scene D4. Same solver params as the
# official runtime/solver/physx_cpu_async.yaml; GPU dynamics require synchronous stepping/rendering.
solver: physx
device: cuda:0
cuda_graph: false
diff_ik_device: cuda:0
diff_ik_cuda_graph: false
disable_fabric: false
use_warp_diff_ik: true
physics_step_mode: sync
kit_render_mode: sync
solver_params:
  solver_type: 1
  min_position_iteration_count: 32
  min_velocity_iteration_count: 4
  enable_ccd: true
  fabric_skip: true
""")

for d in ("d1", "d2", "d3", "d4"):
    write(d)

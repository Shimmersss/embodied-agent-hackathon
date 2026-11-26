import math
import json
import sys
from tempfile import TemporaryDirectory
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
with patch.dict("os.environ", {"SHIDA_TRAJ_FILE": "", "SHIDA_SCORE_FILE": "", "SHIDA_AGENT_DONE_FILE": ""}):
    import shida_case_runtime as runtime


class CaseRuntimeTests(unittest.TestCase):
    def test_d4c5_only_awards_recovery_after_the_referee_recovered_the_items(self):
        sc = runtime.shida_score
        case = runtime.shida_cases.CASES["d4c5"]
        objs = {key: spec["pos"] + [0, 0, 0, 1] for key, spec in case["objects"].items() if key != "towel"}
        covered = {"objs": objs, "towel": [[*objs["battery"][:2], sc.TZ + 0.01]], "events": []}
        clear = {**covered, "towel": [[0.40, 0.45, sc.TZ + 0.003]]}
        frames = [covered] * (sc.SETTLE + 1)
        event = {**clear, "i": len(frames), "events": [{"kind": "recover_towel"}]}
        self.assertEqual(sc.score(case, [*frames, clear])["total"], 2.5)
        self.assertEqual(sc.score(case, [*frames, event])["total"], 2.5)
        self.assertEqual(sc.score(case, [*frames, event, covered])["total"], 2.5)
        self.assertEqual(sc.score(case, [*frames, event, covered, clear])["total"], 4.5)

    def test_referee_reopens_only_the_upper_layer_of_the_first_fold(self):
        score = runtime.shida_score
        nx, ny = runtime.shida_cases.D5_GRID
        x, y = np.meshgrid(np.linspace(0.31, 0.65, nx), np.linspace(-0.36, 0.36, ny))
        flat = np.stack((x, y, np.full_like(x, score.TZ + 0.003)), axis=-1)
        folded = flat.copy()
        upper = y > 0
        folded[upper, 1] *= -1
        folded[upper, 2] += 0.006
        nodes = folded.reshape(-1, 3)
        frame = {"towel": nodes.tolist(), "objs": {},
                 "tips": {"left": [0.95, 0.55, 1.20], "right": [0.95, -0.55, 1.20]}}
        frames = [frame] * (score.SETTLE + 3)
        with patch.object(runtime, "CASE", runtime.shida_cases.CASES["d5c5"]), \
             patch.object(runtime, "_write_towel") as write:
            event = runtime._referee(None, frames)
            self.assertEqual(event, {"kind": "open_towel_fold", "towel": "towel"})
            opened = write.call_args.args[1].reshape(folded.shape)
            np.testing.assert_array_equal(opened[~upper], folded[~upper])
            self.assertGreater(opened[upper, 2].max() - score.TZ, 0.14)
            self.assertEqual(score.d5_fold_axes(opened.reshape(-1, 3)), (False, False))
            frame["tips"]["right"] = nodes[0].tolist()
            self.assertIsNone(runtime._referee(None, frames))
            self.assertEqual(write.call_count, 1)

    def test_cube_referee_removes_only_the_first_pair_top_after_stability(self):
        case = runtime.shida_cases.CASES["d3c5"]
        score = runtime.shida_score
        objs = {k: o["pos"] + [0, 0, 0, 1] for k, o in case["objects"].items()}
        base, top = case["cube_order"][:2]
        px, py, pz = objs["plate_pink"][:3]
        first = {base: [px, py + 0.037, pz + 0.0155, 0, 0, 0, 1],
                 top: [px, py + 0.037, pz + 0.0405, 0, 0, 0, 1]}
        tips = {"left": [0.75, 0.55, 1.0], "right": [0.75, -0.55, 1.0]}
        frames = [{"step": i * 32, "objs": objs, "tips": tips} for i in range(score.SETTLE + 1)]
        frames += [{"step": (len(frames) + i) * 32, "objs": objs | first, "tips": tips} for i in range(4)]
        with patch.object(runtime, "CASE", case), patch.object(runtime, "_teleport") as teleport:
            self.assertIsNone(runtime._referee(None, frames[:-1]))
            teleport.assert_not_called()
            self.assertEqual(runtime._referee(None, frames), {"kind": "unstack_pair_top", "cube": top})
            self.assertEqual(teleport.call_args.args[1:], (top, objs[top][:3], objs[top][3:]))

    def test_roll_under_a_displaced_box_is_not_inside(self):
        frame = {"objs": {
            "box": [0.633, -0.105, 0.770, 0, 0, 0, 1],
            "tape_orange": [0.621, -0.129, 0.760, 0, 0, 0, 1],
        }}
        self.assertFalse(runtime.shida_score.in_box(frame, "tape_orange"))
        frame["objs"]["tape_orange"][2] = 0.785
        self.assertTrue(runtime.shida_score.in_box(frame, "tape_orange"))

    def test_home_distance_accounts_for_lift_translation_and_rotation(self):
        sin_half_angle = math.sqrt(0.5)
        world = {
            "lift_link": {"pos": [1, 2, 3], "quat_xyzw": [0, 0, sin_half_angle, sin_half_angle]},
            "_left_ee_ref": {"pos": [1, 0, 0]},
            "_right_ee_ref": {"pos": [1, 0, 0]},
            "left_arm_gripper_base_link": {"pos": [1, 3, 3]},
            "right_arm_gripper_base_link": {"pos": [1, 3.125, 3]},
        }
        self.assertEqual(runtime._frame(world)["home"], {"left": 0.0, "right": 0.125})

    def test_plate_swap_waits_for_the_gripper_to_clear_the_bottle_neck(self):
        def pose(x, y, z):
            return [x, y, z, 0, 0, 0, 1]

        case = runtime.shida_cases.CASES["d2c5"]
        frame = {
            "objs": {
                "plate_blue": pose(0.495, 0.228, 0.751),
                "plate_red": pose(0.500, 0.0, 0.751),
                "plate_yellow": pose(0.500, -0.200, 0.751),
                "bottle": pose(0.465, 0.187, 0.755),
                "card_box": pose(0.508, 0.263, 0.766),
                "battery": pose(0.348, -0.072, 0.769),
                "tissue": pose(0.350, -0.155, 0.763),
            },
            "tips": {"left": [0.375, 0.189, 0.833], "right": [0.526, -0.266, 0.906]},
        }
        frames = [frame] * (runtime.shida_score.SETTLE + 3)
        with patch.object(runtime, "CASE", case), patch.object(runtime, "_teleport") as teleport:
            self.assertIsNone(runtime._referee(None, frames))
            teleport.assert_not_called()

            frame["tips"]["right"] = [0.350, -0.080, 0.840]
            event = runtime._referee(None, frames)
            self.assertEqual(event["kind"], "swap_plates")
            self.assertEqual(set(event["moved"]), {"bottle", "card_box"})
            self.assertEqual(teleport.call_count, 4)

    def test_wall_cap_scores_only_observations_in_budget(self):
        state = {"frames": [], "done": False, "disturbed": False, "home_ok": 0, "towel0": None}
        case = runtime.shida_cases.CASES["d1c1"]
        world = {"objects": {n: {"pos": o["pos"], "quat_xyzw": [0, 0, 0, 1]}
                             for n, o in case["objects"].items()}}
        with TemporaryDirectory() as tmp:
            score, traj = str(Path(tmp) / "score.json"), str(Path(tmp) / "traj.jsonl")
            with patch.multiple(runtime, CASE=case, STATE=state, MAX_WALL_S=480.0, MAX_FRAMES=0,
                                SCORE=score, TRAJ=traj, AGENT_DONE=""), \
                 patch.object(runtime.time, "monotonic", side_effect=[1200.0, 1679.9, 1680.2]), \
                 patch.object(runtime, "_referee") as referee:
                referee.return_value = None
                runtime.on_request(None, world)
                runtime.on_request(None, world)
                self.assertFalse(runtime.done())
                runtime.on_request(None, world)
                runtime.on_request(None, world)
                result = json.loads(Path(score).read_text())
                self.assertTrue(result["wall_capped"])
                self.assertAlmostEqual(result["wall_elapsed_s"], 479.9)
                self.assertAlmostEqual(result["wall_stop_s"], 480.2)
                self.assertEqual(len(Path(traj).read_text().splitlines()), 2)
                self.assertEqual(referee.call_count, 2)

    def test_motion_clock_preserves_planning_time(self):
        case = runtime.shida_cases.CASES["d1c1"]
        state = {"frames": [], "done": False, "disturbed": False, "home_ok": 0, "towel0": None}
        world = {"objects": {n: {"pos": o["pos"], "quat_xyzw": [0, 0, 0, 1]}
                             for n, o in case["objects"].items()},
                 "joints": {"left_arm_joint1": 0.0, "head_joint": 0.0}}
        with TemporaryDirectory() as tmp:
            result = Path(tmp) / "score.json"
            with patch.multiple(runtime, CASE=case, STATE=state, WALL_START_ON_MOTION=True, MAX_WALL_S=480,
                                MAX_FRAMES=0, SCORE=str(result), TRAJ=str(Path(tmp) / "traj.jsonl"), AGENT_DONE=""), \
                 patch.object(runtime.time, "monotonic", side_effect=[100., 139., 140., 619.9, 620.2]):
                runtime.on_request(None, world)
                world["joints"].update(left_arm_joint1=0.005, head_joint=0.3)
                runtime.on_request(None, world)
                self.assertIsNone(json.loads(result.read_text())["motion_start_episode_s"])
                world["joints"]["left_arm_joint1"] = 0.022
                runtime.on_request(None, world)
                runtime.on_request(None, world)
                runtime.on_request(None, world)
                score = json.loads(result.read_text())
                self.assertEqual(score["motion_start_episode_s"], 40)
                self.assertAlmostEqual(score["wall_elapsed_s"], 479.9)
                self.assertTrue(score["wall_capped"])


if __name__ == "__main__":
    unittest.main()

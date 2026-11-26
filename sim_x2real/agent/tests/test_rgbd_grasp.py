import unittest
from unittest.mock import patch

import numpy as np

from rgbd_grasp import ARMS, RGBDGrasp, grasp_target, project_depth


class RGBDGraspTest(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.loop = RGBDGrasp(lambda **event: self.events.append(event), 8)
        self.pose = np.array([0., 0., 0., 0., 0., 0., 0.8])
        self.tip = np.array([0.40, -0.15, 0.79])
        self.request = {"views": {"camera_right": "right"}, "state": {
            "head_command_quat_w": [0, 0, np.sqrt(0.5), np.sqrt(0.5)],
            "follow2_pos": self.pose.copy(),
            "right_head_tip_w": self.tip.copy(),
            "right_head_ee_w": self.tip - [0.12, 0, 0],
            "right_finger_gap_m": [0.045],
            "right_arm_joints": [0.] * 6,
        }}
        self.command = "put the red cube on the pink plate"
        self.rows = np.tile(self.pose, (32, 1))
        self.rows[:8, 6] = np.linspace(0.8, 0.1, 8)

    def test_alignment_rotates_visual_correction_to_lift_frame_and_uses_executed_prefix(self):
        self.loop.instruction_for(self.command, self.request, "d3")
        contact = self.tip + [0.019, 0, -0.009]
        actions = {ARMS["right"]: self.rows}
        with patch("rgbd_grasp.locate", return_value=[contact[None]]):
            fixed = self.loop.guard(actions)[ARMS["right"]]
        np.testing.assert_allclose(fixed[7, :3], [0.0, -0.019, -0.009], atol=1e-9)
        self.assertTrue(np.all(fixed[:8, 6] >= 0.8))
        np.testing.assert_array_equal(fixed[8:], self.rows[8:])
        self.assertEqual(self.events[-1]["event"], "rgbd_pregrasp_adjusted")

    def test_low_confidence_observation_preserves_original_rows(self):
        self.loop.instruction_for(self.command, self.request, "d3")
        actions = {ARMS["right"]: self.rows}
        candidates = [np.array([self.tip + [0, 0.025, 0]]), np.array([self.tip + [0, -0.025, 0]])]
        with patch("rgbd_grasp.locate", return_value=candidates):
            self.assertIs(self.loop.guard(actions), actions)
        self.assertEqual(self.events[-1]["event"], "rgbd_target_ambiguous")

    def test_advance_late_opening_near_a_located_target(self):
        self.request["state"]["follow2_pos"][6] = 0.01
        self.loop.instruction_for(self.command, self.request, "d3")
        rows = self.rows.copy()
        rows[:, 6] = 0.01
        rows[18:, 6] = 0.38
        actions = {ARMS["right"]: rows}
        with patch("rgbd_grasp.locate", return_value=[self.tip[None]]):
            fixed = self.loop.guard(actions)[ARMS["right"]]
        self.assertGreater(fixed[7, 6], 0.24)
        np.testing.assert_array_equal(fixed[:, :6], rows[:, :6])
        self.assertEqual(self.events[-1]["row"], 18)

    def test_slip_without_jaw_open_requires_consecutive_fresh_wrist_observations(self):
        state = self.request["state"]
        self.loop.instruction_for(self.command, self.request, "d3")
        pose = state["follow2_pos"]
        pose[6] = 0.11
        state["right_finger_gap_m"] = [0.026]
        self.loop.instruction_for(self.command, self.request, "d3")
        state["right_head_tip_w"] += [0, 0, 0.030]
        state["right_arm_joints"] = [0.07] * 6
        center = np.array([0.5, 0.5, 0.30])
        with patch("rgbd_grasp.wrist_signature", side_effect=[
            (b"a", center), (b"b", center), (b"c", None), (b"c", None), (b"d", None), (b"e", None),
        ]):
            for _ in range(5):
                self.assertEqual(self.loop.instruction_for(self.command, self.request, "d3"), self.command)
            self.assertIn("Regrasp", self.loop.instruction_for(self.command, self.request, "d3"))
        self.assertEqual(self.events[-2]["event"], "rgbd_hold_confirmed")
        self.assertEqual(self.events[-1]["event"], "rgbd_hold_lost")
        self.assertFalse(self.events[-1]["jaw_opened"])

    def test_transport_keeps_clearance_until_inside_the_located_plate(self):
        self.loop.instruction_for(self.command, self.request, "d3")
        hand = self.loop.hands["right"]
        hand.anchor = np.array([0.40, -0.15, 0.76])
        pose = self.pose.copy()
        pose[6] = 0.08
        prefix = np.tile(pose, (8, 1))
        prefix[:, 2] = -0.02
        prefix[:, 6] = 0.37
        prefix[-1, 0] = 0.20
        plate = (np.array([0.55, -0.23]), np.array([0.65, -0.08]), 0.754)
        fixed = self.loop.protect_carry(prefix, pose, self.tip, self.tip - [0.12, 0, 0], np.eye(3),
                                        plate, hand, "right")
        self.assertGreater(fixed[0, 2], prefix[0, 2])
        self.assertAlmostEqual(fixed[0, 6], pose[6])
        np.testing.assert_array_equal(fixed[-1], prefix[-1])

    def test_tape_held_with_the_observed_outer_grasp_gap(self):
        command = "put the red tape roll into the brown box"
        self.loop.instruction_for(command, self.request, "d1")
        state = self.request["state"]
        state["follow2_pos"][6] = 0.011
        state["right_finger_gap_m"] = [0.1023]
        self.loop.instruction_for(command, self.request, "d1")
        state["right_head_tip_w"] += [0, 0, 0.038]
        state["right_arm_joints"] = [0.07] * 6
        signature = np.array([0.5, 0.5, 0.3])
        with patch("rgbd_grasp.wrist_signature", side_effect=[(b"a", signature), (b"b", signature)]):
            self.loop.instruction_for(command, self.request, "d1")
            self.loop.instruction_for(command, self.request, "d1")
        self.assertTrue(self.loop.hands["right"].held)

    def test_project_optical_z_with_registered_sample_grid(self):
        state = {
            "head_height_m": np.full((72, 128), 0.03),
            "head_depth_m": np.full((72, 128), 1.0),
            "head_camera_pos_w": [0, 0, 0.75],
            "head_camera_quat_ros": [0, 0, 0, 1],
            "head_camera_intrinsics": [[100, 0, 10], [0, 100, 8], [0, 0, 1]],
            "head_camera_sample_rows": np.arange(72),
            "head_camera_sample_cols": np.arange(128),
        }
        state["head_depth_m"][0, 0] = np.nan
        points, height = project_depth(state)
        np.testing.assert_allclose(points[18, 30], [0.2, 0.1, 1.75])
        self.assertTrue(np.isnan(height[0, 0]))

    def test_supported_task_steps_cover_cloth_and_named_waste(self):
        for command, demo, target in (
            ("Fold the pink towel in half once on the table", "d5", "pink towel"),
            ("lift the towel off, then put only the battery into the brown box", "d4", "towel"),
            ("Put the playing-card box onto the blue plate.", "d2", "card box"),
            ("put the folded white towel fully inside the brown box", "d5", "white towel"),
        ):
            self.assertEqual(grasp_target(command, demo), target)
        self.assertIsNone(grasp_target("read the colour card", "d3"))


if __name__ == "__main__":
    unittest.main()

import unittest
from unittest.mock import Mock, patch

import numpy as np

from rgbd_grasp import ARMS, RGBDGrasp, advance_tail_opening, grasp_target, project_depth
from vlm_ground import parse_region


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

    def test_grounded_target_waits_for_measured_tip_before_squeezing(self):
        grounder = Mock()
        self.loop = RGBDGrasp(lambda **event: self.events.append(event), 8, grounder=grounder)
        contact = self.tip + [0., 0.025, 0.]
        grounder.point.return_value = contact
        self.rows[:8, 0] = np.linspace(0., 0.025, 8)
        self.loop.instruction_for(self.command, self.request, "d3")
        actions = {ARMS["right"]: self.rows}
        with patch("rgbd_grasp.locate", return_value=[]):
            fixed = self.loop.guard(actions)[ARMS["right"]]
            grounder.point.return_value = None
            self.assertIs(self.loop.guard(actions), actions)
        np.testing.assert_array_equal(fixed[:, :6], self.rows[:, :6])
        np.testing.assert_array_equal(fixed[8:], self.rows[8:])
        np.testing.assert_allclose(fixed[:8, 6], 0.8)
        self.assertEqual(self.events[-2]["event"], "vlm_close_deferred")
        self.assertEqual(self.events[-2]["guidance"], "vlm_fallback")

    def test_active_grounding_changes_prefix_and_only_closes_after_measured_alignment(self):
        grounder = Mock()
        contact = self.tip + [0.06, 0, -0.018]
        grounder.point.return_value = contact
        state = self.request["state"]
        self.loop = RGBDGrasp(lambda **event: self.events.append(event), 8, grounder=grounder, active_align=True)
        self.loop.instruction_for(self.command, self.request, "d3")
        actions = {ARMS["right"]: self.rows}
        approached = self.loop.guard(actions)[ARMS["right"]]
        self.assertGreater(np.max(np.linalg.norm(approached[:8, :3], axis=1)), 0.01)
        self.assertLessEqual(np.max(np.linalg.norm(approached[:8, :3], axis=1)), 0.03201)
        np.testing.assert_array_equal(approached[:8, 3:6], self.rows[:8, 3:6])
        np.testing.assert_array_equal(approached[8:], self.rows[8:])
        np.testing.assert_allclose(approached[:8, 6], 0.8)
        self.assertEqual(self.events[-1]["event"], "vlm_active_prefix")
        state["right_head_tip_w"] = contact + [0, 0, 0.004]
        state["follow2_pos"][6] = 0.18
        self.loop.instruction_for(self.command, self.request, "d3")
        self.assertEqual(self.events[-1]["event"], "vlm_active_measured")
        self.assertAlmostEqual(self.events[-1]["error_cm"], 0.4)
        closed = self.loop.guard(actions)[ARMS["right"]]
        np.testing.assert_array_equal(closed[:8, 6], self.rows[:8, 6])
        self.assertEqual(self.events[-1]["event"], "vlm_active_close")
        state["follow2_pos"][6] = 0.01
        state["right_finger_gap_m"] = [0.001]
        self.loop.instruction_for(self.command, self.request, "d3")
        self.assertIsNone(self.loop.hands["right"].anchor)
        self.assertEqual(self.events[-1]["event"], "vlm_active_closed_observed")

    def test_active_grounding_withholds_close_if_fresh_depth_is_lost(self):
        grounder = Mock()
        grounder.point.return_value = self.tip + [0.025, 0, 0.]
        self.loop = RGBDGrasp(lambda **event: self.events.append(event), 8, grounder=grounder, active_align=True)
        self.loop.instruction_for(self.command, self.request, "d3")
        actions = {ARMS["right"]: self.rows}
        self.loop.guard(actions)
        grounder.point.return_value = None
        with patch("rgbd_grasp.locate", return_value=[]):
            fixed = self.loop.guard(actions)[ARMS["right"]]
        np.testing.assert_array_equal(fixed[:, :6], self.rows[:, :6])
        np.testing.assert_allclose(fixed[:8, 6], self.pose[6])
        self.assertEqual(self.events[-1]["event"], "vlm_active_wait_depth")

    def test_active_fallback_requires_two_consistent_depth_observations(self):
        grounder = Mock(checked=True)
        grounder.point.return_value = None
        self.loop = RGBDGrasp(lambda **event: self.events.append(event), 8, grounder=grounder,
                              active_align=True, active_depth_fallback=True)
        contact = self.tip + [0.030, 0, 0.]
        self.loop.instruction_for(self.command, self.request, "d3")
        actions = {ARMS["right"]: self.rows}
        with patch("rgbd_grasp.locate", return_value=[contact[None, :]]):
            self.loop.guard(actions)
            self.assertIsNone(self.loop.active_arm)
            self.loop.instruction_for(self.command, self.request, "d3")
            self.loop.guard(actions)
        self.assertEqual(self.loop.active_arm, "right")
        selection = next(event for event in self.events if event["event"] == "vlm_active_arm")
        self.assertEqual(selection["source"], "rgbd_two_observations")

    def test_active_wrist_roll_moves_inward_at_upper_joint_limit(self):
        grounder = Mock()
        grounder.point.return_value = self.tip + [0.01, 0, -0.035]
        state = self.request["state"]
        state["right_arm_joints"] = [0., 0., 0., 0., 0., 1.919]
        state["right_wrist_limit_axis"] = [-1.92, 1.92, 0., 0., 1.]
        self.loop = RGBDGrasp(lambda **event: self.events.append(event), 8, grounder=grounder,
                              active_align=True, wrist_limit=True)
        self.loop.instruction_for(self.command, self.request, "d3")
        actions = {ARMS["right"]: self.rows}
        fixed = self.loop.guard(actions)[ARMS["right"]]
        np.testing.assert_allclose(fixed[7, 3:6], [0., 0., -0.099], atol=1e-8)
        np.testing.assert_array_equal(fixed[8:], self.rows[8:])
        np.testing.assert_allclose(fixed[:8, 6], self.pose[6])
        event = next(x for x in self.events if x["event"] == "rgbd_wrist_limit_approach")
        self.assertLess(event["inward_rad"], 0)
        self.assertFalse(any(x["event"] == "vlm_active_close" for x in self.events))

    def test_wrist_joint_recheck_can_only_repeat_an_open_endpoint(self):
        grounder = Mock()
        contact = self.tip + [0.025, 0, -0.035]
        grounder.point.return_value = contact
        self.loop = RGBDGrasp(lambda **event: self.events.append(event), 8, grounder=grounder,
                              active_align=True, wrist_recheck=True)
        self.loop.instruction_for(self.command, self.request, "d3")
        actions = {ARMS["right"]: self.rows}
        signature = np.array([0.50, 0.53, 0.2])
        with patch("rgbd_grasp.wrist_signature", return_value=(b"first", signature)):
            endpoint = self.loop.guard(actions)[ARMS["right"]][7]
        grounder.point.return_value = None
        with (patch("rgbd_grasp.locate", return_value=[]),
              patch("rgbd_grasp.wrist_signature", return_value=(b"next", signature))):
            fixed = self.loop.guard(actions)[ARMS["right"]]
            self.request["state"]["right_arm_joints"] = [0.2] * 6
            lost = self.loop.guard(actions)[ARMS["right"]]
        np.testing.assert_allclose(fixed[:8], np.tile(endpoint, (8, 1)))
        np.testing.assert_array_equal(lost[:, :6], self.rows[:, :6])
        self.assertFalse(any(x["event"] == "vlm_active_close" for x in self.events))

    def test_vlm_region_rejects_coarse_or_invalid_boxes(self):
        size = (640, 480)
        self.assertIsNone(parse_region({"visible": True, "bbox": [0, 0, 950, 950]}, size))
        self.assertIsNone(parse_region({"visible": True, "bbox": [100, 700, 50, 800]}, size))
        self.assertEqual(parse_region({"visible": True, "bbox": [80, 820, 140, 940]}, size),
                         ((65, 790, 155, 970), size))

    def test_far_stationary_closure_blocks_only_the_executed_gripper_rows(self):
        self.loop = RGBDGrasp(lambda **event: self.events.append(event), 8, block_stationary_close=True)
        self.loop.instruction_for(self.command, self.request, "d3")
        self.rows[:8, 0] = np.linspace(0.0, 0.004, 8)
        actions = {ARMS["right"]: self.rows}
        with patch("rgbd_grasp.locate", return_value=[np.array([self.tip + [0.0, 0.38, 0.0]])]):
            fixed = self.loop.guard(actions)[ARMS["right"]]
        np.testing.assert_array_equal(fixed[:, :6], self.rows[:, :6])
        np.testing.assert_array_equal(fixed[8:], self.rows[8:])
        np.testing.assert_allclose(fixed[:8, 6], 0.8)
        self.assertEqual(self.events[-1]["event"], "rgbd_stationary_close_blocked")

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

    def test_tail_opening_only_advances_for_empty_jaw_with_table_clearance(self):
        rows = self.rows.copy()
        rows[:, 6] = 0.004
        rows[25:29, 6] = [0.303, 0.368, 0.349, 0.266]
        world = np.array([[[0.35, -0.15, 0.775]]])
        height = np.array([[0.025]])
        with patch("rgbd_grasp.project_depth", return_value=(world, height)):
            fixed, first = advance_tail_opening(rows, 8, 0.004, 0.0003, self.tip + [0, 0, 0.035], {})
            self.assertIsNone(advance_tail_opening(rows, 8, 0.004, 0.022, self.tip, {}))
            self.assertIsNone(advance_tail_opening(rows, 8, 0.004, 0.0003, self.tip - [0, 0, 0.01], {}))
            rows[26:29, 6] = 0.004
            self.assertIsNone(advance_tail_opening(rows, 8, 0.004, 0.0003, self.tip + [0, 0, 0.035], {}))
        self.assertEqual(first, 25)
        self.assertAlmostEqual(fixed[7, 6], 0.32)
        np.testing.assert_array_equal(fixed[:, :6], rows[:, :6])
        np.testing.assert_allclose(fixed[:8, 6], np.linspace(0.004, 0.32, 8))

    def test_measured_gap_catches_far_squeeze_below_normalized_open_gate(self):
        self.loop = RGBDGrasp(lambda **event: self.events.append(event), 8, measured_pregrasp=True)
        state = self.request["state"]
        state["follow2_pos"][6] = 0.071
        state["right_finger_gap_m"] = [0.019]
        self.loop.instruction_for(self.command, self.request, "d3")
        rows = self.rows.copy()
        rows[:8, 0] = np.linspace(0., 0.017, 8)
        rows[:8, 6] = 0.006
        rows[8:, 6] = 0.32
        actions = {ARMS["right"]: rows}
        with patch("rgbd_grasp.locate", return_value=[np.array([self.tip + [0., 0.18, 0.]])]):
            fixed = self.loop.guard(actions)[ARMS["right"]]
            state["right_finger_gap_m"] = [0.008]
            self.assertIs(self.loop.guard(actions), actions)
        np.testing.assert_array_equal(fixed[:, :6], rows[:, :6])
        np.testing.assert_array_equal(fixed[8:], rows[8:])
        np.testing.assert_allclose(fixed[:8, 6], 0.18)
        self.assertTrue(self.events[-1]["measured_gate"])

    def test_ring_loss_uses_physical_gap_even_with_color_in_wrist_view(self):
        self.loop = RGBDGrasp(lambda **event: self.events.append(event), 8, ring_carry=True)
        command = "put the red tape roll into the brown box"
        state = self.request["state"]
        self.loop.instruction_for(command, self.request, "d1")
        state["follow2_pos"][6] = 0.08
        state["right_finger_gap_m"] = [0.0192]
        self.loop.instruction_for(command, self.request, "d1")
        state["right_head_tip_w"] += [0, 0, 0.039]
        state["right_arm_joints"] = [0.07] * 6
        signature = np.array([0.5, 0.5, 0.3])
        with patch("rgbd_grasp.wrist_signature", side_effect=[(bytes([i]), signature) for i in range(5)]):
            self.loop.instruction_for(command, self.request, "d1")
            self.loop.instruction_for(command, self.request, "d1")
            state["right_finger_gap_m"] = [0.0082]
            self.assertEqual(self.loop.instruction_for(command, self.request, "d1"), command)
            state["right_finger_gap_m"] = [0.0185]
            self.assertEqual(self.loop.instruction_for(command, self.request, "d1"), command)
            state["right_finger_gap_m"] = [0.0074]
            self.assertEqual(self.loop.instruction_for(command, self.request, "d1"), command)
        with patch("rgbd_grasp.wrist_signature", return_value=(b"next", signature)):
            self.assertIn("Regrasp", self.loop.instruction_for(command, self.request, "d1"))
        self.assertEqual(self.events[-1]["event"], "rgbd_ring_gap_lost")
        self.assertTrue(self.events[-1]["wrist_visible"])

    def test_ring_carry_blocks_small_opening_and_preserves_explicit_release(self):
        self.loop = RGBDGrasp(lambda **event: self.events.append(event), 8, ring_carry=True)
        state = self.request["state"]
        state["follow2_pos"][6] = 0.005
        self.loop.instruction_for("put the red tape roll into the brown box", self.request, "d1")
        hand = self.loop.hands["right"]
        hand.held = True
        hand.anchor = self.tip - [0, 0.10, 0.08]
        rows = self.rows.copy()
        rows[:8, 6] = np.linspace(0.004, 0.09, 8)
        actions = {ARMS["right"]: rows}
        fixed = self.loop.guard(actions)[ARMS["right"]]
        np.testing.assert_array_equal(fixed[:, :6], rows[:, :6])
        np.testing.assert_array_equal(fixed[8:], rows[8:])
        self.assertLessEqual(fixed[:8, 6].max(), 0.005)
        self.assertEqual(self.events[-1]["event"], "rgbd_ring_micro_open_blocked")
        rows[7, 6] = 0.32
        self.assertIs(self.loop.guard(actions), actions)
        self.assertTrue(hand.planned_open)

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

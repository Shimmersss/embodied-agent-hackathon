import io
import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from grasp_feedback import GraspFeedback, head_evidence, raised_tapes  # noqa: E402


PLACE = "put the red tape roll into the brown box"
PICK = "pick up the red tape roll"
HELD_PLACE = "put the held red tape roll into the brown box"


def wrist(held=True, background=(12, 122, 105)):
    frame = Image.new("RGB", (120, 90), background)
    if held:
        ImageDraw.Draw(frame).ellipse((43, 36, 71, 64), outline=(175, 20, 85), width=5)
    buffer = io.BytesIO()
    frame.save(buffer, "JPEG")
    return buffer.getvalue()


def request(grip, height=0, camera=None):
    return {"state": {"follow1_pos": np.zeros(7),
                      "follow2_pos": np.array([0, 0, height, 0, 0, 0, grip], dtype=float)},
            "views": {"camera_right": camera}}


class GraspFeedbackTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.gate = GraspFeedback(lambda **event: self.events.append(event["event"]))

    def test_wrist_evidence_and_lift_release_placement(self):
        self.assertEqual(self.gate.instruction_for(PLACE, request(0.4)), PICK)
        self.assertEqual(self.gate.instruction_for(PLACE, request(0.04, camera=wrist())), PICK)
        changed_view = wrist(background=(13, 118, 106))
        self.assertEqual(self.gate.instruction_for(PLACE, request(0.04, 0.015, changed_view)), PICK)
        third_view = wrist(background=(15, 126, 112))
        self.assertEqual(self.gate.instruction_for(PLACE, request(0.04, 0.042, third_view)), HELD_PLACE)
        self.assertIn("grasp_confirmed", self.events)
        self.assertEqual(self.gate.instruction_for("put the black tape roll into the brown box", request(0.04)),
                         "pick up the black tape roll")

    def test_jaw_opening_confirms_a_held_roll_without_wrist_colour(self):
        import grasp_feedback as gf

        held = 0.090 / 1.526                     # real Demo1 2026-11-27: a roll stops the G jaw at 0.085-0.095
        gate = GraspFeedback(lambda **event: self.events.append(event))
        gate.jaw_check = True
        self.assertEqual(gate.instruction_for(PLACE, request(0.4)), PICK)
        gate.instruction_for(PLACE, request(held))                       # closure, no wrist colour at all
        gate.instruction_for(PLACE, request(held, 0.015))
        self.assertEqual(gate.instruction_for(PLACE, request(held, 0.040)), HELD_PLACE)
        confirmed = [e for e in self.events if e["event"] == "grasp_confirmed"]
        self.assertEqual((confirmed[0]["vision"], confirmed[0]["jaw"]), ("jaw", 0.09))
        self.assertLess(gf.JAW_HELD_MIN, held)

    def test_empty_jaw_vetoes_a_wrist_colour_match(self):
        empty = -0.001 / 1.526                   # the run's false "black roll" confirmation: the jaw had closed fully
        gate = GraspFeedback(lambda **event: self.events.append(event))
        gate.jaw_check = True
        gate.instruction_for(PLACE, request(0.4))
        gate.instruction_for(PLACE, request(empty, camera=wrist()))
        gate.instruction_for(PLACE, request(empty, 0.015, wrist(background=(13, 118, 106))))
        out = gate.instruction_for(PLACE, request(empty, 0.042, wrist(background=(15, 126, 112))))
        names = [e["event"] for e in self.events]
        self.assertNotIn("grasp_confirmed", names)
        self.assertIn("grasp_retry", names)                              # counted as an empty closure
        self.assertTrue(out.startswith("pick up the red tape roll"))

    def test_without_rewording_a_missed_pickup_keeps_the_whole_command(self):
        gate = GraspFeedback(lambda **event: self.events.append(event["event"]), inline_pickup=True)
        gate.reword = False
        for attempt in range(4):                           # four empty closures in a row
            self.assertEqual(gate.instruction_for(PLACE, request(0.4)), PLACE)
            gate.instruction_for(PLACE, request(0.0))
            gate.instruction_for(PLACE, request(0.0))
            gate.instruction_for(PLACE, request(0.0))
        self.assertGreaterEqual(gate.retries, 2)
        self.assertEqual(gate.instruction_for(PLACE, request(0.4)), PLACE)
        reworded = GraspFeedback(lambda **event: None, inline_pickup=True)
        reworded.instruction_for(PLACE, request(0.4))          # sets the target (a new target resets the count)
        reworded.retries = 2
        self.assertEqual(reworded.instruction_for(PLACE, request(0.4)), "pick up the red tape roll again")

    def test_whole_roll_placement_commands_keep_grasp_and_box_constraints(self):
        commands = {
            "put the red tape roll flat inside the brown box, below the rim, and release it":
                "put the held red tape roll flat inside the brown box, below the rim, and release it",
            "pick up the red tape roll and lay it flat below the rim of the brown box":
                "lay the held red tape roll flat below the rim of the brown box",
        }
        for command, held in commands.items():
            with self.subTest(command=command):
                self.gate.reset()
                self.assertEqual(self.gate.instruction_for(command, request(0.4)), PICK)
                self.gate.instruction_for(command, request(0.04, camera=wrist()))
                raised = request(0.04, 0.042, wrist(background=(13, 118, 106)))
                self.assertEqual(self.gate.instruction_for(command, raised), held)

    def test_confirmed_release_rearms_pickup_without_changing_target(self):
        gate = GraspFeedback(lambda **event: self.events.append(event["event"]), recover_release=True)
        gate.instruction_for(PLACE, request(0.4))
        for height in (0.01, 0.02, 0.045):
            result = gate.instruction_for(PLACE, request(0.03, height, wrist(background=(10, 100 + int(height * 1000), 90))))
        self.assertEqual(result, HELD_PLACE)
        self.assertEqual(gate.instruction_for(PLACE, request(0.4, 0.045)), HELD_PLACE)
        self.assertEqual(gate.instruction_for(PLACE, request(0.03, 0.045)), HELD_PLACE)
        self.assertEqual(gate.instruction_for(PLACE, request(0.4, 0.045)), HELD_PLACE)
        self.assertEqual(gate.instruction_for(PLACE, request(0.4, 0.045)), PLACE)
        self.assertEqual(gate.instruction_for(PLACE, request(0.4, 0.045)), PICK)
        self.assertEqual(self.events.count("grasp_release"), 1)

    def test_empty_or_stale_wrist_cannot_release_placement(self):
        for frame in (wrist(False), wrist()):
            with self.subTest(frame_length=len(frame)):
                self.gate.reset()
                self.gate.instruction_for(PLACE, request(0.4))
                self.gate.instruction_for(PLACE, request(0.03, camera=frame))
                for _ in range(5):
                    self.assertNotEqual(self.gate.instruction_for(PLACE, request(0.03, 0.04, frame)), HELD_PLACE)
        self.assertIn("grasp_retry", self.events)
        self.assertNotIn("grasp_confirmed", self.events)

    def test_measured_gap_rejects_empty_closure_even_with_matching_colour(self):
        for gap, expected in ((0.001, PICK + " again"), (0.029, HELD_PLACE)):
            with self.subTest(gap=gap):
                self.gate.reset()
                for height, grip in ((0.0, 0.4), (0.012, 0.04), (0.041, 0.04)):
                    req = request(grip, height, wrist(background=(12, 120 + int(height * 1000), 105)))
                    req["state"]["right_finger_gap_m"] = [gap]
                    req["state"]["right_arm_joints"] = [height * 2, 0, 0, 0, 0, 0]
                    command = self.gate.instruction_for(PLACE, req)
                self.assertEqual(command, expected)

    def test_inline_pickup_preserves_original_instruction_for_first_retry(self):
        gate = GraspFeedback(lambda **event: self.events.append(event), inline_pickup=True)
        closed = request(0.02)
        closed["state"]["right_finger_gap_m"] = [0.001]
        for final in (PLACE, PICK + " again"):
            self.assertEqual(gate.instruction_for(PLACE, request(0.4)), PLACE)
            self.assertEqual(gate.instruction_for(PLACE, closed), PLACE)
            self.assertEqual(gate.instruction_for(PLACE, closed), final)
        retries = [e for e in self.events if e.get("reason") == "fingers closed empty"]
        self.assertEqual([e["observations"] for e in retries], [2, 2])

    def test_static_joint_measurement_cannot_confirm_a_lift(self):
        for height, grip in ((0.0, 0.4), (0.012, 0.04), (0.041, 0.04)):
            req = request(grip, height, wrist(background=(12, 120 + int(height * 1000), 105)))
            req["state"]["right_arm_joints"] = np.zeros(6)
            command = self.gate.instruction_for(PLACE, req)
        self.assertEqual(command, PICK)

    def test_head_rgbd_disambiguates_same_colour_on_table(self):
        height = np.full((72, 128), 0.024)
        state = {"head_height_m": height, "right_head_tip": [0.49, 0.55, 0.070]}
        self.assertIsNone(head_evidence(wrist(), state, "right", "red cube"))
        height[32:43, 52:71] = 0.074
        self.assertIsNotNone(head_evidence(wrist(), state, "right", "red cube"))

    def test_raised_tape_requires_height_above_single_roll(self):
        height = np.full((72, 128), 0.025)
        state = {"head_height_m": height}
        self.assertEqual(raised_tapes(wrist(), state, ["red"]), set())
        height[25:51, 42:79] = 0.045
        self.assertEqual(raised_tapes(wrist(), state, ["red"]), {"red"})

    def test_head_rgbd_can_confirm_grasp_with_occluded_wrist(self):
        place = "put the red cube onto the pink plate"
        self.gate.instruction_for(place, request(0.4))
        for z, green in ((0.01, 108), (0.02, 114), (0.044, 123)):
            req = request(0.02, z)
            req["views"]["camera_front"] = wrist(background=(8, green, 105))
            heights = np.zeros((72, 128))
            heights[32:43, 52:71] = 0.074
            req["state"].update(head_height_m=heights, right_head_tip=[0.49, 0.55, 0.07],
                                right_finger_gap_m=[0.028], right_arm_joints=[z, 0, 0, 0, 0, 0])
            command = self.gate.instruction_for(place, req)
        self.assertEqual(command, "put the held red cube in the center of the pink plate")

    def test_disconnected_arm_can_reappear_after_retry(self):
        self.gate.instruction_for(PLACE, request(0.4))
        right_only = request(0.03, camera=wrist(False))
        del right_only["state"]["follow1_pos"]
        for _ in range(5):
            self.gate.instruction_for(PLACE, right_only)
        self.assertEqual(self.gate.instruction_for(PLACE, request(0.4)), PICK + " again")

    def test_rim_hint_only_applies_to_tape_pickup(self):
        gate = GraspFeedback(lambda **event: None, tape_rim="outer")
        self.assertEqual(gate.instruction_for(PLACE, request(0.4)), PICK + " by its outer rim")
        self.assertEqual(gate.instruction_for("stack the yellow cube on top of the red cube", request(0.4)),
                         "pick up the yellow cube")

    def test_cube_placement_aims_for_plate_center_after_confirmation(self):
        place = "put the red cube onto the pink plate"
        self.gate.instruction_for(place, request(0.4))
        self.gate.instruction_for(place, request(0.03, camera=wrist()))
        self.assertEqual(self.gate.instruction_for(place, request(0.03, 0.042, wrist(background=(10, 117, 105)))),
                         "put the held red cube in the center of the pink plate")

    def test_sim_tail_is_held_at_the_closure(self):
        self.gate.instruction_for(PLACE, request(0.4))
        left = np.zeros((32, 7))
        right = np.zeros((32, 7))
        right[:8, 6] = 0.4
        right[8:, 6] = 0.03
        right[11:, 0] = np.linspace(0, 0.3, 21)
        actions = {"follow1_pos": left, "follow2_pos": right, "lift": np.ones((32, 1))}
        guarded = self.gate.guard_sim_actions(actions)
        np.testing.assert_array_equal(guarded["follow2_pos"][:11], right[:11])
        np.testing.assert_array_equal(guarded["follow2_pos"][11:], np.repeat(right[10:11], 21, axis=0))
        self.assertIs(guarded["lift"], actions["lift"])
        self.assertAlmostEqual(actions["follow2_pos"][-1, 0], 0.3)

    def test_sim_intercepts_open_and_reclose_at_the_pickup_pose(self):
        self.gate.instruction_for(PLACE, request(0.4))
        self.gate.instruction_for(PLACE, request(0.02, camera=wrist()))
        self.gate.instruction_for(PLACE, request(0.02, 0.045, wrist(background=(10, 114, 100))))
        right = np.repeat(request(0.02, 0.045)["state"]["follow2_pos"][None, :], 32, axis=0)
        right[:8, 6] = 0.17
        actions = {"follow1_pos": np.zeros((32, 7)), "follow2_pos": right}
        result = self.gate.guard_sim_actions(actions)
        np.testing.assert_allclose(result["follow2_pos"][:, 6], 0.02)
        self.assertIn("grasp_handoff_hold", self.events)
        right[:, 6] = 0.30  # release and stay open
        self.assertIs(self.gate.guard_sim_actions(actions), actions)


if __name__ == "__main__":
    unittest.main()

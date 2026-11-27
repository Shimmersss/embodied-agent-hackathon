"""Offline checks of head_depth.py on a synthetic head RGB-D scene (no robot, no DeepSeek).
Run: python -m unittest -v test_head_depth.py   (from this directory)"""
import time
import unittest

import numpy as np

import head_depth as hd

COLOR_K = np.array([900.0, 0, 640, 0, 900, 360, 0, 0, 1])
DEPTH_K = np.array([225.0, 0, 160, 0, 225, 100, 0, 0, 1])
# Camera 1 m above a table at z = 0 looking straight down; image right = robot right (-y), image down = nearer (-x).
BASE_FROM_DEPTH = np.array([[0, -1, 0, 0.5], [-1, 0, 0, 0.0], [0, 0, -1, 1.0], [0, 0, 0, 1.0]])


def scene(box, height=0.03, tips=((0.4, 0.3, 0.3), (0.4, -0.3, 0.3))):
    """Depth of the table with a raised block wherever the colour-image box sees it."""
    yy, xx = np.indices((200, 320))
    u = (xx - 160) / 225
    v = (yy - 100) / 225
    px, py = 900 * u + 640, 900 * v + 360
    x1, y1, x2, y2 = box
    raised = (px >= x1 + 4) & (px <= x2 - 4) & (py >= y1 + 4) & (py <= y2 - 4)
    depth = np.where(raised, 1.0 - height, 1.0)
    return {"depth_mm": np.round(depth * 1000).astype(np.uint16), "depth_k": DEPTH_K, "color_k": COLOR_K,
            "color_d": np.zeros(8), "base_from_depth": BASE_FROM_DEPTH, "color_from_depth": np.eye(4),
            "tip_left": np.array(tips[0]), "tip_right": np.array(tips[1])}


class HeadDepthTests(unittest.TestCase):
    def test_locates_a_raised_roll_in_base_link_and_picks_its_side(self):
        box = (300, 380, 420, 470)                       # left of the image centre and nearer the robot
        point, info = hd.locate(scene(box), box)
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        expected = np.array([0.5 - (cy - 360) / 900 * 0.97, -(cx - 640) / 900 * 0.97, 0.03])
        np.testing.assert_allclose(point, expected, atol=0.01)
        self.assertAlmostEqual(info["height_mm"], 30.0, delta=1.5)
        self.assertEqual(hd.choose_arm(point, scene(box)), ("left", "left of centre"))
        right_box = (900, 380, 1000, 470)
        point, _ = hd.locate(scene(right_box), right_box)
        self.assertEqual(hd.choose_arm(point, scene(right_box))[0], "right")

    def test_near_the_centre_the_nearer_jaw_takes_it(self):
        box = (610, 380, 670, 440)
        frame = scene(box, tips=((0.4, 0.3, 0.3), (0.45, 0.05, 0.3)))     # right jaw already over the middle
        point, _ = hd.locate(frame, box)
        self.assertLess(abs(point[1]), hd.LATERAL_M)
        self.assertEqual(hd.choose_arm(point, frame), ("right", "nearer jaw near the centre"))

    def test_a_flat_box_is_not_a_roll(self):
        box = (300, 380, 420, 470)
        point, info = hd.locate(scene(box, height=0.0), box)              # e.g. the printed colour card
        self.assertIsNone(point)
        self.assertEqual(info["raised_points"], 0)

    def test_with_arm_keeps_the_command_and_names_the_gripper(self):
        self.assertEqual(hd.with_arm("put the light purple tape roll into the brown box", "left"),
                         "Use the left gripper to put the light purple tape roll into the brown box")
        self.assertEqual(hd.with_arm("Use the right gripper to x", "left"), "Use the right gripper to x")
        self.assertEqual(hd.with_arm("put it", None), "put it")

    def test_selector_runs_once_per_target_in_the_background(self):
        box = (300, 380, 420, 470)
        calls, logs = [], []

        def ground(llm, image, target):
            calls.append(target)
            time.sleep(0.2)
            return box

        selector = hd.ArmSelector(lambda **e: logs.append(e), 0, lambda: None, ground=ground,
                                  fetch_frame=lambda port: scene(box))
        selector.update("light purple tape roll", "aW1hZ2U=")
        self.assertTrue(selector.pending)
        self.assertIsNone(selector.arm)
        time.sleep(0.4)
        selector.update("light purple tape roll", "aW1hZ2U=")
        self.assertFalse(selector.pending)
        self.assertEqual(selector.arm, "left")
        selector.update("light purple tape roll", "aW1hZ2U=")
        self.assertEqual(calls, ["light purple tape roll"])
        self.assertEqual([e["status"] for e in logs if e["event"] == "arm_select"], ["chosen"])
        selector.update(None, "aW1hZ2U=")
        self.assertIsNone(selector.arm)

    def test_selector_without_depth_gives_no_hint(self):
        logs = []
        selector = hd.ArmSelector(lambda **e: logs.append(e), 0, lambda: None, ground=lambda *a: (0, 0, 9, 9),
                                  fetch_frame=lambda port: None)
        for _ in range(40):
            selector.update("red tape roll", "aW1hZ2U=")
            if selector.future is None:
                break
            time.sleep(0.05)
        self.assertIsNone(selector.arm)
        self.assertEqual(logs[-1]["status"], "no_depth_frame")


if __name__ == "__main__":
    unittest.main()

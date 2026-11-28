"""Verbatim A-board instructions -> English tasks the structured D1 / D5 policies route and plan from."""
import os
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("AGENT_DIR", tempfile.mkdtemp())
os.environ.setdefault("AGENT_STRUCT_DEMOS", "all")

import agent_struct as a  # noqa: E402
from grasp_feedback import supported_task  # noqa: E402
from verbatim import D1_CARD_TASK, D5_CARD_TASK, task_for  # noqa: E402

sys.path.insert(0, str(HERE.parent.parent / "onsite"))
from a_board import D1_CASES, D5_CASES  # noqa: E402

CASES = {"demo1": D1_CASES, "demo5": D5_CASES}


class VerbatimTaskTests(unittest.TestCase):
    def test_d1_a_board_cases(self):
        tasks = [task_for("d1", text) for text in CASES["demo1"]]
        self.assertEqual(tasks[0], "Put the tape roll into the brown box.")
        self.assertEqual(tasks[1], "Put only the purple tape roll into the brown box. Do not move the other tape rolls.")
        self.assertEqual(tasks[2:], [D1_CARD_TASK] * 4)
        for task in tasks:
            self.assertEqual(a.demo_of(task), "d1", task)
            self.assertTrue(supported_task(task), task)   # grasp feedback and pickup checks stay on

    def test_d1_b_board_style_variants(self):
        self.assertEqual(task_for("d1", "只把黑色和土黄色丝带卷放进收纳盒，其他不要动。"),
                         "Put only the black and the yellow tape rolls into the brown box. Do not move the other tape rolls.")
        self.assertEqual(task_for("d1", "把橙色丝带卷放进收纳盒。"), "Put the orange tape roll into the brown box.")
        self.assertEqual(task_for("d1", "按色卡顺序把三卷都放进收纳盒。"), D1_CARD_TASK)
        self.assertEqual(task_for("d1", "Put the red tape roll into the brown box."), "Put the red tape roll into the brown box.")

    def test_d5_a_board_cases(self):
        tasks = [task_for("d5", text) for text in CASES["demo5"]]
        self.assertEqual(tasks[0], "Fold the white towel in half once on the table, then put it fully inside the brown "
                                   "box and release it.")
        self.assertEqual(tasks[1], "Fold only the pink towel in half once on the table, then put it fully inside the "
                                   "brown box and release it. Leave the white towel in place.")
        self.assertEqual(tasks[2:5], [D5_CARD_TASK] * 3)
        self.assertEqual(tasks[5], D5_CARD_TASK + " Leave the small hand towel in place.")
        for task in tasks:
            self.assertEqual(a.demo_of(task), "d5", task)
        for task in tasks[2:]:
            self.assertTrue(a.single_fold_card_task(task), task)
        first = [step["cmds"][0] for step in a.d5_steps(tasks[0])]
        self.assertEqual(first, ["fold the white towel in half", "put the folded white towel into the brown box"])
        second = [step["c"] for step in a.d5_steps(tasks[1])]
        self.assertEqual(second, ["pink fold1", "pink box"])

    def test_unknown_or_other_demo_text_is_kept(self):
        self.assertEqual(task_for("d5", "把毛巾放进盒子。"), "把毛巾放进盒子。")
        self.assertEqual(task_for("d2", "把纸牌盒放到蓝盘上。"), "把纸牌盒放到蓝盘上。")


if __name__ == "__main__":
    unittest.main()

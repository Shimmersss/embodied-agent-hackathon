"""Focused tests for the independent experimental policy and dashboard entry."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import dashboard_server
import run_demo
from a_board import NEW_D4_CASES, verbatim_instruction
from dashboard.runner import DemoRunner

ALL_TASK = NEW_D4_CASES[2]


class NewDemo4Tests(unittest.TestCase):
    def setUp(self):
        import new_demo4

        self.policy = new_demo4
        directory = self.enterContext(TemporaryDirectory())
        self.enterContext(patch.object(self.policy.ap, "STATE_DIR", directory))
        self.enterContext(patch.object(self.policy.ap, "DeepSeek", return_value=SimpleNamespace(timeout=15)))
        self.enterContext(patch.object(self.policy.ap, "log"))
        self.agent = self.policy.NewDemo4Agent()
        self.agent._save = lambda *_args: None
        self.agent.background = False

    def step(self, verdict, frame, command_chunks=None, state=None, gripper=None, exposed=None, task=ALL_TASK):
        """Two requests on one fresh frame: the first starts a look returning `verdict` (a towel state or an
        exception), the second applies it and returns WALL-X's next command."""
        agent = self.agent

        def look(*_args):
            if isinstance(verdict, Exception):
                raise verdict
            agent.look_extra = {"toss_gripper": gripper, "exposed": exposed or []}
            return verdict, {}

        agent._look = look
        agent.verdict_chunks = self.policy.MIN_LOOK_CHUNKS
        if command_chunks is not None:
            agent.command_chunks = command_chunks
        req = {"instruction": task, "views": {"camera_front": frame}, "state": state}
        agent.instruction_for(req, False)
        return agent.instruction_for(req, False)

    def test_two_looks_with_everything_inside_finish_the_task(self):
        agent = self.agent
        agent.items = [{"c": key, "status": "todo"} for key in ("towel", "tissue pack", "red tape roll")]
        agent.targets = ["tissue pack", "red tape roll"]
        agent.phase, agent.current = "pack", "tissue pack"
        agent.move_chunks = self.policy.PACK_CHUNKS
        result = {"tissue pack": "inside", "red tape roll": "inside"}
        self.assertFalse(agent._decide("parked", result))
        self.assertFalse(agent.deferred)
        self.assertEqual(agent.phase, "final")  # both seen inside once: hold and confirm
        self.assertEqual(agent._motion(), (self.policy.HOLD, True))
        self.assertTrue(agent._decide("parked", result))
        self.assertEqual([item["status"] for item in agent.items[1:]], ["done", "done"])
        self.assertEqual(agent.phase, "verified")

    def start_packing(self, order):
        agent = self.agent
        agent.items = [{"c": "towel", "status": "done"}] + [{"c": key, "status": "todo"} for key in order]
        agent.targets = list(order)
        agent.phase, agent.current = "pack", None
        agent._select()

    def test_run_151919_moves_on_after_one_sighting_and_ends_on_two_full_boxes(self):
        agent = self.agent
        order = ("red tape roll", "playing-card box", "battery", "tissue pack")
        self.start_packing(order)
        looks = (  # the run's real check verdicts from 124 s on, then one more look the stopped run never got
            ("parked", {"red tape roll": "inside", "playing-card box": "table", "battery": "table", "tissue pack": "table"}, "playing-card box"),
            ("parked", {"red tape roll": "inside", "playing-card box": "table", "battery": "table", "tissue pack": "table"}, "playing-card box"),
            ("parked", {"red tape roll": "inside", "playing-card box": "inside", "battery": "inside", "tissue pack": "table"}, "tissue pack"),
            ("held", dict.fromkeys(order, "inside"), None),  # towel still in a jaw: does not count
            ("parked", dict.fromkeys(order, "inside"), None),
            ("parked", dict.fromkeys(order, "inside"), None),
        )
        for index, (towel, objects, expected) in enumerate(looks):
            agent._decide(towel, objects)
            self.assertEqual(agent.current, expected, index)
        self.assertEqual(agent.phase, "verified")
        self.assertEqual(agent._motion(), (self.policy.HOLD, True))

    # 11-28 16:02: all four items in the box, but the right jaw still held the towel up when the task was verified.
    HELD_AT_END = {"follow1_pos": [0.156, -0.083, 0.072, 0, 0, 0, -0.01 / 1.526],
                   "follow2_pos": [0.214, 0.128, 0.026, 0, 0, 0, 0.02 / 1.526]}

    def test_towel_still_in_hand_is_put_down_before_the_task_finishes(self):
        agent, policy = self.agent, self.policy
        order = ("playing-card box", "battery", "red tape roll", "tissue pack")
        self.start_packing(order)
        agent.carry_side, agent.state = "right", self.HELD_AT_END  # box on the left
        inside = dict.fromkeys(order, "inside")
        agent.look_extra = {"held_by": "right", "toss_gripper": None, "exposed": []}
        self.assertFalse(agent._decide("held", inside))
        self.assertNotEqual(agent.phase, "verified")
        self.assertEqual(agent.toss.carrier, "right")  # away from the box: carried out to the right, then let go
        right, left = agent.toss.rows["follow2_pos"], agent.toss.rows["follow1_pos"]
        self.assertAlmostEqual(right[-1, 1], 0.128 - policy.TOSS_SWEEP_M)
        self.assertEqual(right[-1, 6], policy.TOSS_OPEN)
        self.assertLess(abs(left[:, :3] - [0.156, -0.083, 0.072]).max(), 1e-9)
        agent.toss.cursor = agent.toss.total
        agent._finish_toss()
        self.assertEqual(agent.phase, "final")
        for _ in range(2):
            agent._decide("parked", inside)
        self.assertEqual(agent.phase, "verified")

    def test_towel_picked_up_again_while_packing_is_put_down_at_once(self):
        agent, policy = self.agent, self.policy
        order = ("playing-card box", "battery")
        self.start_packing(order)
        agent.box, agent.carry_side, agent.state = "left", "right", self.HELD_AT_END
        on_table = {"playing-card box": "table", "battery": "table"}
        agent.look_extra = {"held_by": "right", "toss_gripper": None, "exposed": []}
        self.assertFalse(agent._decide("held", on_table))  # one look is enough: no second confirmation
        self.assertEqual(agent.toss.carrier, "right")  # away from the box: out to the right, then let go
        self.assertAlmostEqual(agent.toss.rows["follow2_pos"][-1, 1], 0.128 - policy.TOSS_SWEEP_M)
        agent.toss.cursor = agent.toss.total
        agent._finish_toss()
        self.assertEqual((agent.phase, agent.current), ("pack", "playing-card box"))
        self.assertEqual(agent._motion(), ("Put the white box in the left brown box.", False))

    def test_only_the_carrying_hand_ever_moves_a_held_towel(self):
        policy = self.policy
        cases = (  # (box side, jaw(s) on the towel, expected carrier or None)
            ("left", "left", None), ("left", "right", "right"), ("left", "both", "right"),
            (None, "left", None), (None, "right", "right"), (None, "both", "right"),
            ("right", "right", None), ("right", "left", "left"), ("right", "both", "left"))
        for box, held, carrier in cases:
            with self.subTest(box=box, held=held):
                agent = self.agent = policy.NewDemo4Agent()
                agent._save = lambda *_args: None
                self.start_packing(("battery",))
                agent.carry_side = {"left": "right", "right": "left"}.get(box, "right") if box else None
                agent.state = self.HELD_AT_END
                agent.look_extra = {"held_by": held, "toss_gripper": None, "exposed": []}
                agent._decide("held", {"battery": "table"})
                if carrier is None:
                    self.assertIsNone(agent.toss)  # the box-side hand alone: the relay leaves it to WALL-X
                    continue
                self.assertEqual(agent.toss.carrier, carrier)
                start = {"left": self.HELD_AT_END["follow1_pos"], "right": self.HELD_AT_END["follow2_pos"]}
                moved = agent.toss.rows[policy.ARM_KEYS[carrier]][:, 1] - start[carrier][1]
                self.assertGreaterEqual(moved.min() * policy.SIDEWAYS[carrier], -1e-9)  # never toward the middle
                other = "left" if carrier == "right" else "right"
                rows = agent.toss.rows[policy.ARM_KEYS[other]]
                self.assertLess(abs(rows[:, :3] - start[other][:3]).max(), 1e-9)  # the other hand stays put

    def test_held_towel_with_an_open_measured_jaw_is_not_released(self):
        agent = self.agent
        self.start_packing(("battery",))
        agent.carry_side = "right"
        agent.state = {"follow1_pos": [0] * 7, "follow2_pos": [0, 0, 0.1, 0, 0, 0, 0.5]}
        agent.look_extra = {"held_by": "right", "toss_gripper": None, "exposed": []}
        agent._decide("held", {"battery": "inside"})
        self.assertIsNone(agent.toss)
        self.assertEqual(agent.phase, "final")

    def test_item_that_falls_back_out_is_packed_again(self):
        agent = self.agent
        order = ("playing-card box", "battery")
        self.start_packing(order)
        agent._decide("parked", {"playing-card box": "inside", "battery": "table"})
        self.assertEqual(agent.current, "battery")
        agent._decide("parked", {"playing-card box": "table", "battery": "inside"})
        self.assertEqual((agent.phase, agent.current), ("pack", "playing-card box"))
        self.assertEqual(agent.streaks["final"], 0)

    def test_skipped_items_get_another_round(self):
        agent = self.agent
        self.start_packing(("battery", "tissue pack"))
        for item in ("battery", "tissue pack"):
            agent.move_chunks = self.policy.PACK_CHUNKS
            agent._decide("parked", {"battery": "table", "tissue pack": "table"})
        self.assertEqual((agent.phase, agent.current), ("pack", "battery"))
        self.assertFalse(agent.deferred)

    def test_item_failing_two_rounds_is_left_and_the_rest_can_finish(self):
        agent, policy = self.agent, self.policy
        self.start_packing(("battery", "tissue pack"))
        stuck = {"battery": "table", "tissue pack": "inside"}
        for _ in range(policy.MAX_ITEM_ROUNDS):
            self.assertEqual(agent.current, "battery")
            agent.move_chunks = policy.PACK_CHUNKS
            agent._decide("parked", stuck)
        self.assertEqual(agent.given_up, {"battery"})
        self.assertEqual((agent.phase, agent.current), ("final", None))  # no more grabbing: hold and confirm
        self.assertEqual(agent._motion(), (policy.HOLD, True))
        for _ in range(2):
            agent._decide("parked", stuck)
        self.assertEqual(agent.phase, "verified")  # the tissue pack is in; the battery is left where it is

    def test_given_up_item_is_never_commanded_again(self):
        agent, policy = self.agent, self.policy
        self.start_packing(("battery", "tissue pack"))
        for _ in range(policy.MAX_ITEM_ROUNDS * 2):
            agent.move_chunks = policy.PACK_CHUNKS
            agent._decide("parked", {"battery": "table", "tissue pack": "table"})
        self.assertEqual(agent.given_up, {"battery", "tissue pack"})
        self.assertEqual(agent.phase, "final")  # nothing left to try: stop grabbing and hold
        self.assertIsNone(agent.current)
        self.assertEqual(agent._motion(), (policy.HOLD, True))

    def test_slow_looks_get_a_longer_timeout(self):
        for cap in (30, 90):  # the relay caps DeepSeek at 30 s for the other demos
            with patch.object(self.policy.ap, "DeepSeek", return_value=SimpleNamespace(timeout=cap)):
                self.assertEqual(self.policy.NewDemo4Agent().llm.timeout, self.policy.LOOK_TIMEOUT_S)
        self.assertEqual(self.policy.LOOK_TIMEOUT_S, 45)

    def test_towel_grasp_is_reconfirmed_before_recovery(self):
        agent = self.agent
        agent.items = [{"c": "towel", "status": "done"}, {"c": "tissue pack", "status": "todo"}]
        agent.targets = ["tissue pack"]
        agent.phase, agent.current = "pack", "tissue pack"
        result = {"tissue pack": "table"}
        self.assertFalse(agent._decide("held", result))
        self.assertEqual(agent.phase, "pack")
        self.assertFalse(agent._decide("held", result))
        self.assertEqual(agent.phase, "park")  # no gripper named: fall back to the put-down instruction

    def test_nested_object_states_from_run_090734_are_accepted(self):
        # DeepSeek replies recorded in 20261128_090734_new-demo4_4zlva5jt (status/state nested with location).
        agent = self.agent
        agent.phase, agent.current = "pack", "red tape roll"
        agent.targets = ["red tape roll", "battery", "tissue pack"]
        self.enterContext(patch.object(self.policy, "review_image", return_value="img"))
        self.enterContext(patch.object(self.policy, "image_part", return_value={}))
        for key in ("status", "state"):
            reply = {"towel": "parked", "towel_gripper": "none", "objects": {
                "red tape roll": {key: "table", "location": "center"},
                "battery": {key: "table", "location": "center"},
                "tissue pack": {key: "table", "location": "right"}}}
            with patch.object(agent, "_ask", return_value=reply):
                towel, objects = agent._look({"camera_front": "frame"})
            self.assertEqual(towel, "parked")
            self.assertEqual(objects, dict.fromkeys(agent.targets, "table"))
            self.assertEqual(agent.locations["tissue pack"], "right")
        bad = {"towel": "parked", "towel_gripper": "none", "objects": {
            "red tape roll": ["table"], "battery": "table", "tissue pack": "table"}}
        with patch.object(agent, "_ask", return_value=bad), self.assertRaises(ValueError):
            agent._look({"camera_front": "frame"})

    def test_plan_accepts_nested_target_risk(self):
        agent = self.agent
        agent.before, agent.phase = "start", "plan"
        agent.items = [{"c": "towel", "status": "done"}]
        reply = {"box": "left", "footprint": "clear",
                 "targets": {"battery": {"status": "clear", "location": "right"}}}
        with patch.object(agent, "_ask", return_value=reply):
            self.assertTrue(agent._plan("view"))
        self.assertEqual(agent.targets, ["battery"])
        self.assertEqual(agent.locations["battery"], "right")

    def test_open_jaw_vetoes_towel_grasp(self):
        self.agent.state = {"follow1_pos": [0] * 7, "follow2_pos": [0] * 6 + [0.6136 / 1.526]}
        self.assertTrue(self.agent._jaw_can_hold_towel("left"))
        self.assertFalse(self.agent._jaw_can_hold_towel("right"))

    def test_towel_commands_do_not_ask_for_one_hand(self):
        for command in (self.policy.TOWEL, self.policy.TOWEL_RETRY, self.policy.TOWEL_LIFT):
            self.assertNotIn("one hand", command)

    def test_towel_can_continue_after_the_old_motion_limit(self):
        agent = self.agent
        req = {"instruction": ALL_TASK, "views": {"camera_front": "start"}}
        self.assertEqual(agent.instruction_for(req, False), self.policy.TOWEL)
        agent.move_chunks = 80
        self.assertEqual(self.step("covering", "new", command_chunks=5), self.policy.TOWEL)
        self.assertEqual(self.step("held", "held", gripper="both"), self.policy.TOWEL_LIFT)
        self.assertIsNone(agent.hold_reason)

    def test_item_wording_is_fixed(self):
        self.assertEqual({key: self.policy.OBJECTS[key] for key in ("tissue pack", "battery", "playing-card box", "red tape roll")},
                         {"tissue pack": "blue tissue pack", "battery": "cylindrical battery",
                          "playing-card box": "white box", "red tape roll": "red ribbon roll"})
        self.agent.box = "left"
        for item, command in (("tissue pack", "Put the blue tissue pack in the left brown box."),
                              ("battery", "Put the cylindrical battery in the left brown box."),
                              ("playing-card box", "Put the white box in the left brown box."),
                              ("red tape roll", "Put the red ribbon roll in the left brown box.")):
            self.agent.current = item
            self.assertEqual(self.agent.packing_command(), command)

    def test_pack_command_ignores_looked_up_positions_and_held_flag(self):
        self.agent.current = "red tape roll"
        self.agent.box = "left"
        self.agent.locations["red tape roll"] = "right"
        self.assertEqual(self.agent.packing_command(), "Put the red ribbon roll in the left brown box.")
        self.agent.held_targets.add("red tape roll")
        self.assertEqual(self.agent.packing_command(), "Put the red ribbon roll in the left brown box.")

    def test_interim_command_names_the_first_item_in_the_fixed_order(self):
        agent = self.agent
        agent.box_hint, agent.scope = "left", "all"
        self.assertEqual(agent.interim_pack_command(), "Put the red ribbon roll in the left brown box.")
        agent.scope, agent.wanted = "only", ("tissue pack", "battery")
        self.assertEqual(agent.interim_pack_command(), "Put the cylindrical battery in the left brown box.")

    def test_uncover_lifts_a_pinched_towel_and_parked_view_starts_packing_without_holding(self):
        agent, policy = self.agent, self.policy
        req = {"instruction": ALL_TASK, "views": {"camera_front": "start"}}
        self.assertEqual(agent.instruction_for(req, False), policy.TOWEL)
        steps = (("covering", 8, None, policy.TOWEL), ("covering", policy.PICKUP_RETRY_CHUNKS, None, policy.TOWEL_RETRY),
                 ("held", None, "both", policy.TOWEL_LIFT), ("unclear", None, None, policy.TOWEL_LIFT),
                 ("covering", policy.PICKUP_RETRY_CHUNKS, None, policy.TOWEL))  # dropped: regrasp, other phrasing
        for index, (verdict, chunks, gripper, command) in enumerate(steps, 1):
            self.assertEqual(self.step(verdict, f"fresh frame {index}", chunks, gripper=gripper), command, (index, verdict))
            self.assertIsNone(agent.hold_reason)
        self.assertEqual(self.step("parked", "parked frame"), "Put the red ribbon roll in the brown box.")
        self.assertEqual(agent.phase, "plan")
        self.assertIsNone(agent.hold_reason)
        self.assertFalse(agent.done)

    def test_towel_in_box_or_wrong_grasp_holds_instead_of_retrying(self):
        policy = self.policy
        for verdict in ("in_box", "other_held"):
            with self.subTest(verdict=verdict):
                agent = self.agent = policy.NewDemo4Agent()
                agent._save = lambda *_args: None
                agent.background = False
                first = {"instruction": NEW_D4_CASES[0], "views": {"camera_front": "start"}}
                self.assertEqual(agent.instruction_for(first, False), policy.A_BOARD_CASE_1_GRASP)
                self.assertEqual(self.step(verdict, "misplacement", task=NEW_D4_CASES[0]), policy.HOLD)
                self.assertEqual(agent.phase, "intervention")
                self.assertEqual(self.step("covering", "later frame", task=NEW_D4_CASES[0]), policy.HOLD)
                self.assertEqual(agent.items[0]["status"], "todo")
                self.assertFalse(agent.done)

    def test_uncover_only_confirms_the_parked_towel_twice(self):
        policy, case = self.policy, NEW_D4_CASES[0]
        self.agent.instruction_for({"instruction": case, "views": {"camera_front": "start"}}, False)
        self.assertEqual(self.step("parked", "candidate", task=case), policy.HOLD)
        self.assertEqual(self.step("held", "disagreement", task=case), policy.A_BOARD_CASE_1_GRASP)
        self.assertEqual(self.step("parked", "released", task=case), policy.HOLD)
        self.assertEqual(self.step("parked", "confirmed", task=case), policy.HOLD)
        self.assertEqual(self.agent.phase, "verified")

    def test_uncover_only_task_lifts_then_verifies(self):
        policy, task = self.policy, "把大毛巾移开"
        with patch.object(self.agent, "_box_side", return_value="left"):
            self.assertEqual(self.agent.instruction_for({"instruction": task, "views": {"camera_front": "start"}}, False),
                             policy.MOVE_TOWEL)
        self.assertEqual(self.step("covering", "covered", command_chunks=40, task=task), policy.MOVE_TOWEL)
        self.assertEqual(self.step("held", "pinched", gripper="both", task=task), policy.TOWEL_LIFT)
        self.assertEqual(self.step("parked", "released", task=task), policy.HOLD)
        self.assertEqual(self.step("parked", "confirmed", task=task), policy.HOLD)
        self.assertEqual(self.agent.phase, "verified")

    LOW = {"follow1_pos": [0.12, -0.10, 0.01, 0, 0, 0, 0.0], "follow2_pos": [0.12, 0.10, 0.01, 0, 0, 0, 0.003]}
    UP = {"follow1_pos": [0.12, -0.10, 0.09, 0, 0, 0, 0.0], "follow2_pos": [0.12, 0.10, 0.10, 0, 0, 0, 0.003]}

    def test_a_board_case_1_lifts_both_corners_then_the_relay_takes_over(self):
        agent, policy, case = self.agent, self.policy, NEW_D4_CASES[0]
        first = {"instruction": case, "views": {"camera_front": "start"}}
        with patch.object(agent, "_box_side", return_value="right"):
            self.assertEqual(agent.instruction_for(first, False), policy.A_BOARD_CASE_1_GRASP)
        with (
            patch.object(policy, "review_image", return_value="view"),
            patch.object(agent, "_ask") as ask,
        ):
            for index, (verdict, gripper, right_jaw, expected) in enumerate((
                ("covering", "none", 0.02, policy.A_BOARD_CASE_1_GRASP),
                ("held", "right", 0.40, policy.A_BOARD_CASE_1_GRASP),  # open jaw: not a pinch
                ("held", "right", 0.02, policy.A_BOARD_CASE_1_GRASP),  # Case 1 waits for the second corner
                ("held", "both", 0.02, policy.TOWEL_LIFT),
            )):
                ask.return_value = {"towel": verdict, "towel_gripper": gripper, "objects": {}}
                agent.verdict_chunks = policy.MIN_LOOK_CHUNKS
                state = {"follow1_pos": self.LOW["follow1_pos"], "follow2_pos": self.LOW["follow2_pos"][:6] + [right_jaw]}
                observation = {"instruction": case, "views": {"camera_front": f"view {index}"}, "state": state}
                agent.instruction_for(observation, False)
                self.assertEqual(agent.instruction_for(observation, False), expected, index)
            self.assertIn("each gripper visibly pinches a different corner", ask.call_args.args[0])
            calls = ask.call_count
            lifted = {"instruction": case, "views": {"camera_front": "lifted"}, "state": self.UP}
            self.assertEqual(agent.instruction_for(lifted, False), policy.TOSS)  # measured height alone, no look
            self.assertEqual(ask.call_count, calls)
        self.assertEqual(agent.toss.carrier, "left")  # box on the right: away from it, to the left

    def test_uncover_look_runs_beside_the_motion(self):
        import threading

        agent, policy = self.agent, self.policy
        agent.background = True
        req = {"instruction": ALL_TASK, "views": {"camera_front": "start"}}
        with patch.object(agent, "_box_side", return_value="left"):
            self.assertEqual(agent.instruction_for(req, False), policy.TOWEL)
        release, calls = threading.Event(), []

        def slow_look(views, state):
            calls.append(views["camera_front"])
            release.wait(5)
            agent.look_extra = {"toss_gripper": "both", "exposed": []}
            return "held", {}

        agent._look = slow_look
        for index in range(6):
            req["views"]["camera_front"] = f"frame {index}"
            self.assertEqual(agent.instruction_for(req, False), policy.TOWEL)
        self.assertEqual(calls, ["frame 2"])  # first look after MIN_LOOK_CHUNKS, only one in flight
        release.set()
        agent.pending._finished.wait(5)
        req["views"]["camera_front"] = "frame 6"
        self.assertEqual(agent.instruction_for(req, False), policy.TOWEL_LIFT)
        self.assertEqual(agent.verdict_chunks, 1)

    def test_case_1_checks_after_each_action_chunk_on_a_fresh_frame(self):
        agent, policy = self.agent, self.policy
        req = {"instruction": NEW_D4_CASES[0], "views": {"camera_front": "start"}}
        with patch.object(agent, "_box_side", return_value="left"):
            self.assertEqual(agent.instruction_for(req, False), policy.A_BOARD_CASE_1_GRASP)
        with patch.object(agent, "_look", return_value=("covering", {})) as look:
            for frame in ("frame-1", "frame-1", "frame-2"):
                req["views"]["camera_front"] = frame
                self.assertEqual(agent.instruction_for(req, False), policy.A_BOARD_CASE_1_GRASP)
            self.assertEqual(look.call_count, 2)

    def test_background_look_judges_the_jaw_from_its_own_frame(self):
        self.agent.state = {"follow1_pos": [0] * 7, "follow2_pos": [0] * 7}
        open_right = {"follow1_pos": [0] * 7, "follow2_pos": [0] * 6 + [0.6136 / 1.526]}
        self.assertFalse(self.agent._jaw_can_hold_towel("right", open_right))
        self.assertTrue(self.agent._jaw_can_hold_towel("left", open_right))

    def test_empty_inventory_needs_two_clear_views_and_covered_view_reopens_towel(self):
        agent = self.agent
        agent.before = "start"
        agent.phase = "plan"
        agent.items = [{"c": "towel", "status": "done"}]
        with patch.object(agent, "_ask", return_value={"box": "left", "footprint": "clear", "targets": {}}):
            self.assertFalse(agent._plan("view 1"))
            self.assertTrue(agent._plan("view 2"))
        with patch.object(agent, "_ask", return_value={"box": "left", "footprint": "covered", "targets": {}}):
            self.assertFalse(agent._plan("covered view"))
            self.assertEqual(agent.phase, "uncover")
            self.assertEqual(agent.items[0]["status"], "todo")
            self.assertEqual(agent.empty_plans, 0)

    def test_failed_looks_never_stop_the_arms(self):
        req = {"instruction": ALL_TASK, "views": {"camera_front": "start"}}
        self.assertEqual(self.agent.instruction_for(req, False), self.policy.TOWEL)
        for index in range(5):
            self.assertEqual(self.step(TimeoutError("The read operation timed out"), f"frame {index}"), self.policy.TOWEL)
            self.assertIsNone(self.agent.hold_reason)
            self.assertFalse(self.agent.done)
        self.assertEqual(self.agent.bad_looks, 5)

    def test_verified_task_holds_until_the_official_client_ends(self):
        agent = self.agent
        req = {"instruction": ALL_TASK, "views": {"camera_front": "start"}}
        agent.instruction_for(req, False)
        agent.phase, agent.inventory_settled = "final", True
        agent._look = lambda *_: ("parked", {})
        for index in range(4):
            req["views"]["camera_front"] = f"verified frame {index}"
            self.assertEqual(agent.instruction_for(req, False), self.policy.HOLD)
            self.assertFalse(agent.done)
        self.assertEqual(agent.phase, "verified")

    HELD_RIGHT = {"follow1_pos": [0.08, -0.10, 0.04, 0, 0, 0, 0.0], "follow2_pos": [0.20, 0.06, 0.09, 0.1, 0.5, 0.2, 0.004]}

    def test_toss_lifts_high_and_carries_the_towel_far_to_the_side_then_releases(self):
        policy = self.policy
        toss = policy.TowelToss(self.HELD_RIGHT, ("right",), "right")
        right, left = toss.rows["follow2_pos"], toss.rows["follow1_pos"]
        self.assertLess(abs(right[0][:3] - [0.20, 0.06, 0.09]).max(), 0.01)  # starts at the measured pose
        steps = abs(right[1:, :3] - right[:-1, :3]).max()
        self.assertLessEqual(steps, policy.TOSS_SPEED * policy.TOSS_ROW_DT + 1e-9)
        self.assertAlmostEqual(right[:, 2].max(), policy.TOSS_LIFT_Z)
        self.assertEqual(right[-1][:3].round(3).tolist(), [0.20, -0.34, policy.TOSS_AFTER_Z])  # 0.40 m sideways
        self.assertEqual(right[-1][3:6].tolist(), [0.1, 0.5, 0.2])  # wrist kept as measured
        top = int(right[:, 2].argmax())
        self.assertAlmostEqual(right[top, 1], 0.06)  # straight up first, then sideways
        opening = int((right[6:, 6] > 0).argmax()) + 6
        self.assertEqual(right[6:opening, 6].max(), 0.0)  # closed from the lift until the release height
        self.assertAlmostEqual(right[opening, 2], policy.TOSS_RELEASE_Z)
        self.assertAlmostEqual(right[opening, 1], -0.34)
        self.assertEqual(right[-1, 6], policy.TOSS_OPEN)
        self.assertEqual(left[5, 6], policy.TOSS_OPEN)  # the free jaw lets go first
        chunks = []
        while not toss.finished:
            chunks.append(toss.next_rows(32, 31))
        self.assertEqual(len(chunks), -(-toss.total // 31))
        self.assertEqual(chunks[-1]["follow2_pos"][-1].tolist(), right[-1].tolist())

    def test_both_corners_held_the_box_side_arm_lets_go_and_the_other_carries(self):
        policy = self.policy
        state = {"follow1_pos": [0.15, -0.05, 0.10, 0, 0, 0, 0.0], "follow2_pos": [0.15, 0.08, 0.10, 0, 0, 0, 0.0]}
        toss = policy.TowelToss(state, ("left", "right"), "right")
        right, left = toss.rows["follow2_pos"], toss.rows["follow1_pos"]
        self.assertEqual(toss.carrier, "right")
        self.assertAlmostEqual(right[-1, 1], 0.08 - policy.TOSS_SWEEP_M)
        self.assertEqual(left[5, 6], policy.TOSS_OPEN)
        self.assertEqual(right[5, 6], 0.0)
        self.assertLess(abs(left[:, :3] - [0.15, -0.05, 0.10]).max(), 1e-9)  # the free arm stays put
        for key, rows in toss.rows.items():
            for axis, (low, high) in enumerate(policy.TOSS_BOUNDS[key]):
                self.assertTrue(((rows[:, axis] >= low - 1e-9) & (rows[:, axis] <= high + 1e-9)).all(), (key, axis))
        left_side = policy.TowelToss(state, ("left", "right"), "left")
        self.assertEqual(left_side.carrier, "left")
        self.assertAlmostEqual(left_side.rows["follow1_pos"][-1, 1], -0.05 + policy.TOSS_SWEEP_M)

    def test_pinched_towel_is_lifted_then_tossed_then_packing_starts_at_once(self):
        agent, policy = self.agent, self.policy
        req = {"instruction": ALL_TASK, "views": {"camera_front": "start"}, "state": self.LOW}
        with patch.object(agent, "_box_side", return_value="left"):
            self.assertEqual(agent.instruction_for(req, False), policy.TOWEL)
        with patch.object(policy, "review_image", return_value="view"), patch.object(agent, "_ask") as ask:
            ask.return_value = {"towel": "held", "towel_gripper": "left", "objects": {}}
            agent.verdict_chunks = policy.MIN_LOOK_CHUNKS
            req["views"] = {"camera_front": "one jaw"}
            agent.instruction_for(req, False)
            self.assertEqual(agent.instruction_for(req, False), policy.TOWEL)  # the box-side hand alone: not enough
            self.assertIsNone(agent.armed)
            ask.return_value = {"towel": "held", "towel_gripper": "both", "objects": {}}
            agent.verdict_chunks = policy.MIN_LOOK_CHUNKS
            req["views"] = {"camera_front": "pinched"}
            agent.instruction_for(req, False)
            self.assertEqual(agent.instruction_for(req, False), policy.TOWEL_LIFT)  # not tossed while on the table
            self.assertIn("exposed", ask.call_args.args[0])
            req["state"] = {"follow1_pos": self.UP["follow1_pos"], "follow2_pos": self.LOW["follow2_pos"]}
            req["views"] = {"camera_front": "left raised"}
            self.assertEqual(agent.instruction_for(req, False), policy.TOWEL_LIFT)  # the carrying (right) hand is low
            req["state"] = {"follow1_pos": self.LOW["follow1_pos"], "follow2_pos": self.UP["follow2_pos"]}
            req["views"] = {"camera_front": "raised"}
            self.assertEqual(agent.instruction_for(req, False), policy.TOSS)
            self.assertEqual(agent.toss.carrier, "right")  # box on the left: the right hand carries it to the right
            ask.reset_mock()
            sent = []
            while agent.toss is not None:  # the relay takes one block of rows after each TOSS instruction
                agent.toss.next_rows(32, 31)
                sent.append(agent.instruction_for(req, False))
            ask.assert_called_once()  # the inventory look starts right after the toss, beside the motion
        interim = "Put the red ribbon roll in the left brown box."
        self.assertEqual(sent, [policy.TOSS] * (len(sent) - 1) + [interim])
        self.assertEqual(agent.phase, "plan")
        self.assertEqual(agent.items[0]["status"], "done")
        self.assertIsNone(agent.hold_reason)

    # Run 20261128_145145 chunks 0-14 (measured left/right x, y, z and API jaw): both jaws opened near the table,
    # closed, then rose above 0.07 m at chunk 14 while every DeepSeek look was still out or said covering.
    RUN_1451 = [((-0.001, -0.0, 0.002, -0.01), (-0.001, 0.0, 0.001, 0.0)), ((0.091, -0.017, 0.153, -0.01), (0.108, 0.024, 0.135, 0.0)),
                ((0.116, -0.036, 0.128, -0.01), (0.131, 0.03, 0.132, 0.0)), ((0.051, -0.078, 0.069, -0.01), (0.13, 0.03, 0.134, 0.0)),
                ((0.067, -0.103, 0.046, 0.4), (0.127, 0.033, 0.134, 0.0)), ((0.084, -0.116, 0.015, 0.42), (0.126, 0.034, 0.134, 0.0)),
                ((0.095, -0.124, -0.006, 0.45), (0.127, 0.035, 0.134, 0.0)), ((0.099, -0.13, -0.01, 0.43), (0.129, 0.037, 0.135, 0.0)),
                ((0.107, -0.136, -0.024, -0.0), (0.13, 0.037, 0.134, 0.0)), ((0.101, -0.128, -0.018, -0.0), (0.077, 0.039, 0.025, 0.01)),
                ((0.101, -0.126, -0.016, -0.0), (0.073, 0.041, 0.009, 0.31)), ((0.101, -0.125, -0.018, -0.0), (0.081, 0.042, -0.001, 0.33)),
                ((0.099, -0.125, -0.019, -0.0), (0.08, 0.041, -0.003, 0.01)), ((0.064, -0.087, 0.055, -0.0), (0.042, 0.031, 0.058, 0.01)),
                ((0.059, -0.083, 0.118, -0.0), (0.041, 0.026, 0.11, 0.01))]

    def test_measured_grasp_and_lift_start_the_toss_without_deepseek(self):
        agent, policy = self.agent, self.policy

        def state(chunk):
            left, right = self.RUN_1451[chunk]
            return {"follow1_pos": [*left[:3], 0, 0, 0, left[3] / 1.526],
                    "follow2_pos": [*right[:3], 0, 0, 0, right[3] / 1.526]}

        req = {"instruction": ALL_TASK, "views": {"camera_front": "start"}, "state": state(0)}
        with patch.object(agent, "_box_side", return_value="left"):
            self.assertEqual(agent.instruction_for(req, False), policy.TOWEL)
        agent._look = lambda *_: ("covering", {})  # DeepSeek never reports the grasp
        sent = []
        for chunk in range(1, len(self.RUN_1451)):
            req = {"instruction": ALL_TASK, "views": {"camera_front": f"frame {chunk}"}, "state": state(chunk)}
            sent.append(agent.instruction_for(req, False))
        self.assertEqual(sent[:11], [policy.TOWEL] * 11)  # chunk 8: left closed, but one jaw is not enough
        self.assertEqual(agent.armed, "both")  # chunk 12: right closed too
        self.assertEqual(sent[11:13], [policy.TOWEL_LIFT] * 2)  # chunk 13: 0.055 m, not yet lifted
        self.assertEqual(sent[13], policy.TOSS)  # chunk 14: both above 0.07 m
        self.assertEqual(agent.toss.carrier, "right")  # box on the left: the right hand carries it to the right

    def test_carrying_hand_alone_lifts_and_tosses_but_the_box_side_hand_does_not(self):
        policy = self.policy
        low_open = [0.12, 0.08, 0.01, 0, 0, 0, 0.3]
        low_closed = [0.12, 0.08, 0.01, 0, 0, 0, 0.0]
        up_closed = [0.12, 0.08, 0.10, 0, 0, 0, 0.0]
        idle = [0.05, 0.0, 0.12, 0, 0, 0, 0.0]
        for box, hand, expected in (("left", "right", "right"), (None, "right", "right"), ("right", "left", "left"),
                                    ("left", "left", None), ("right", "right", None)):
            with self.subTest(box=box, hand=hand):
                agent = self.agent = policy.NewDemo4Agent()
                agent._save = lambda *_args: None
                agent.background = False
                agent.phase, agent.items = "uncover", [{"c": "towel", "status": "todo"}]
                agent.carry_side = {"left": "right", "right": "left"}.get(box) if box else None
                key, other = policy.ARM_KEYS[hand], policy.ARM_KEYS["left" if hand == "right" else "right"]
                for pose in (low_open, low_closed):
                    agent.state = {key: pose, other: idle}
                    agent._track_grasp()
                self.assertEqual(agent.armed, expected)
                agent.state = {key: up_closed, other: idle}
                ready = agent._toss_ready() and agent._start_toss()
                self.assertEqual(bool(ready), expected is not None)
                if expected:
                    self.assertEqual(agent.toss.carrier, hand)
                    moved = agent.toss.rows[key][:, 1] - 0.08
                    self.assertGreaterEqual(moved.min() * policy.SIDEWAYS[hand], -1e-9)  # outward only

    def test_other_hand_letting_go_during_the_lift_does_not_cancel_the_takeover(self):
        # 11-28 19:15: both jaws on the towel, then WALL-X opened the left (24.2 s) or the right (47.7 s) during the
        # lift and the whole takeover was cancelled each time. Box on the left: the right hand carries.
        agent, policy = self.agent, self.policy
        agent.phase, agent.items, agent.carry_side = "uncover", [{"c": "towel", "status": "todo"}], "right"
        agent._arm("both", "measured")
        agent.state = {"follow1_pos": [0.1, -0.1, 0.03, 0, 0, 0, 0.3228], "follow2_pos": [0.1, 0.1, 0.03, 0, 0, 0, 0.0]}
        self.assertFalse(agent._toss_ready())  # not up yet, but still armed
        self.assertEqual(agent.armed, "right")
        agent.state["follow2_pos"] = [0.1, 0.1, 0.09, 0, 0, 0, 0.0]
        self.assertTrue(agent._toss_ready() and agent._start_toss())
        self.assertEqual(agent.toss.carrier, "right")
        agent.toss = None
        agent._arm("both", "measured")
        agent.state = {"follow1_pos": [0.1, -0.1, 0.09, 0, 0, 0, 0.0], "follow2_pos": [0.1, 0.1, 0.09, 0, 0, 0, 0.338]}
        self.assertFalse(agent._toss_ready())  # the carrying hand let go: cancelled
        self.assertIsNone(agent.armed)

    def test_case_1_still_needs_both_corners(self):
        agent, policy = self.agent, self.policy
        agent.phase, agent.towel_pickup = "uncover", policy.A_BOARD_CASE_1_GRASP
        for pose in ([0.1, 0.1, 0.01, 0, 0, 0, 0.3], [0.1, 0.1, 0.01, 0, 0, 0, 0.0]):
            agent.state = {"follow2_pos": pose, "follow1_pos": [0.05, 0, 0.12, 0, 0, 0, 0.0]}
            agent._track_grasp()
        self.assertIsNone(agent.armed)

    def test_looks_get_a_larger_token_budget(self):
        self.assertEqual(self.policy.LOOK_MAX_TOKENS, 12000)
        agent = self.agent
        agent.llm = SimpleNamespace(chat=lambda prompt, parts, max_tokens, retries: '{"max": %d}' % max_tokens)
        self.assertEqual(agent._ask("p", []), {"max": 12000})

    def test_jaw_closed_above_the_table_or_never_opened_is_not_a_grasp(self):
        agent = self.agent
        agent.phase = "uncover"
        for left in ((0.1, 0, 0.10, 0, 0, 0, 0.3), (0.1, 0, 0.10, 0, 0, 0, 0.0), (0.1, 0, 0.0, 0, 0, 0, 0.0)):
            agent.state = {"follow1_pos": list(left), "follow2_pos": [0] * 7}
            agent._track_grasp()
        self.assertIsNone(agent.armed)

    def test_towel_in_the_box_with_items_out_goes_to_packing(self):
        policy = self.policy
        for verdict in ("in_box", "other_held"):
            with self.subTest(verdict=verdict):
                agent = self.agent = policy.NewDemo4Agent()
                agent._save = lambda *_args: None
                agent.background = False
                with patch.object(agent, "_box_side", return_value="left"):
                    agent.instruction_for({"instruction": ALL_TASK, "views": {"camera_front": "start"}}, False)
                exposed = ["red tape roll", "playing-card box", "tissue pack", "AA battery"]  # 14:52:59 reply
                self.assertEqual(self.step(verdict, "towel in box", exposed=exposed),
                                 "Put the red ribbon roll in the left brown box.")
                self.assertEqual(agent.phase, "plan")
                self.assertEqual(agent.items[0]["status"], "done")
                self.assertIsNone(agent.hold_reason)

    # 11-28 15:35, chunk 8: only the left jaw held the towel, the box was on the left, and the old toss sent the left
    # arm 0.32 m to the robot's right into the right arm.
    COLLISION_1535 = {"follow1_pos": [0.066, -0.08, 0.097, 0, 0, 0, 0.0],
                      "follow2_pos": [0.066, 0.049, 0.082, 0, 0, 0, 0.02 / 1.526]}

    def test_box_side_arm_alone_carries_out_to_its_own_side_not_across(self):
        policy = self.policy
        toss = policy.TowelToss(self.COLLISION_1535, ("left",), "right")
        left, right = toss.rows["follow1_pos"], toss.rows["follow2_pos"]
        self.assertEqual(toss.carrier, "left")
        self.assertGreaterEqual(left[:, 1].min(), -0.08 - 1e-9)  # never toward the right arm
        self.assertAlmostEqual(left[-1, 1], -0.08 + policy.TOSS_SWEEP_M)
        self.assertLess(abs(right[:, :3] - [0.066, 0.049, 0.082]).max(), 1e-9)  # the free arm stays put

    def test_no_toss_ever_narrows_the_gap_between_the_arms(self):
        import itertools
        import random

        policy, rng = self.policy, random.Random(7)
        for _ in range(200):
            state = {key: [rng.uniform(-0.01, 0.26), rng.uniform(-0.3, 0.3), rng.uniform(0.0, 0.2), 0, 0, 0,
                           rng.uniform(0, 0.04)] for key in ("follow1_pos", "follow2_pos")}
            for carriers, side in itertools.product((("left",), ("right",), ("left", "right")), ("left", "right")):
                toss = policy.TowelToss(state, carriers, side)
                left_y = toss.rows["follow1_pos"][:, 1] - state["follow1_pos"][1]
                right_y = toss.rows["follow2_pos"][:, 1] - state["follow2_pos"][1]
                self.assertGreaterEqual(left_y.min(), -0.002, (state, carriers, side))
                self.assertLessEqual(right_y.max(), 0.002, (state, carriers, side))

    def test_rows_toward_the_other_arm_are_refused(self):
        policy = self.policy
        toss = policy.TowelToss(self.COLLISION_1535, ("left",), "right")
        toss.rows["follow1_pos"][-1, 1] = -0.40  # what the 15:35 toss commanded
        with self.assertRaises(ValueError):
            toss._check_clearance({"left": self.COLLISION_1535["follow1_pos"], "right": self.COLLISION_1535["follow2_pos"]})
        agent = self.agent
        agent.items, agent.phase = [{"c": "towel", "status": "todo"}], "uncover"
        agent._arm("left", "measured")
        agent.state = self.COLLISION_1535
        with patch.object(policy, "TowelToss", side_effect=ValueError("toss would move the left arm")):
            self.assertFalse(agent._start_toss())
        self.assertIsNone(agent.armed)
        self.assertEqual(agent.grasp, {"left": None, "right": None})

    def test_open_jaw_disarms_the_toss(self):
        agent = self.agent
        agent.items = [{"c": "towel", "status": "todo"}]
        agent._arm("both")
        agent.state = {"follow1_pos": [0, 0, 0.12, 0, 0, 0, 0], "follow2_pos": [0, 0, 0.12, 0, 0, 0, 0.5]}
        self.assertFalse(agent._toss_ready())
        self.assertIsNone(agent.armed)
        self.assertEqual(agent._uncover_command(), self.policy.TOWEL)

    def test_four_visible_items_plan_even_if_the_towel_footprint_looks_covered(self):
        agent = self.agent
        agent.before, agent.phase = "start", "plan"
        agent.items = [{"c": "towel", "status": "done"}]
        targets = {"battery": "clear", "tissue pack": "near_towel", "playing-card box": "clear", "red tape roll": "clear"}
        with patch.object(agent, "_ask", return_value={"box": "left", "footprint": "covered", "targets": targets}):
            self.assertTrue(agent._plan("view"))
        self.assertEqual(len(agent.targets), 4)
        with patch.object(agent, "_ask", return_value={"box": "left", "footprint": "covered",
                                                       "targets": {"battery": "clear"}}):
            agent.planned = False
            self.assertFalse(agent._plan("view 2"))
            self.assertEqual(agent.phase, "uncover")

    def test_four_exposed_items_in_an_uncover_look_go_to_planning(self):
        req = {"instruction": ALL_TASK, "views": {"camera_front": "start"}}
        self.agent.instruction_for(req, False)
        exposed = ["battery", "tissue pack", "playing-card box", "red tape roll", "bottle"]
        self.assertEqual(self.step("covering", "after", exposed=exposed), "Put the red ribbon roll in the brown box.")
        self.assertEqual(self.agent.phase, "plan")

    def test_towel_grabbed_while_packing_is_tossed_and_packing_resumes(self):
        agent, policy = self.agent, self.policy
        agent.items = [{"c": "towel", "status": "done"}, {"c": "tissue pack", "status": "todo"}]
        agent.targets = ["tissue pack"]
        agent.phase, agent.current = "pack", "tissue pack"
        for _ in range(2):
            agent.look_extra = {"toss_gripper": "both", "exposed": []}
            self.assertFalse(agent._decide("held", {"tissue pack": "table"}))
        self.assertEqual(agent.armed, "both")
        self.assertEqual(agent._motion(), (policy.TOWEL_LIFT, False))
        agent.state = self.UP
        self.assertTrue(agent._toss_ready() and agent._start_toss())
        agent.toss.cursor = agent.toss.total
        agent._finish_toss()
        self.assertEqual(agent.phase, "pack")
        self.assertIsNone(agent.armed)

    def test_relay_converts_toss_rows_to_the_public_frame(self):
        import onsite_harness as oh

        toss = self.policy.TowelToss(self.HELD_RIGHT, ("right",), "right")
        home = {"left_ee": (oh.np.array([0.1, 0.2, 0.3]), oh.np.zeros(3)),
                "right_ee": (oh.np.array([0.1, -0.2, 0.3]), oh.np.zeros(3))}
        policy = SimpleNamespace(toss=toss, sent=self.policy.TOSS)
        relay = SimpleNamespace(agent=policy, home=home, policy_waiting=False)
        reply = oh.scripted_toss(relay, "quanta_x1_pro/gripper-g", 32, 31)
        rows = oh.checked_actions(reply, "quanta_x1_pro/gripper-g", 32)
        self.assertEqual(toss.cursor, 31)
        self.assertLess(abs(rows["right_ee"][0, :3] - [0.30, -0.14, 0.39]).max(), 0.01)
        self.assertAlmostEqual(rows["left_ee"][-1, 6], self.policy.TOSS_OPEN * 1.526)
        relay.policy_waiting = True
        self.assertIsNone(oh.scripted_toss(relay, "quanta_x1_pro/gripper-g", 32, 31))
        relay.policy_waiting, policy.sent = False, self.policy.HOLD
        self.assertIsNone(oh.scripted_toss(relay, "quanta_x1_pro/gripper-g", 32, 31))

    def test_dashboard_uses_the_independent_launcher_only_for_new_demo4(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        old_path = directory / "old" / "onsite" / "run_demo.py"
        new_path = directory / "new" / "onsite" / "run_demo.py"
        with patch.object(dashboard_server.RosLive, "ensure"):
            runner = DemoRunner(python=sys.executable, script=old_path, new_demo4_script=new_path)
            state = dashboard_server.DashboardState(runner=runner, runs_dir=directory)
        self.assertIn("demo4", state.demo_meta)
        self.assertIn("new-demo4", state.demo_meta)
        with (
            patch("dashboard.runner.subprocess.Popen") as launch,
            patch("dashboard.runner.pty.openpty", return_value=(10, 11)),
            patch("dashboard.runner.os.close"),
            patch("dashboard.runner.threading.Thread"),
        ):
            for demo, expected in (("demo4", old_path), ("new-demo4", new_path)):
                runner.proc = None
                runner.start(demo)
                command = launch.call_args.args[0]
                self.assertEqual((command[1], command[4]), (str(expected.resolve()), demo))


class NewDemo4TaskTests(unittest.TestCase):
    def setUp(self):
        import new_demo4

        self.policy = new_demo4
        directory = self.enterContext(TemporaryDirectory())
        self.enterContext(patch.object(self.policy.ap, "STATE_DIR", directory))
        self.enterContext(patch.object(self.policy.ap, "DeepSeek", return_value=SimpleNamespace(timeout=15)))
        self.enterContext(patch.object(self.policy.ap, "log"))
        self.agent = self.policy.NewDemo4Agent()
        self.agent._save = lambda *_args: None
        self.agent.background = False

    def test_a_board_cases_and_b_board_variants_map_to_a_scope(self):
        scope = self.policy.task_scope
        expected = [("none", ()), ("only", ("battery", "AA battery")), ("all", ()), ("all", ()), ("all", ()), ("all", ())]
        self.assertEqual([scope(text) for text in NEW_D4_CASES], expected)
        self.assertEqual(scope("掀开毛巾后，只把纸巾放进收纳盒；其他物品不要动。"), ("only", ("tissue pack",)))
        self.assertEqual(scope("掀开毛巾后，只把5号电池和纸牌盒放进收纳盒，其他不要动。"),
                         ("only", ("AA battery", "playing-card box")))
        self.assertEqual(scope("掀开毛巾放到桌面一侧，再把露出的三件物品都放进收纳盒。"), ("all", ()))
        self.assertEqual(scope("Lift the towel off and put only the battery into the brown box."),
                         ("only", ("battery", "AA battery")))
        self.assertEqual(scope(run_demo.DEMO_GOALS["demo4"]), ("all", ()))

    def run_uncover(self, task):
        """Parked views until the towel phase ends: twice for an uncover-only task, once otherwise."""
        agent = self.agent
        req = {"instruction": task, "views": {"camera_front": "start"}}
        expected = self.policy.A_BOARD_CASE_1_GRASP if task == NEW_D4_CASES[0] else self.policy.TOWEL
        with patch.object(agent, "_box_side", return_value="left"):
            self.assertEqual(agent.instruction_for(req, False), expected)
        for index in range(2):
            if agent.phase != "uncover":
                break
            agent._look = lambda *_: ("parked", {})
            agent.verdict_chunks = self.policy.MIN_LOOK_CHUNKS
            req["views"]["camera_front"] = f"parked {index}"
            agent.instruction_for(req, False)
            agent.instruction_for(req, False)
        return req

    def plan_now(self, req, plan):
        self.plans = getattr(self, "plans", 0) + 1
        with patch.object(self.agent, "_ask", return_value=plan):
            req["views"]["camera_front"] = f"plan view {self.plans}"
            self.agent.instruction_for(req, False)  # starts the inventory look beside the interim command
            self.agent.instruction_for(req, False)  # applies it

    def test_plan_accepts_free_text_risk_labels_from_run_101827(self):
        import json

        replies = [
            '{"box":"left","footprint":"clear","targets":{"red tape roll":"clear","battery":"clear","tissue pack":"clear","playing-card box":"beside/touching"}}',
            '{"box":"left","footprint":"clear","targets":{"red tape roll":"clear","battery":"clear","tissue pack":"clear","playing-card box":"beside/touching towel"}}',
            '{"box":"left","footprint":"clear","targets":{"battery":"open table","red tape roll":"open table","playing-card box":"beside/touching towel","tissue pack":"open table"}}',
            '{"box":"left","footprint":"clear","targets":{"red tape roll":"clear","playing-card box":"touching","tissue pack":"clear","battery":"clear"}}',
        ]
        for reply in replies:
            agent = self.policy.NewDemo4Agent()
            agent._save = lambda *_args: None
            agent.before, agent.phase = "start", "plan"
            agent.items = [{"c": "towel", "status": "done"}]
            with patch.object(agent, "_ask", return_value=json.loads(reply)):
                self.assertTrue(agent._plan("view"), reply)
            self.assertEqual(agent.targets, ["red tape roll", "playing-card box", "battery", "tissue pack"])
        self.assertIsNone(self.policy.risk_label("unknown"))
        self.assertIsNone(self.policy.risk_label({"state": "clear"}))

    def test_hand_away_from_the_box_carries_the_towel_out_to_its_side(self):
        agent, policy = self.agent, self.policy
        req = {"instruction": ALL_TASK, "views": {"camera_front": "start"}}
        with patch.object(agent, "_ask", return_value={"box": "right"}):
            self.assertEqual(agent.instruction_for(req, False), policy.TOWEL)
        req["views"]["camera_front"] = "next"
        agent.instruction_for(req, False)
        self.assertEqual((agent.box_hint, agent.park_side), ("right", "left"))
        self.assertEqual(agent.carry_side, "left")
        agent._arm("both")
        agent.state = {"follow1_pos": [0.1, -0.1, 0.1, 0, 0, 0, 0], "follow2_pos": [0.1, 0.1, 0.1, 0, 0, 0, 0]}
        self.assertTrue(agent._toss_ready() and agent._start_toss())
        self.assertEqual(agent.toss.carrier, "left")  # box on the right: the left hand carries it to the left
        self.assertAlmostEqual(agent.toss.rows["follow1_pos"][-1, 1], -0.1 + policy.TOSS_SWEEP_M)
        right = agent.toss.rows["follow2_pos"]
        self.assertLess(abs(right[:, :3] - [0.1, 0.1, 0.1]).max(), 1e-9)  # the right hand does not move
        self.assertEqual(right[-1, 6], policy.TOSS_OPEN)  # it only lets go

    def test_unknown_box_side_tosses_to_the_robot_right(self):
        agent, policy = self.agent, self.policy
        req = {"instruction": ALL_TASK, "views": {"camera_front": "start"}}
        with patch.object(agent, "_ask", side_effect=RuntimeError("DeepSeek timeout")):
            self.assertEqual(agent.instruction_for(req, False), policy.TOWEL)
        req["views"]["camera_front"] = "next"
        agent.instruction_for(req, False)
        self.assertIsNone(agent.park_side)
        agent._arm("both")
        agent.state = {"follow1_pos": [0.1, -0.1, 0.1, 0, 0, 0, 0], "follow2_pos": [0.1, 0.1, 0.1, 0, 0, 0, 0]}
        self.assertTrue(agent._toss_ready() and agent._start_toss())
        self.assertAlmostEqual(agent.toss.rows["follow2_pos"][-1, 1], 0.1 - policy.TOSS_SWEEP_M)
        self.assertEqual(agent.interim_pack_command(), "Put the red ribbon roll in the brown box.")

    def test_uncover_only_case_finishes_after_the_towel_is_parked(self):
        req = self.run_uncover(NEW_D4_CASES[0])
        self.assertEqual(self.agent.phase, "verified")
        with patch.object(self.agent, "_ask", side_effect=AssertionError("no plan for an uncover-only task")):
            req["views"]["camera_front"] = "later"
            self.assertEqual(self.agent.instruction_for(req, False), self.policy.HOLD)
        self.assertFalse(self.agent.done)

    def test_only_battery_case_leaves_the_other_items(self):
        req = self.run_uncover(NEW_D4_CASES[1])
        self.assertEqual(self.agent.phase, "plan")
        self.assertEqual(self.agent.interim_pack_command(), "Put the cylindrical battery in the left brown box.")
        plan = {"box": "left", "footprint": "clear", "targets": dict.fromkeys(
            ("red tape roll", "battery", "tissue pack", "playing-card box"), "clear")}
        self.plan_now(req, plan)
        self.assertEqual(self.agent.targets, ["battery"])
        self.assertEqual([item["c"] for item in self.agent.items], ["towel", "battery"])
        self.assertEqual(self.agent.packing_command(), "Put the cylindrical battery in the left brown box.")

    def test_towel_laid_back_is_uncovered_again_and_packing_resumes(self):
        agent = self.agent
        req = self.run_uncover(ALL_TASK)
        four = dict.fromkeys(("battery", "tissue pack", "playing-card box", "red tape roll"), "clear")
        self.plan_now(req, {"box": "left", "footprint": "clear", "targets": four})
        self.assertEqual((agent.phase, agent.current), ("pack", "red tape roll"))
        table = dict.fromkeys(four, "table")
        self.assertFalse(agent._decide("covering", table))  # one look may be wrong: keep packing
        self.assertEqual(agent.phase, "pack")
        self.assertFalse(agent._decide("covering", table))
        self.assertEqual(agent.phase, "uncover")
        self.assertEqual(agent.items[0]["status"], "todo")
        agent._decide("parked", {})
        self.assertEqual((agent.phase, agent.current), ("pack", "red tape roll"))
        self.assertEqual([item["c"] for item in agent.items],
                         ["towel", "red tape roll", "playing-card box", "battery", "tissue pack"])

    def test_towel_stage_ends_only_when_the_named_items_are_all_in_view(self):
        agent, policy = self.agent, self.policy
        self.assertEqual([policy.expected_items(text) for text in NEW_D4_CASES], [None, None, 4, 4, 4, 4])
        req = self.run_uncover(ALL_TASK)
        self.assertEqual((agent.phase, agent.expected), ("plan", 4))
        two = {"playing-card box": "clear", "battery": "clear"}  # 14:40 run: footprint judged clear with two items
        self.plan_now(req, {"box": "left", "footprint": "clear", "targets": two})
        self.assertEqual(agent.phase, "uncover")  # grab and toss again
        self.assertEqual(agent.items[0]["status"], "todo")
        self.assertFalse(agent.planned)
        agent.phase, agent.tosses = "plan", policy.MAX_TOSS_ROUNDS  # after enough tosses, take what is visible
        self.plan_now(req, {"box": "left", "footprint": "clear", "targets": two})
        self.assertEqual(agent.phase, "pack")
        self.assertEqual(agent.targets, ["playing-card box", "battery"])

    def test_inventory_is_capped_at_the_count_the_task_names(self):
        agent, policy = self.agent, self.policy
        req = self.run_uncover(ALL_TASK)
        five = {"battery": "clear", "AA battery": "clear", "tissue pack": "clear", "playing-card box": "clear",
                "red tape roll": "clear"}  # one cell reported under both battery names
        self.plan_now(req, {"box": "left", "footprint": "clear", "targets": five})
        self.assertEqual(sorted(agent.targets), ["battery", "playing-card box", "red tape roll", "tissue pack"])

    def test_three_item_task_keeps_three_and_drops_the_one_beside_the_towel(self):
        agent = self.agent
        req = self.run_uncover("掀开毛巾放到桌面一侧，再把露出的三件物品都放进收纳盒。")
        self.assertEqual(agent.expected, 3)
        four = {"battery": "clear", "tissue pack": "clear", "playing-card box": "near_towel", "red tape roll": "clear"}
        self.plan_now(req, {"box": "left", "footprint": "clear", "targets": four})
        self.assertEqual(agent.phase, "pack")
        self.assertEqual(sorted(agent.targets), ["battery", "red tape roll", "tissue pack"])

    CUSTOM_1650 = "掀开毛巾放到桌面一侧，再把露出的物品都放进收纳盒,不要动擦手巾。"  # 11-28 16:50, no count

    def test_item_hidden_in_the_plan_view_is_added_before_the_finish(self):
        agent, policy = self.agent, self.policy
        req = self.run_uncover(self.CUSTOM_1650)
        self.assertIsNone(agent.expected)
        # 16:50 plan: the left arm hid the card box, and the upright D cell was reported as an AA battery
        three = {"red tape roll": "clear", "AA battery": "clear", "tissue pack": "clear"}
        self.plan_now(req, {"box": "left", "footprint": "clear", "targets": three})
        self.assertEqual(agent.targets, ["red tape roll", "battery"])  # no count + 不要动擦手巾: the tissue stays
        self.assertEqual(agent.watch, ("tissue pack",))
        inside = dict.fromkeys(agent.targets, "inside")
        agent._decide("parked", inside)
        self.assertEqual(agent.phase, "recheck")
        self.assertEqual(agent._motion(), (policy.HOLD, True))
        four = dict(three, **{"playing-card box": "clear"})
        with patch.object(agent, "_ask", return_value={"box": "left", "footprint": "clear", "targets": four}):
            req["views"]["camera_front"] = "recheck view"
            self.assertEqual(agent.instruction_for(req, False), policy.HOLD)  # the look starts beside the hold
            self.assertEqual(agent.instruction_for(req, False), "Put the white box in the left brown box.")
        self.assertEqual((agent.phase, agent.current), ("pack", "playing-card box"))
        self.assertEqual(agent.targets, ["red tape roll", "playing-card box", "battery"])

    def test_recheck_without_new_items_goes_on_to_the_finish(self):
        agent, policy = self.agent, self.policy
        req = self.run_uncover(self.CUSTOM_1650)
        two = {"red tape roll": "clear", "tissue pack": "clear"}
        self.plan_now(req, {"box": "left", "footprint": "clear", "targets": two})
        agent._decide("parked", dict.fromkeys(two, "inside"))
        with patch.object(agent, "_ask", return_value={"box": "left", "footprint": "clear", "targets": two}):
            req["views"]["camera_front"] = "recheck view"
            agent.instruction_for(req, False)
            agent.instruction_for(req, False)
        self.assertEqual(agent.phase, "final")
        self.assertTrue(agent.inventory_settled)
        agent._decide("parked", dict.fromkeys(two, "inside"))
        self.assertEqual(agent.phase, "verified")

    def test_aa_battery_counts_as_the_d_cell_unless_the_task_names_it(self):
        agent = self.agent
        req = self.run_uncover(ALL_TASK)
        four = {"red tape roll": "clear", "AA battery": "clear", "tissue pack": "clear", "playing-card box": "clear"}
        self.plan_now(req, {"box": "left", "footprint": "clear", "targets": four})
        self.assertIn("battery", agent.targets)
        self.assertNotIn("AA battery", agent.targets)
        other = self.policy.NewDemo4Agent()
        other._save = lambda *_args: None
        other.background = False
        self.agent = other
        req = self.run_uncover("掀开毛巾后，只把5号电池放进收纳盒；其他物品不要动。")
        self.plan_now(req, {"box": "left", "footprint": "clear", "targets": {"AA battery": "clear"}})
        self.assertEqual(other.targets, ["AA battery"])

    def test_items_the_task_says_not_to_move_are_left_out(self):
        policy = self.policy
        self.assertEqual(policy.excluded_items("掀开毛巾放到桌面一侧，再把露出的物品都放进收纳盒,不要动擦手巾。"), ())
        self.assertEqual(policy.excluded_items(NEW_D4_CASES[5]), ())  # A-board Case 6: the hand towel is not a prop
        self.assertEqual(policy.excluded_items(NEW_D4_CASES[1]), ())  # "其他物品不要动" names no prop
        self.assertEqual(policy.excluded_items("掀开毛巾，把物品放进收纳盒，纸巾和电池别动。"),
                         ("battery", "AA battery", "tissue pack"))
        agent = self.agent
        req = self.run_uncover("掀开毛巾，把露出的物品放进收纳盒，不要动纸巾。")
        self.assertEqual(agent.excluded, ("tissue pack",))
        four = dict.fromkeys(("red tape roll", "playing-card box", "battery", "tissue pack"), "clear")
        self.plan_now(req, {"box": "left", "footprint": "clear", "targets": four})
        self.assertEqual(agent.targets, ["red tape roll", "playing-card box", "battery"])
        agent.current = None
        agent.scope, agent.excluded = "all", ("red tape roll",)
        self.assertEqual(agent.interim_pack_command(), "Put the white box in the left brown box.")

    def test_only_battery_task_watches_the_other_items_and_puts_them_back(self):
        agent, policy = self.agent, self.policy
        req = self.run_uncover(NEW_D4_CASES[1])  # 只把电池放进收纳盒；其他物品不要动
        four = dict.fromkeys(("red tape roll", "playing-card box", "AA battery", "tissue pack"), "clear")
        self.plan_now(req, {"box": "left", "footprint": "clear", "targets": four})
        self.assertEqual(agent.targets, ["battery"])  # the upright D cell reported as AA still counts as the battery
        self.assertEqual(agent.watch, ("red tape roll", "playing-card box", "tissue pack"))
        self.assertEqual(agent._motion(), ("Put the cylindrical battery in the left brown box.", False))
        del agent._look  # back to the real look (run_uncover stubbed it)
        reply = {"towel": "parked", "towel_gripper": "none",
                 "objects": {"battery": "table", "tissue pack": "held", "red tape roll": "table", "playing-card box": "table"}}
        with patch.object(policy, "review_image", return_value="view"), patch.object(agent, "_ask", return_value=reply) as ask:
            agent.verdict_chunks = policy.MIN_LOOK_CHUNKS
            req["views"]["camera_front"] = "tissue picked up"
            agent.instruction_for(req, False)
            self.assertEqual(agent.instruction_for(req, False), "Put the blue tissue pack back on the table.")
            self.assertIn("tissue pack", ask.call_args.args[1][0]["text"])  # the look also checks the watched items
        reply["objects"]["tissue pack"] = "table"
        agent.look_extra = {"held_by": None, "toss_gripper": None, "exposed": [],
                            "watch": {"tissue pack": "table", "red tape roll": "table", "playing-card box": "table"}}
        agent._decide("parked", {"battery": "table"})
        self.assertIsNone(agent.put_back)
        self.assertEqual(agent._motion(), ("Put the cylindrical battery in the left brown box.", False))

    def test_task_is_not_finished_while_a_watched_item_is_in_a_jaw(self):
        agent = self.agent
        agent.items = [{"c": "towel", "status": "done"}, {"c": "battery", "status": "todo"}]
        agent.targets, agent.phase, agent.current = ["battery"], "pack", "battery"
        agent.watch = ("tissue pack",)
        for _ in range(2):
            agent.look_extra = {"held_by": None, "toss_gripper": None, "exposed": [], "watch": {"tissue pack": "held"}}
            agent._decide("parked", {"battery": "inside"})
        self.assertNotEqual(agent.phase, "verified")
        self.assertEqual(agent._motion(), ("Put the blue tissue pack back on the table.", False))
        for _ in range(2):
            agent.look_extra = {"held_by": None, "toss_gripper": None, "exposed": [], "watch": {"tissue pack": "table"}}
            agent._decide("parked", {"battery": "inside"})
        self.assertEqual(agent.phase, "verified")

    def test_hand_towel_wording_leaves_the_tissue_unless_the_count_needs_it(self):
        policy = self.policy
        self.assertTrue(policy.leaves_hand_towel(NEW_D4_CASES[5]))
        self.assertFalse(policy.leaves_hand_towel(NEW_D4_CASES[2]))
        four = dict.fromkeys(("red tape roll", "playing-card box", "battery", "tissue pack"), "clear")
        req = self.run_uncover(NEW_D4_CASES[5])  # 四件 + 擦手巾不要动: four items need the tissue pack
        self.plan_now(req, {"box": "left", "footprint": "clear", "targets": four})
        self.assertIn("tissue pack", self.agent.targets)
        other = self.agent = policy.NewDemo4Agent()
        other._save = lambda *_args: None
        other.background = False
        req = self.run_uncover("掀开毛巾放到桌面一侧，再把露出的物品都放进收纳盒,不要动擦手巾。")  # no count
        self.plan_now(req, {"box": "left", "footprint": "clear", "targets": four})
        self.assertEqual(other.targets, ["red tape roll", "playing-card box", "battery"])
        self.assertEqual(other.watch, ("tissue pack",))

    def test_only_task_needs_the_requested_item_in_view(self):
        agent = self.agent
        req = self.run_uncover(NEW_D4_CASES[1])
        self.plan_now(req, {"box": "left", "footprint": "clear", "targets": {"tissue pack": "clear"}})
        self.assertEqual(agent.phase, "uncover")
        agent.phase = "plan"
        self.plan_now(req, {"box": "left", "footprint": "clear", "targets": {"tissue pack": "clear", "battery": "clear"}})
        self.assertEqual((agent.phase, agent.targets), ("pack", ["battery"]))


class VerbatimLaunchTests(unittest.TestCase):
    def test_launcher_requires_one_verbatim_source_for_new_demo4(self):
        self.assertEqual(verbatim_instruction(2, None), NEW_D4_CASES[1])
        self.assertEqual(verbatim_instruction(None, "  掀开毛巾后，只把纸巾放进收纳盒。 "), "掀开毛巾后，只把纸巾放进收纳盒。")
        for case, text in ((None, None), (1, "掀开毛巾"), (7, None), (None, "两行\n指令")):
            with self.assertRaises(ValueError):
                verbatim_instruction(case, text)

    def test_dry_run_prints_the_verbatim_case(self):
        import contextlib
        import io

        out = io.StringIO()
        with patch.object(sys, "argv", ["run_demo.py", "new-demo4", "--case", "2", "--dry-run"]), \
                contextlib.redirect_stdout(out):
            self.assertEqual(run_demo.main(), 0)
        self.assertIn(NEW_D4_CASES[1], out.getvalue())
        with patch.object(sys, "argv", ["run_demo.py", "new-demo4", "--dry-run"]), \
                contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            run_demo.main()
        command = run_demo.client_command(SimpleNamespace(demo="new-demo4", seconds=480, port=8002,
                                                          container="c", embodiment=run_demo.EMBODIMENT),
                                          NEW_D4_CASES[1])
        self.assertEqual(command[command.index("--instruction") + 1], NEW_D4_CASES[1])

    def test_d1_and_d5_launch_with_verbatim_cases(self):
        import contextlib
        import io

        from a_board import D1_CASES, D5_CASES

        for demo, cases in (("demo1", D1_CASES), ("demo5", D5_CASES)):
            out = io.StringIO()
            with patch.object(sys, "argv", ["run_demo.py", demo, "--case", "2", "--dry-run"]), \
                    contextlib.redirect_stdout(out):
                self.assertEqual(run_demo.main(), 0)
            self.assertIn(cases[1], out.getvalue())
            with patch.object(sys, "argv", ["run_demo.py", demo, "--dry-run"]), \
                    contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                run_demo.main()
        with patch.object(sys, "argv", ["run_demo.py", "demo2", "--case", "1", "--dry-run"]), \
                contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            run_demo.main()
        out = io.StringIO()
        with patch.object(sys, "argv", ["run_demo.py", "demo3", "--dry-run"]), contextlib.redirect_stdout(out):
            self.assertEqual(run_demo.main(), 0)
        self.assertIn(run_demo.DEMO_GOALS["demo3"], out.getvalue())

    def test_dashboard_sends_the_selected_case_verbatim(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        new_path = directory / "new" / "onsite" / "run_demo.py"
        with patch.object(dashboard_server.RosLive, "ensure"):
            runner = DemoRunner(python=sys.executable, script=directory / "old.py", new_demo4_script=new_path)
            state = dashboard_server.DashboardState(runner=runner, runs_dir=directory)
        self.assertEqual(state.demo_meta["new-demo4"]["cases"], list(NEW_D4_CASES))
        self.enterContext(patch.object(state, "require_idle_robot"))
        with (
            patch("dashboard.runner.subprocess.Popen") as launch,
            patch("dashboard.runner.pty.openpty", return_value=(10, 11)),
            patch("dashboard.runner.os.close"),
            patch("dashboard.runner.threading.Thread"),
        ):
            state.start("new-demo4", confirm=True, case=1)
            command = launch.call_args.args[0]
            self.assertEqual(command[command.index("--instruction") + 1], NEW_D4_CASES[0])
            runner.proc = None
            with self.assertRaises(ValueError):
                state.start("new-demo4", confirm=True)
            runner.proc = None
            state.start("demo1", confirm=True, case=2)
            command = launch.call_args.args[0]
            from a_board import D1_CASES, D5_CASES
            self.assertEqual(command[command.index("--instruction") + 1], D1_CASES[1])
            self.assertEqual(state.demo_meta["demo5"]["cases"], list(D5_CASES))
            runner.proc = None
            with self.assertRaises(ValueError):
                state.start("demo2", confirm=True, case=1)

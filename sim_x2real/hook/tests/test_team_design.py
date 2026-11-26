"""Geometric and temporal regressions for the updated internal D3/D5 rubric."""
import sys
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import shida_cases as cases
import shida_score as score


def pose(x, y, z):
    return [x, y, z, 0.0, 0.0, 0.0, 1.0]


def cube_scene(case):
    return {"objs": {n: pose(*o["pos"]) for n, o in case["objects"].items()}, "tips": {}, "events": []}


def slot(frame, key, offset, level):
    x, y, z = frame["objs"]["plate_pink"][:3]
    frame["objs"][key] = pose(x, y + offset, z + 0.0155 + 0.025 * level)


def timeline(frames):
    return [dict(frame, i=i, step=i * 32) for i, frame in enumerate(frames)]


def textile(fold=None):
    nx, ny = cases.D5_GRID
    x, y = np.meshgrid(np.linspace(-0.17, 0.17, nx), np.linspace(-0.36, 0.36, ny))
    z = np.full_like(x, cases.TZ + 0.006)
    if fold in ("long", "twice"):
        y = -np.abs(y)
        z[ny // 2 + 1:] += 0.006
    if fold == "twice":
        x = -np.abs(x)
        z[:, nx // 2 + 1:] += 0.012
    return np.stack((x + 0.76, y, z), -1).reshape(-1, 3)


def inside(box, drape=True):
    nx, ny = cases.D5_GRID
    u, v = np.meshgrid(np.linspace(-0.110, 0.110, nx), np.linspace(-0.075, 0.075, ny))
    z = (0.01 + 0.060 * (v / 0.075)**2) if drape else np.full_like(u, 0.012)
    return (np.stack((u, v, z), -1).reshape(-1, 3) + box[:3]).tolist()


class TeamDesignTests(unittest.TestCase):
    def test_d4_towel_has_to_stay_on_the_table(self):
        case = cases.CASES["d4c1"]
        frame = {"objs": {"card_box": pose(0.40, 0.04, cases.TZ)}}
        frame["towel"] = [[0.36, -0.30, cases.TZ], [0.50, -0.30, cases.TZ]]
        self.assertEqual(score.score(case, timeline([frame] * 4))["total"], 7)
        frame["towel"][0][0] = 0.25
        self.assertEqual(score.score(case, timeline([frame] * 4))["total"], 4)
        frame["towel"][0][2] = 0.05
        self.assertEqual(score.score(case, timeline([frame] * 4))["total"], 0)

    def test_public_d1_retest_checks_the_whole_tape_roll(self):
        case = cases.CASES["d1a"]
        self.assertEqual(case["objects"], cases.CASES["d1c1"]["objects"])
        frame = {"objs": {"box": pose(0.44, 0.2, cases.TZ), "tape_red": pose(0.44, 0.2, cases.TZ + 0.014)}}
        self.assertTrue(score.tape_inside_box(frame, "tape_red"))
        frame["objs"]["tape_red"] = pose(0.44, 0.26, cases.TZ + 0.014)
        self.assertTrue(score.in_box(frame, "tape_red"))
        self.assertFalse(score.tape_inside_box(frame, "tape_red"))
        frame["objs"]["tape_red"] = [0.44, 0.2, cases.TZ + 0.060, 0, 2**-0.5, 0, 2**-0.5]
        self.assertTrue(score.in_box(frame, "tape_red"))
        self.assertFalse(score.tape_inside_box(frame, "tape_red"))

    def test_d3_requires_its_own_base_and_three_seconds(self):
        case = cases.CASES["d3c3"]
        frame = cube_scene(case)
        for i, key in enumerate(case["cube_order"]):
            slot(frame, key, 0.037 if i < 2 else -0.037, i % 2)
        self.assertEqual(score.score(case, timeline([frame] * 6))["total"], 10)
        self.assertFalse(score.pair_stable(timeline([frame] * 3), case["cube_order"], 1))
        n = case["cube_order"]
        slot(frame, n[2], 0.037, 2)
        slot(frame, n[3], 0.037, 3)
        self.assertEqual(score.score(case, timeline([frame] * 6))["total"], 4)

    def test_d3_last_single_and_restore_first_pair(self):
        odd = cases.CASES["d3b4"]
        frame = cube_scene(odd)
        for i, key in enumerate(odd["cube_order"]):
            slot(frame, key, 0.037 if i < 2 else -0.037, i % 2)
        self.assertEqual(score.score(odd, timeline([frame] * 6))["total"], 10)

        case = cases.CASES["d3c5"]
        initial = cube_scene(case)
        on_plate = deepcopy(initial)
        for i in (0, 1):
            slot(on_plate, case["cube_order"][i], 0.037, i)
        event = {**on_plate, "events": [{"kind": "unstack_pair_top"}]}
        removed = deepcopy(on_plate)
        top = case["cube_order"][1]
        removed["objs"][top] = initial["objs"][top]
        final = deepcopy(on_plate)
        for i in (2, 3):
            slot(final, case["cube_order"][i], -0.037, i % 2)
        frames = [initial] * 3 + [on_plate] * 4 + [event, removed, on_plate] + [final] * 4
        self.assertEqual(score.score(case, timeline(frames))["total"], 10)
        self.assertEqual(score.score(case, timeline([final] * 6))["total"], 8)

    def test_d5_requires_fold_before_storage_and_all_points_inside(self):
        case = cases.CASES["d5c1"]
        box = pose(0.44, -0.115, cases.TZ)
        start = {"objs": {"box": box}, "towel": textile().tolist()}
        folded = {**start, "towel": textile("long").tolist()}
        boxed = {**start, "towel": inside(box)}
        hanging = deepcopy(boxed)
        hanging["towel"][5][1] = box[1] + 0.15
        held = {**boxed, "tips": {"left": boxed["towel"][0]}, "gap": {"left": 0.015}}
        twice = {**start, "towel": textile("twice").tolist()}
        prefix = [start] * 3
        for frames, points in (([boxed], 0), ([folded, boxed], 10), ([folded, hanging], 4),
                               ([folded, held], 4), ([folded, twice, boxed], 4)):
            self.assertEqual(score.score(case, timeline(prefix + frames))["total"], points, str(points))

    def test_original_cloth_grid_supports_single_fold(self):
        nx, ny = score.TOWEL_NX, score.TOWEL_NY
        x, y = np.meshgrid(np.linspace(-0.15, 0.15, nx), np.linspace(-0.20, 0.20, ny))
        z = np.full_like(x, cases.TZ + 0.005)
        frame = {"objs": {}, "towel": np.stack((x + 0.46, y, z), -1).reshape(-1, 3).tolist()}
        self.assertFalse(score.d5_folded(frame, "towel"))
        y = -np.abs(y)
        z[ny // 2 + 1:] += 0.006
        frame["towel"] = np.stack((x + 0.46, y, z), -1).reshape(-1, 3).tolist()
        self.assertTrue(score.d5_folded(frame, "towel"))

    def test_public_d5_retest_requires_cloth_clear_of_box_walls(self):
        case = cases.CASES["d5a"]
        self.assertEqual(case["towel_order"], ["towel", "towel2"])
        self.assertNotIn("spread it flat before", case["instr"])
        box = pose(0.44, 0.425, cases.TZ)
        stored = {"objs": {"box": box}, "towel": inside(box)}
        self.assertTrue(score.d5_released_in_box(stored, "towel", cases.BOX_WALL))
        stored["towel"][5][1] = box[1] + cases.BOX_W / 2 - cases.BOX_WALL / 2
        self.assertTrue(score.d5_released_in_box(stored, "towel"))
        self.assertFalse(score.d5_released_in_box(stored, "towel", cases.BOX_WALL))

    def test_d5_requires_release_order_and_refold(self):
        case = cases.CASES["d5c4"]
        box = pose(0.44, -0.115, cases.TZ)
        flat = textile().tolist()
        fold = textile("long").tolist()
        boxed = inside(box)
        start = {"objs": {"box": box}, "towel": flat, "towel2": flat}
        first, second = case["towel_order"]
        first_fold = {**start, first: fold}
        first_in = {**start, first: boxed}
        second_fold = {**first_in, second: fold}
        final = {**first_in, second: boxed}
        seq = [start] * 3 + [first_fold, first_in, second_fold, final]
        self.assertEqual(score.score(case, timeline(seq))["total"], 10)
        wrong = [start] * 3 + [{**first_fold, second: fold}, first_in, second_fold, final]
        self.assertEqual(score.score(case, timeline(wrong))["total"], 8)

        disturb_case = cases.CASES["d5c5"]
        opened = {**start, "events": []}
        referee = {**start, "towel": fold, "events": [{"kind": "open_towel_fold"}]}
        again = {**start, "towel": fold}
        self.assertEqual(score.score(disturb_case, timeline([start] * 3 + [referee, opened, again, final]))["total"], 10)
        self.assertEqual(score.score(disturb_case, timeline([start] * 3 + [referee, opened, final]))["total"], 3.2)

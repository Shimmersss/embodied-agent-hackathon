"""Opt-in towel and packing policy for the independent new-demo4 run."""
import base64
import hashlib
import io
import json
import math
import os
import re
import threading
from contextvars import copy_context

import agent_proxy as ap
from agent_struct import StructAgent
from deepseek import image_part, parse_json
from PIL import Image, ImageDraw, ImageOps


MOVE_TOWEL = "Move the large towel aside."
A_BOARD_CASE_1 = "掀开毛巾放到桌面一侧"
A_BOARD_CASE_1_GRASP = "Grasp two corners of the large towel, one with each gripper."
TOWEL = "Pick up the large towel."
TOWEL_RETRY = "Pinch the edge of the large towel and lift it."
PARK = "Lower the held towel onto a clear part of the tabletop and release it."
PARK_AWAY = ("Move the held towel toward your {side} arm, and release it fully onto the clear tabletop "
             "on your {side}-hand side.")
BOX_PROMPT = """Find the open brown storage box in this head camera image of a table. Return only JSON.
Use {"box": "left"} or {"box": "right"} for the side of the image the box is on, or {"box": "absent"}."""
HOLD = "conformance check"
# Fixed wording for WALL-X commands and the DeepSeek prop guide (operator, 11-28 16:4x).
OBJECTS = {
    "red tape roll": "red ribbon roll",
    "playing-card box": "white box",  # WALL-X did not know "playing-card box" (operator, 11-28 17:1x)
    "tissue pack": "blue tissue pack",
    "battery": "cylindrical battery",
    "AA battery": "slender AA battery",
}
# Fixed packing order and wording (operator, 11-28 16:5x): one sentence per item, no positions or "held" taken
# from DeepSeek's looks, since a wrong look then turned into a wrong command.
PACK_ORDER = ("red tape roll", "playing-card box", "battery", "AA battery", "tissue pack")
SIDES = {"left", "center", "right"}
# Verbatim (Chinese) case instructions name the props; the most specific word is matched first.
ITEM_WORDS = (("1号电池", ("battery",)), ("一号电池", ("battery",)), ("5号电池", ("AA battery",)),
              ("五号电池", ("AA battery",)), ("电池", ("battery", "AA battery")), ("纸巾", ("tissue pack",)),
              ("纸牌盒", ("playing-card box",)), ("扑克", ("playing-card box",)), ("白色盒子", ("playing-card box",)),
              ("白盒", ("playing-card box",)), ("丝带卷", ("red tape roll",)),
              ("胶带", ("red tape roll",)), ("AA battery", ("AA battery",)), ("battery", ("battery", "AA battery")),
              ("tissue", ("tissue pack",)), ("card box", ("playing-card box",)), ("playing-card", ("playing-card box",)),
              ("white box", ("playing-card box",)),
              ("tape", ("red tape roll",)), ("ribbon", ("red tape roll",)))
PACK_WORDS = ("收纳盒", "放进", "放入", "入盒", "盒中", "盒内", "box")


COUNT_WORDS = {"一": 1, "两": 2, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6,
               "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}


def expected_items(text):
    """How many items the verbatim task says the towel hides ("四件物品" -> 4), or None."""
    text = str(text or "")
    match = re.search(r"([一两二三四五六]|\d)\s*件", text) or re.search(
        r"\b(one|two|three|four|five|six|\d)\s+(?:items|objects|props)\b", text.lower())
    if not match:
        return None
    word = match.group(1)
    return int(word) if word.isdigit() else COUNT_WORDS.get(word)


LEAVE_WORDS = ("不要动", "别动", "不动", "不要碰", "别碰", "不碰", "不要移动", "勿动", "保留", "留在原位")
HAND_TOWEL_WORDS = ("擦手巾", "擦手纸", "手巾", "hand towel", "paper towel")


def leaves_hand_towel(text):
    """The task says to leave the 擦手巾 alone. It may be a small cloth beside the box or the tissue pack the
    operator laid out (11-28 17:09), so the tissue pack is left too unless the item count needs it."""
    for clause in re.split(r"[，,。；;！!]", str(text or "")):
        low = clause.lower()
        if any(word in low for word in HAND_TOWEL_WORDS) and (
                any(word in clause for word in LEAVE_WORDS) or "not move" in low or "not touch" in low):
            return True
    return False


def excluded_items(text):
    """Props a clause says to leave alone ("不要动纸巾", "电池别动"). A clause naming no known prop ("其他物品不要动",
    "不要动擦手巾": the A-board hand towel is not a prop) excludes nothing."""
    found = []
    for clause in re.split(r"[，,。；;！!]", str(text or "")):
        low = clause.lower()
        if not (any(word in clause for word in LEAVE_WORDS)
                or any(word in low for word in ("leave the", "don't move", "do not move", "do not touch"))):
            continue
        rest = clause
        for word, names in ITEM_WORDS:
            if word.lower() in rest.lower():
                found.extend(name for name in names if name not in found)
                rest = re.sub(re.escape(word), " ", rest, flags=re.IGNORECASE)
    return tuple(found)


def task_scope(text):
    """Read the operator's verbatim task: ("none", ()) uncover only, ("only", items) or ("all", ())."""
    text = str(text or "")
    low = text.lower()
    if not any(word in low for word in PACK_WORDS):
        return "none", ()
    clause = None
    if "只" in text:
        clause = text[text.index("只"):]
    elif " only " in f" {low} ":
        clause = low[low.index("only"):]
    if clause is None:
        return "all", ()
    clause = clause.split("；")[0].split(";")[0].split("，其他")[0]
    items = []
    for word, names in ITEM_WORDS:
        if word.lower() in clause.lower():
            items.extend(name for name in names if name not in items)
            clause = clause.replace(word, " ")
    return ("only", tuple(items)) if items else ("all", ())


PROP_GUIDE = "\n".join(f"{key}: {description}" for key, description in OBJECTS.items())
OBJECT_STATES = {"inside", "held", "table", "off_table", "unclear"}
TOWEL_STATES = {"parked", "held", "lifted", "covering", "unclear"}
UNSAFE_UNCOVER = {"in_box": "Large towel is in or on the box",
                  "other_held": "A gripper is holding an object other than the large towel"}
PLAN_PROMPT = """Compare the before and after photos of the same table. Return JSON only.
Identify the open brown storage box in the after image with box = left, right, absent, or unclear.
Report footprint = clear, covered, or unclear. Clear means the table area covered by the large towel in
the before image is now visibly exposed. If the towel still occupies the original area, use covered.
For each identifiable item that was under the LARGE towel, report its name with "clear" (on open table) or
"near_towel" (beside or touching the towel). Use only these names: """ + ", ".join(OBJECTS) + """.
Ignore objects that were already visible outside the towel, both towels, and anything uncertain.
Add locations for visible targets using left, center, or right, as seen in the head image.
Use {"box":"left","footprint":"clear","targets":{"red tape roll":"clear"},"locations":{"red tape roll":"right"}}.
Prop appearances:\n""" + PROP_GUIDE
UNCOVER_PROMPT = """Compare the starting head image with the current labelled head and wrist views. Return only JSON.
Use the first applicable state:
1. other_held: the fingertips visibly grip another object, such as a dark circular tape roll. Fabric nearby
   does not change what the fingers are gripping.
2. in_box: the large towel rests inside the brown box, on its rim, or drapes into its opening. Use this even
   if the original covered area is now exposed, or a gripper is touching that towel.
3. held: the large towel fabric is visibly pinched between fingertips or hanging from their contact point.
   A closed or open jaw hovering near fabric is not a grasp. Name the gripper that holds the fabric.
4. parked: the large towel is fully released on the tabletop to one side, with a visible gap from the box,
   and the original covered area is exposed. Use towel_gripper = none.
5. covering: the released towel still covers its original tabletop area, outside the box.
6. unclear: the towel location or what the fingers are gripping cannot be confirmed.
Return {"towel":"covering","towel_gripper":"none","objects":{}} with towel_gripper left, right, both or none."""
CHECK_PROMPT = """Inspect the labelled head and wrist images. Return only JSON with towel, towel_gripper and objects.
towel: parked (large towel released, to the side, no targets covered), held (fabric visibly pinched between
closed fingertips or hanging from them), covering, or unclear. Open fingers above fabric do not hold it.
towel_gripper: left, right, both, or none. Only name grippers that visibly pinch the large towel.
objects: map each requested name to inside, held, table, off_table, or unclear. Inside requires the released
item wholly inside the brown box walls and below its rim. Use unclear when identity or location is obscured.
Add locations for targets on the table, using left, center, or right in the head view.
Use {"towel":"parked","towel_gripper":"none","objects":{"red tape roll":"table"},"locations":{"red tape roll":"center"}}.
Prop appearances:\n""" + PROP_GUIDE

EXPOSED_PROMPT = ("\nAlso return exposed: the list of these items that are now completely visible and not under any "
                  "towel: " + ", ".join(OBJECTS) + ". Example: \"exposed\": [\"battery\", \"tissue pack\"].")
UNCOVER_PROMPT += EXPOSED_PROMPT

# Scripted towel toss: once the towel is pinched, the relay stops asking WALL-X (which keeps folding the lifted towel)
# and sends these rows itself. Agent frame = measured pose minus the session's first pose (x forward, y to the robot's
# left, z up, metres); gripper normalized 0 closed .. 1 at the API maximum. Bounds follow the 12:54 run's arm range.
TOSS = "scripted towel toss"
TOWEL_LIFT = "Lift the large towel straight up."
EXPOSED_ENOUGH = 4  # items visible in one look when the task gives no count: stop fussing with the towel
LOOK_TIMEOUT_S = 45
LOOK_MAX_TOKENS = 12000  # 6000 ran out mid-reasoning and returned empty answers (11-28 17:21)
MAX_TOSS_ROUNDS = 5  # tosses before the plan accepts whatever is visible (empty tosses cost about 6.5 s each)
MAX_INVENTORY_RECHECKS = 2  # before the finish: compare with the start view again for items the plan missed
MAX_ITEM_ROUNDS = 2  # packing rounds per item before it is left where it is (no endless grabbing on the table)
TOSS_TRIGGER_Z = 0.07  # every holding arm measured this high above its starting pose: the towel is off the table
# Measured grasp while uncovering (normalized jaw, metres above the starting pose): a jaw that opened near the table and
# then closed there is holding the towel. Run 14:51: left closed at chunk 8, right at 12, both above 0.07 m at 14, while
# DeepSeek took 17-35 s per look and never reported the grasp.
GRASP_OPEN = 0.15
GRASP_CLOSED = 0.05
GRASP_LOW_Z = 0.04
TOSS_LIFT_Z = 0.40  # operator request 11-28 15:00: lift 0.4 m, carry 0.4 m sideways
TOSS_RELEASE_Z = 0.04
TOSS_AFTER_Z = 0.14
TOSS_SWEEP_M = 0.40  # sideways carry from the grasp; WALL-X itself reached 0.25 m sideways, 0.23 m up
TOSS_REACH_X = (0.05, 0.22)  # keep the grasp's forward distance, within the range WALL-X itself reached
TOSS_OPEN = 0.6
TOSS_SPEED = 0.22  # m/s; WALL-X's own rows reach 0.17-0.19 m/s (95th percentile, 12:54 run)
TOSS_ROW_DT = 0.0337
# Relative to each arm's starting pose; the outward y and the height go past anything recorded on the real arms.
TOSS_BOUNDS = {"follow1_pos": ((-0.02, 0.27), (-0.40, 0.40), (0.0, 0.42)),
               "follow2_pos": ((-0.02, 0.27), (-0.40, 0.40), (0.0, 0.42))}
ARM_KEYS = {"left": "follow1_pos", "right": "follow2_pos"}
SIDEWAYS = {"left": 1.0, "right": -1.0}  # +y is the robot's left in each arm frame


class TowelToss:
    """Precomputed rows once the lifted towel is in the air. One arm keeps the towel: it lifts it high, carries it
    out to ITS OWN side (left arm left, right arm right), lowers it, opens and rises. The other arm only opens its jaw
    where it is. The arm on the side away from the box carries (the toss starts only with both jaws on the towel).
    The relay forwards `valid` rows per request in place of WALL-X's reply.

    Never toward the other arm: 11-28 15:35 the left arm alone held the towel and was sent 0.32 m to the robot's
    right (the side away from the box) and hit the right arm. `_check_clearance` refuses any such rows."""

    def __init__(self, state, carriers, side):
        import numpy as np

        self.np = np
        carriers = tuple(carriers)
        self.carrier = side if side in carriers else carriers[0]
        self.carriers = (self.carrier,)
        start = {arm: np.asarray(state[key], float)[:7].copy() for arm, key in ARM_KEYS.items()}
        p = start[self.carrier]
        lift_z = min(max(p[2] + 0.06, TOSS_LIFT_Z), 0.42)
        x = min(max(p[0], TOSS_REACH_X[0]), TOSS_REACH_X[1])
        y = p[1] + SIDEWAYS[self.carrier] * TOSS_SWEEP_M  # outward only, whatever side the box is on
        targets = {}
        for arm in ARM_KEYS:
            q = start[arm]
            if arm == self.carrier:
                targets[arm] = [(q[:3], 0.0, 6), ((q[0], q[1], lift_z), 0.0, 6), ((x, y, lift_z), 0.0, 6),
                                ((x, y, TOSS_RELEASE_Z), 0.0, 6), (None, TOSS_OPEN, 10),
                                (None, TOSS_OPEN, 15), ((x, y, TOSS_AFTER_Z), TOSS_OPEN, 6)]
            else:
                # the other hand only opens where it is: tossing right is the right hand's job alone (and vice versa)
                targets[arm] = [(q[:3], TOSS_OPEN, 6)] + [(None, TOSS_OPEN, 1)] * 6
        current = {arm: np.r_[self._clip(arm, start[arm][:3]), min(max(start[arm][6], 0.0), TOSS_OPEN)] for arm in ARM_KEYS}
        out = {arm: [] for arm in ARM_KEYS}
        for step in range(len(targets["left"])):
            goal = {}
            for arm in ARM_KEYS:
                xyz, jaw, _ = targets[arm][step]
                goal[arm] = np.r_[self._clip(arm, current[arm][:3] if xyz is None else xyz), jaw]
            distance = max(np.linalg.norm(goal[arm][:3] - current[arm][:3]) for arm in ARM_KEYS)
            minimum = max(targets[arm][step][2] for arm in ARM_KEYS)
            count = max(minimum, int(math.ceil(distance / (TOSS_SPEED * TOSS_ROW_DT))))
            for index in range(1, count + 1):
                for arm in ARM_KEYS:
                    out[arm].append(current[arm] + (goal[arm] - current[arm]) * index / count)
            current = goal
        self.rows = {}
        for arm, rows in out.items():
            rows = np.asarray(rows)
            rotation = np.tile(start[arm][3:6], (len(rows), 1))
            self.rows[ARM_KEYS[arm]] = np.column_stack((rows[:, :3], rotation, rows[:, 3]))
        self._check_clearance(start)
        self.cursor = 0

    def _check_clearance(self, start):
        """The gap between the arms may only grow: the carrier never moves inward of where it started, the free
        arm never leaves its x/y. Raises ValueError (the toss is skipped) otherwise."""
        np = self.np
        for arm, key in ARM_KEYS.items():
            rows = self.rows[key]
            if arm == self.carrier:
                inward = (rows[:, 1] - start[arm][1]) * SIDEWAYS[arm]
                if inward.min() < -0.002:
                    raise ValueError(f"toss would move the {arm} arm {-inward.min():.3f} m toward the other arm")
            elif np.abs(rows[:, :2] - start[arm][:2]).max() > 0.002:
                raise ValueError(f"toss would move the free {arm} arm sideways")

    @staticmethod
    def _clip(arm, xyz):
        return [min(max(float(value), low), high) for value, (low, high) in zip(xyz, TOSS_BOUNDS[ARM_KEYS[arm]])]

    @property
    def total(self):
        return len(self.rows["follow1_pos"])

    @property
    def finished(self):
        return self.cursor >= self.total

    def next_rows(self, horizon, valid):
        """`horizon` rows per arm from the cursor (the last row repeats past the end); the robot runs `valid` of them."""
        np = self.np
        index = np.minimum(np.arange(self.cursor, self.cursor + horizon), self.total - 1)
        self.cursor += valid
        return {key: rows[index] for key, rows in self.rows.items()}


LOOK_EVERY = 8
MIN_LOOK_CHUNKS = 3  # uncovering: motion chunks after a verdict before the next background look
CASE_1_LOOK_CHUNKS = 1
PICKUP_RETRY_CHUNKS = 16
PACK_CHUNKS = 24
OPEN_GRIPPER = 0.30  # normalized position, around 0.46 rad on the onsite G gripper


def risk_label(value):
    """Plan risk as clear / near_towel. Run 20261128_101827 got "beside/touching towel", "touching", "open table"."""
    if not isinstance(value, str):
        return None
    text = value.strip().lower().replace("_", " ")
    if any(word in text for word in ("near", "touch", "beside", "towel", "under", "partly")):
        return "near_towel"
    if any(word in text for word in ("clear", "open", "free", "table")):
        return "clear"
    return None


def split_states(values, locations=None):
    """Accept {"name": "table"} and nested {"name": {"state"|"status": "table", "location": "center"}}."""
    states, sides = {}, dict(locations) if isinstance(locations, dict) else {}
    for name, value in values.items():
        if isinstance(value, dict):
            if value.get("location") in SIDES:
                sides.setdefault(name, value["location"])
            value = value.get("state", value.get("status"))
        states[name] = value
    return states, sides


class Background:
    """One visual check running beside the motion loop (inline=True runs it at once, for tests)."""

    def __init__(self, work, inline=False):
        self._finished = threading.Event()
        self._result = self._error = None
        if inline:
            self._run(work)
        else:
            context = copy_context()
            threading.Thread(target=context.run, args=(self._run, work), daemon=True, name="new-d4-look").start()

    def _run(self, work):
        try:
            self._result = work()
        except Exception as exc:  # re-raised to the request thread by result()
            self._error = exc
        finally:
            self._finished.set()

    def done(self):
        return self._finished.is_set()

    def result(self):
        if self._error is not None:
            raise self._error
        return self._result


def review_image(views):
    """One labelled image, keeping the overview larger than either wrist."""
    panels = (("Head overview", "camera_front", (0, 18), (640, 352)),
              ("Left wrist", "camera_left", (0, 388), (320, 176)),
              ("Right wrist", "camera_right", (320, 388), (320, 176)))
    image = Image.new("RGB", (640, 564))
    labels = ImageDraw.Draw(image)
    for label, key, (x, y), size in panels:
        if views.get(key):
            with Image.open(io.BytesIO(base64.b64decode(views[key]))) as camera:
                image.paste(ImageOps.contain(camera.convert("RGB"), size), (x, y))
            labels.text((x + 5, y - 16), label, fill="white")
    output = io.BytesIO()
    image.save(output, "JPEG", quality=85)
    return base64.b64encode(output.getvalue()).decode("ascii")


class NewDemo4Agent(StructAgent):
    holds_for_review = True  # the relay holds both arms while this policy reviews (see OnsiteAgent.policy_holds)

    def __init__(self):
        super().__init__()
        # Every look runs beside the motion, so a slow answer beats a timeout (11-28 15:14: 5-20 s replies, a
        # quarter cut off at 25 s, and the last item was never confirmed). Set directly: the relay's
        # DEEPSEEK_TIMEOUT=30 cap is meant for the structured demos, which wait on their looks.
        self.llm.timeout = LOOK_TIMEOUT_S
        self.checks = self.bad_looks = self.move_chunks = 0
        self.streaks = {}
        self.last_picture = None
        self.phase = "uncover"
        self.before = None
        self.targets = []
        self.deferred = set()
        self.rounds = {}  # item -> packing rounds that ran out of chunks
        self.given_up = set()  # items no longer grabbed or required for the finish
        self.inventory_rechecks = 0
        self.inventory_settled = False
        self.aa_named = False  # the task names a 5-hao / AA battery; otherwise an "AA battery" sighting is the D cell
        self.excluded = ()  # props the task says to leave alone
        self.soft_leave = ()  # props the task may mean by 擦手巾: left alone unless the item count needs them
        self.watch = ()  # props in view that must stay where they are ("只把电池…其他物品不要动", "不要动纸巾")
        self.put_back = None  # a watched prop seen in a jaw: WALL-X puts it back down before anything else
        self.moved_watch = set()
        self.current = None
        self.box = None
        self.locations = {}
        self.held_targets = set()
        self.holding_towel = False
        self.towel_pickup = TOWEL
        self.command_chunks = 0  # motion chunks sent under the current command
        self.verdict_chunks = 0  # motion chunks since the last uncover verdict was applied
        self.pending = None  # the one background DeepSeek look (any phase)
        self.background = True
        self.box_task = None  # background read of the box side from the starting view
        self.park_side = None  # table side away from the box, named in the put-down command
        self.final_looks = 0
        self.empty_plans = 0
        self.scope, self.wanted = "all", ()
        self.expected = None  # item count named in the task
        self.planned = False
        self.pause_reason = None
        self.toss = None  # TowelToss in progress: the relay sends its rows instead of WALL-X's
        self.toss_resume = None
        self.tosses = 0
        self.look_extra = {}  # from the latest look: the gripper pinching the towel and the exposed items
        self.armed = None  # gripper(s) holding the towel (measured or seen); the toss starts once they are lifted
        self.armed_by = None  # "look" or "measured"
        self.grasp = dict.fromkeys(ARM_KEYS)  # per arm: None, "open" near the table, "closed" there after opening
        self.after_toss = False
        self.box_hint = None
        # The toss starts only once both jaws hold the towel; then the hand on the side away from the box keeps it
        # and carries it out to its own side (box left -> right hand to the right; right when the box side cannot
        # be read), and the other hand lets go. Never toward the box, never across (operator rules, 11-28).
        self.carry_side = None
        self.pending_phase = self.pending_front = None

    def _ask(self, prompt, parts):
        return parse_json(self.llm.chat(prompt, parts, max_tokens=LOOK_MAX_TOKENS, retries=1))

    def _plan_ask(self, front):
        return self._ask(PLAN_PROMPT, [{"type": "text", "text": "Before uncovering:"}, image_part(self.before),
                                       {"type": "text", "text": "After uncovering:"}, image_part(front)])

    def _plan(self, front):
        return self._apply_plan(self._plan_ask(front), front)

    def _battery_names(self, targets):
        """The A-board battery is a D cell; standing upright it was reported as an AA battery (11-28 16:50)."""
        if isinstance(targets, dict) and "AA battery" in targets and not self.aa_named:
            value = targets.pop("AA battery")
            targets.setdefault("battery", value)
            ap.log(event="new_d4_battery_name", reported="AA battery", used="battery")
        return targets

    def _apply_plan(self, data, front):
        targets = data.get("targets")
        locations = data.get("locations")
        if isinstance(targets, dict):
            targets, locations = split_states(targets, locations)
            targets = {key: risk_label(value) for key, value in targets.items()}
            targets = self._battery_names(targets)
        box = data.get("box")
        footprint = data.get("footprint")
        enough = self.expected or EXPOSED_ENOUGH
        if isinstance(targets, dict) and len(targets) >= enough and footprint != "clear":
            ap.log(event="new_d4_plan_exposed", footprint=footprint, items=sorted(targets))
            footprint = "clear"  # the items are out: pack them and leave the towel where it is
        if footprint == "covered":
            return self._uncover_again("original towel footprint still covered")
        if footprint != "clear":
            raise ValueError("The original towel footprint is not visibly clear")
        if (box not in ("left", "right", "absent") or not isinstance(targets, dict)
                or any(key not in OBJECTS or value not in ("clear", "near_towel") for key, value in targets.items())):
            raise ValueError("No reliable inventory or open box position")
        # The towel stage ends only when the items the task names are all in view; otherwise grab and toss again.
        if self.tosses < MAX_TOSS_ROUNDS:
            if self.scope == "only" and not set(targets) & set(self.wanted):
                return self._uncover_again("requested item not visible yet", seen=sorted(targets))
            if self.scope == "all" and self.expected and len(targets) < self.expected:
                return self._uncover_again(f"{len(targets)} of {self.expected} items visible", seen=sorted(targets))
        untouched = []
        if self.scope == "only":
            untouched = sorted(set(targets) - set(self.wanted))
            targets = {key: value for key, value in targets.items() if key in self.wanted}
            if untouched:
                ap.log(event="new_d4_leave_in_place", items=untouched, wanted=list(self.wanted))
        left = sorted(set(targets) & set(self.excluded))
        if left:
            targets = {key: value for key, value in targets.items() if key not in self.excluded}
            ap.log(event="new_d4_leave_in_place", items=left, reason="task says not to move")
        soft = sorted(set(targets) & set(self.soft_leave))
        if soft and self.expected and len(targets) - len(soft) < self.expected:
            ap.log(event="new_d4_hand_towel_counted", items=soft, expected=self.expected)  # it is one of the N
        elif soft:
            targets = {key: value for key, value in targets.items() if key not in soft}
            left = sorted(set(left) | set(soft))
            ap.log(event="new_d4_leave_in_place", items=soft, reason="hand towel (擦手巾) not to move")
        if self.scope == "all" and self.expected and len(targets) > self.expected:
            targets = self._cap(targets)
        if box == "absent" and targets:
            raise ValueError("Exposed targets were reported without a visible open box")
        self.empty_plans = self.empty_plans + 1 if not targets else 0
        if not targets and self.empty_plans < 2:
            ap.log(event="new_d4_inventory_recheck", reason="empty inventory needs another exposed view")
            return False
        self.targets = sorted(targets, key=PACK_ORDER.index)
        self.items.extend({"c": item, "status": "todo"} for item in self.targets)
        self.planned = True
        self.box = box
        self.watch = tuple(sorted(set(untouched) | set(left), key=PACK_ORDER.index))
        self._record_locations(locations, targets)
        self._save({"camera_front": front}, "new_d4_plan")
        ap.log(event="plan", demo="d4", variant="new-demo4", items=self.targets, box_side=box,
               locations=self.locations, risks=targets, watch=list(self.watch))
        return True

    def _cap(self, targets):
        """Keep no more items than the task names: a second battery name for the same cell goes first, then items
        only reported beside the towel, then the later props in the guide."""
        keep = dict(targets)
        if "battery" in keep and "AA battery" in keep:
            keep.pop("AA battery")
        ranked = sorted(keep, key=lambda item: (keep[item] != "clear", tuple(OBJECTS).index(item)))
        keep = {item: keep[item] for item in ranked[:self.expected]}
        ap.log(event="new_d4_plan_capped", expected=self.expected, kept=sorted(keep),
               dropped=sorted(set(targets) - set(keep)))
        return keep

    def _inventory_open(self):
        """Look for missed items before the finish: when the task gives no count, or fewer were planned."""
        if (self.scope != "all" or self.inventory_settled or self.inventory_rechecks >= MAX_INVENTORY_RECHECKS
                or self.before is None):
            return False
        return self.expected is None or len(self.targets) < self.expected

    def _merge_inventory(self, data):
        """Add items a later before/after comparison finds (11-28 16:50: an arm hid the card box in the plan view)."""
        targets = data.get("targets") if isinstance(data, dict) else None
        if not isinstance(targets, dict):
            raise ValueError("No inventory in the recheck")
        targets, locations = split_states(targets, data.get("locations"))
        targets = {key: risk_label(value) for key, value in targets.items() if key in OBJECTS}
        targets = {key: value for key, value in self._battery_names(targets).items() if value}
        known = {item["c"] for item in self.items[1:]}
        new = {key: value for key, value in targets.items() if key not in known and key not in self.excluded
               and not (key in self.soft_leave and not self.expected)}
        if self.scope == "only":
            new = {key: value for key, value in new.items() if key in self.wanted}
        if self.expected:
            room = max(self.expected - len(known), 0)
            ranked = sorted(new, key=lambda item: (new[item] != "clear", PACK_ORDER.index(item)))
            new = {item: new[item] for item in ranked[:room]}
        if not new:
            self.inventory_settled = True
            self.phase = "final"
            ap.log(event="new_d4_inventory_complete", items=self.targets)
            return
        self.items.extend({"c": item, "status": "todo"} for item in sorted(new, key=PACK_ORDER.index))
        self.targets = sorted(set(self.targets) | set(new), key=PACK_ORDER.index)
        self._record_locations(locations, list(new))
        self.current = sorted(new, key=PACK_ORDER.index)[0]
        self.phase, self.move_chunks = "pack", 0
        self.streaks["final"] = 0
        ap.log(event="new_d4_inventory_added", items=sorted(new), targets=self.targets)

    def _uncover_again(self, reason, **details):
        self.phase = "uncover"
        self._disarm()
        self.items[0]["status"] = "todo"
        self.streaks["parked"] = self.empty_plans = 0
        ap.log(event="new_d4_uncover_retry", reason=reason, tosses=self.tosses, **details)
        return False

    def _look(self, views, state=None):
        current = image_part(review_image(views))
        case_one = self.phase == "uncover" and self.towel_pickup == A_BOARD_CASE_1_GRASP
        if self.phase == "uncover":
            prompt = UNCOVER_PROMPT
            if case_one:
                prompt += ("\nFor this task, use towel_gripper = both only when each gripper visibly pinches a different "
                           "corner of the large towel. If the grippers are still holding the towel and it is visibly "
                           "raised clear of the playing-card box, use lifted instead of held. Use held if it still "
                           "rests on or covers the card box. Parked requires the playing-card box to be completely uncovered.")
            result = self._ask(prompt, [{"type": "text", "text": "Starting head view:"}, image_part(self.before),
                                                {"type": "text", "text": "Current views:"}, current])
        else:
            names = list(self.targets) + [item for item in self.watch if item not in self.targets]
            result = self._ask(CHECK_PROMPT, [{"type": "text", "text": "Target names: " + json.dumps(names)}, current])
        towel, objects = result.get("towel"), result.get("objects")
        locations = result.get("locations")
        if isinstance(objects, dict):
            objects, locations = split_states(objects, locations)
        allowed = TOWEL_STATES | UNSAFE_UNCOVER.keys() if self.phase == "uncover" else TOWEL_STATES
        if isinstance(objects, dict) and self.phase != "uncover":
            watched = {item: objects.pop(item) for item in self.watch if item in objects and item not in self.targets}
        else:
            watched = {}
        if (not isinstance(towel, str) or towel not in allowed or not isinstance(objects, dict)
                or set(objects) != set(self.targets)
                or any(not isinstance(value, str) or value not in OBJECT_STATES
                       for value in list(objects.values()) + list(watched.values()))):
            raise ValueError("Incomplete Demo4 visual verdict")
        gripper = result.get("towel_gripper")
        if towel in ("held", "lifted") and not self._jaw_can_hold_towel(gripper, state):
            ap.log(event="new_d4_towel_veto", gripper=gripper)
            towel = "unclear"
        exposed = result.get("exposed")
        held_by = gripper if towel in ("held", "lifted") and gripper in ("left", "right", "both") else None
        self.look_extra = {
            "held_by": held_by,
            "toss_gripper": held_by,
            "toss_state": self.state if state is None else state,
            "exposed": sorted({item for item in exposed if item in OBJECTS}) if isinstance(exposed, list) else [],
            "watch": watched}
        if towel in ("held", "lifted") and gripper != "both" and (case_one or gripper != self._carry()):
            self.look_extra["toss_gripper"] = None  # both jaws, or the carrying hand alone (not in Case 1)
            if case_one:
                towel = "unclear"  # A-board Case 1: keep asking for the second corner
        if self.phase == "uncover" and towel == "parked" and gripper != "none":
            towel = "unclear"
        self.held_targets = {item for item, location in objects.items() if location == "held"}
        self._record_locations(locations, [item for item, location in objects.items()
                                                          if location == "table"])
        self.checks += 1
        self._save(views, f"new_d4_{self.checks:03d}")
        ap.log(event="new_d4_verify", phase=self.phase, target=self.current, towel=towel, objects=objects)
        return towel, objects

    def _record_locations(self, locations, targets):
        if isinstance(locations, dict):
            for item in targets:
                location = locations.get(item)
                if location in ("left", "center", "right"):
                    self.locations[item] = location

    def _destination(self):
        box = self.box if self.box in ("left", "right") else self.box_hint
        return f"{box} brown box" if box in ("left", "right") else "brown box"

    @staticmethod
    def pack_sentence(item, destination):
        return f"Put the {OBJECTS[item]} in the {destination}."

    def packing_command(self):
        return self.pack_sentence(self.current, self._destination())

    def _jaw_can_hold_towel(self, gripper, state=None):
        names = {"left": ("follow1_pos",), "right": ("follow2_pos",), "both": ("follow1_pos", "follow2_pos")}
        arms = names.get(gripper)
        state = self.state if state is None else state
        if not arms or state is None:
            return False
        try:
            positions = [float(state[name][6]) for name in arms]
        except (KeyError, TypeError, ValueError, IndexError):
            return False
        return all(math.isfinite(position) and position < OPEN_GRIPPER for position in positions)

    def _confirmed(self, key, condition):
        self.streaks[key] = self.streaks.get(key, 0) + 1 if condition else 0
        return self.streaks[key] >= 2

    def _select(self, objects=None):
        """Next item to pack: not done and not seen inside the box in the latest look (`objects`). Keeps the
        current one while it is still pending; skipped items get another round once nothing else is left."""
        objects = objects or {}
        pending = [item["c"] for item in self.items[1:] if item["status"] == "todo"
                   and objects.get(item["c"]) != "inside" and item["c"] not in self.given_up]
        ready = [item for item in pending if item not in self.deferred]
        if not ready and pending:
            ap.log(event="new_d4_retry_deferred", items=pending)
            self.deferred.clear()
            self.current = None  # start the new round from the first item again
            ready = pending
        choice = self.current if self.current in ready else next(iter(ready), None)
        if choice != self.current or self.phase != "pack":
            self.move_chunks = 0
        self.current = choice
        self.phase = "final" if choice is None else "pack"  # final: everything was seen inside once; confirm it

    # -- towel toss ------------------------------------------------------------------------------------------------
    def _arm(self, gripper, source="look"):
        """The towel is held (seen by a look, or measured): WALL-X lifts it; the toss starts once the arms are up."""
        if gripper != self.armed:
            ap.log(event="new_d4_armed", gripper=gripper, phase=self.phase, source=source)
        self.armed, self.armed_by = gripper, source
        self.holding_towel = True

    def _track_grasp(self):
        """Arm the toss from the measured jaws alone: open near the table, then closed there."""
        if self.phase != "uncover" or self.after_toss or self.toss is not None or self.state is None:
            return
        for arm, key in ARM_KEYS.items():
            try:
                z, jaw = float(self.state[key][2]), float(self.state[key][6])
            except (KeyError, TypeError, ValueError, IndexError):
                return
            if not (math.isfinite(z) and math.isfinite(jaw)):
                return
            if jaw >= GRASP_OPEN:
                self.grasp[arm] = "open" if z <= GRASP_LOW_Z else None
            elif jaw <= GRASP_CLOSED and self.grasp[arm] == "open" and z <= GRASP_LOW_Z:
                self.grasp[arm] = "closed"
                ap.log(event="new_d4_measured_grasp", arm=arm, z=round(z, 3), jaw=round(jaw, 3))
        closed = [arm for arm in ARM_KEYS if self.grasp[arm] == "closed"]
        if len(closed) == 2 and self.armed != "both":
            self._arm("both", "measured")
        elif (closed == [self._carry()] and self.armed is None and self.towel_pickup != A_BOARD_CASE_1_GRASP):
            # The carrying hand alone (right unless the box is on the right) may lift and toss the towel; the
            # box-side hand alone never does (11-28 17:19: WALL-X then put the towel in the box itself).
            self._arm(closed[0], "measured")

    def _carry(self):
        return self.carry_side or "right"

    def _disarm(self):
        self.armed, self.armed_by, self.holding_towel = None, None, False
        self.grasp = dict.fromkeys(ARM_KEYS)

    def _toss_ready(self):
        """Only the carrying hand matters once the towel is held (11-28 19:15: WALL-X let go with the other hand
        during the lift twice and the whole takeover was cancelled): the toss starts when that hand is still closed
        and up by TOSS_TRIGGER_Z; it is cancelled only when that hand opens."""
        carry = self._carry()
        if self.armed not in ("both", carry) or self.toss is not None or self.phase not in ("uncover", "pack", "park"):
            return False
        try:
            jaw = float(self.state[ARM_KEYS[carry]][6])
            height = float(self.state[ARM_KEYS[carry]][2])
            other = "left" if carry == "right" else "right"
            other_jaw = float(self.state[ARM_KEYS[other]][6])
        except (KeyError, TypeError, ValueError, IndexError):
            return False
        if not math.isfinite(jaw) or jaw >= OPEN_GRIPPER:
            ap.log(event="new_d4_disarmed", gripper=self.armed, carry=carry, jaw=jaw)
            self._disarm()  # the carrying hand let go of the towel
            return False
        if self.armed == "both" and (not math.isfinite(other_jaw) or other_jaw >= OPEN_GRIPPER):
            ap.log(event="new_d4_armed", gripper=carry, phase=self.phase, source="other hand let go")
            self.armed = carry  # keep going with the carrying hand alone
        return math.isfinite(height) and height >= TOSS_TRIGGER_Z

    def _start_toss(self):
        arms = ("left", "right") if self.armed == "both" else (self.armed,)
        try:
            self.toss = TowelToss(self.state, arms, self.carry_side or "right")
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            ap.log(event="new_d4_toss_skipped", error=str(exc))
            self._disarm()  # back to WALL-X; a fresh grasp is needed before another toss
            return False
        self.toss_resume = "pack" if self.phase in ("pack", "park") else "uncover"
        self.tosses += 1
        ap.log(event="new_d4_toss", held=list(arms), carrier=self.toss.carrier, rows=self.toss.total,
               resume=self.toss_resume, count=self.tosses, carry_side=self.carry_side or "right")
        return True

    def _start_release(self, held_by):
        """A jaw holds the towel after the uncover (while packing, or with every item in): put it down out of the
        way. Only the carrying hand ever moves it, out to its own side: the right hand when the box is on the left,
        in the middle or unknown, the left hand when the box is on the right (operator rule, 11-28 17:0x). One jaw
        on the towel counts only when it is that hand; never the left hand to the right or the right to the left."""
        arms = ("left", "right") if held_by == "both" else (held_by,)
        side = self.carry_side or "right"
        if side not in arms:
            ap.log(event="new_d4_release_skipped", held=list(arms), carry_side=side)
            return False
        try:
            if any(float(self.state[ARM_KEYS[arm]][6]) >= OPEN_GRIPPER for arm in arms):
                return False  # the measured jaw is open: the look is wrong or the towel is already let go
            self.toss = TowelToss(self.state, arms, side)
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            ap.log(event="new_d4_toss_skipped", error=str(exc))
            return False
        self.toss_resume = "pack"
        self.tosses += 1
        ap.log(event="new_d4_release", held=list(arms), carrier=self.toss.carrier, rows=self.toss.total)
        return True

    def _finish_toss(self):
        self.toss = None
        self._disarm()
        self.streaks = {key: 0 for key in self.streaks}
        self.last_picture = None
        self.move_chunks = self.verdict_chunks = 0
        if self.toss_resume == "pack":
            self.phase = "pack" if self.current else "final"
        elif self.scope == "none":
            self.phase, self.after_toss = "uncover", True  # uncover-only: keep still until a look judges the towel
        else:
            self.items[0]["status"] = "done"
            self.phase = "pack" if self.planned and self.current else "plan"
        ap.log(event="new_d4_toss_done", phase=self.phase, count=self.tosses)

    # -- decisions ---------------------------------------------------------------------------------------------------
    def _decide(self, towel, objects):
        extra, self.look_extra = self.look_extra, {}
        exposed = extra.get("exposed") or []
        if self.phase == "uncover":
            self.after_toss = False
            if towel in UNSAFE_UNCOVER:
                if self.scope == "none":
                    self.phase = "intervention"
                    self._note_pause(UNSAFE_UNCOVER[towel])
                    ap.log(event="new_d4_intervention", reason=towel)
                    return True
                # Towel in the box or an item already in hand: the items are what score now, so pack them.
                self.items[0]["status"] = "done"
                self._disarm()
                ap.log(event="new_d4_continue", reason=towel, exposed=exposed)
                self.phase = ("pack" if self.current else "final") if self.planned else "plan"
                self.move_chunks = 0
                return False
            if extra.get("toss_gripper") in ("both", self._carry()):
                self._arm(extra["toss_gripper"])
                return False
            if self.scope != "none" and len(exposed) >= (self.expected or EXPOSED_ENOUGH):
                # Enough items are out in the open: pack them, whatever the towel looks like.
                self.items[0]["status"] = "done"
                self._disarm()
                ap.log(event="new_d4_exposed", items=exposed, towel=towel)
                self.phase = ("pack" if self.current else "final") if self.planned else "plan"
                self.move_chunks = 0
                return False
            if self.streaks.get("parked", 0) > 0 and towel in ("held", "lifted", "unclear"):
                self.streaks["parked"] = 0
                return True
            if towel in ("covering", "parked") and self.armed_by == "look":
                self._disarm()  # a later look undoes a grasp only a look had reported; measured ones wait for the jaw
            if (self.scope != "none" and towel == "covering" and self.command_chunks >= PICKUP_RETRY_CHUNKS):
                # Looks come every few chunks, so the phrasing changes after a motion budget, not a look count.
                self.towel_pickup = TOWEL_RETRY if self.towel_pickup == TOWEL else TOWEL
                ap.log(event="new_d4_pickup_retry", instruction=self.towel_pickup, chunks=self.command_chunks)
            if self.scope != "none":
                if towel == "parked":
                    self.items[0]["status"] = "done"
                    ap.log(event="item_done", item=0, colour="towel")
                    self.phase = ("pack" if self.current else "final") if self.planned else "plan"
                    self.move_chunks = 0
                return False
            if self._confirmed("parked", towel == "parked"):
                self.items[0]["status"] = "done"
                ap.log(event="item_done", item=0, colour="towel")
                self.phase = "verified"  # the verbatim task only asks to uncover
                ap.log(event="new_d4_verified", variant="new-demo4", scope="none")
            return towel == "parked"
        if self.phase == "park":
            if self._confirmed("parked", towel == "parked"):
                self.phase = "pack"
                self.move_chunks = 0
            return False
        watch = extra.get("watch") or {}
        held_watch = [item for item in self.watch if watch.get(item) == "held"]
        if held_watch != ([self.put_back] if self.put_back else []):
            ap.log(event="new_d4_put_back", items=held_watch)
        self.put_back = held_watch[0] if held_watch else None
        for item, state in watch.items():
            if state == "inside" and item not in self.moved_watch:
                self.moved_watch.add(item)
                ap.log(event="new_d4_watched_item_moved", item=item)
        for index, item in enumerate(self.items[1:], 1):
            if self._confirmed(item["c"], objects[item["c"]] == "inside") and item["status"] != "done":
                item["status"] = "done"
                ap.log(event="item_done", item=index, colour=item["c"])
        all_inside = all(value == "inside" for item, value in objects.items() if item not in self.given_up)
        towel_in_hand = towel in ("held", "lifted")
        if towel_in_hand and extra.get("held_by"):
            # A jaw has the towel again (11-28 16:50: WALL-X picked it up while packing and dropped it in the box):
            # that hand puts it down at once, then packing goes on with the same item.
            if all_inside:
                self._select(objects)  # every item was seen inside: nothing is left to pack after the put-down
            if self._start_release(extra["held_by"]):
                self.streaks["final"] = self.streaks["held_towel"] = 0
                return False
        if self._confirmed("final", all_inside and not towel_in_hand and not self.put_back):
            # Two looks in a row with every item in the box: the task is done, hold still from here.
            for index, item in enumerate(self.items[1:], 1):
                if item["status"] != "done":
                    item["status"] = "done"
                    ap.log(event="item_done", item=index, colour=item["c"])
            self.phase = "verified"
            self._disarm()
            ap.log(event="new_d4_verified", variant="new-demo4", looks=self.checks)
            return True
        if self._confirmed("recovered", towel == "covering"):
            # Someone laid the towel back over the items: uncover again, then resume the same inventory.
            self.phase = "uncover"
            self._disarm()
            self.items[0]["status"] = "todo"
            self.streaks["parked"] = self.streaks["recovered"] = self.final_looks = 0
            ap.log(event="new_d4_recovered", target=self.current)
            return False
        if towel == "held":
            if self._confirmed("held_towel", True):
                self.streaks["held_towel"] = 0
                if extra.get("toss_gripper") == "both":
                    self._arm("both")  # lift it, then the scripted toss, then back to packing
                    return False
                self.phase, self.move_chunks = "park", 0
                self.streaks["parked"] = 0
                ap.log(event="new_d4_wrong_grasp", target=self.current)
                return False
        else:
            self._confirmed("held_towel", False)
        if self.armed is not None and towel in ("parked", "covering"):
            self._disarm()
        current = objects.get(self.current)
        if (self.phase == "pack" and self.current and self.move_chunks >= PACK_CHUNKS
                and current not in ("held", "inside")):
            self.deferred.add(self.current)
            self.rounds[self.current] = self.rounds.get(self.current, 0) + 1
            ap.log(event="new_d4_deferred", target=self.current, chunks=self.move_chunks, location=current,
                   rounds=self.rounds[self.current])
            if self.rounds[self.current] >= MAX_ITEM_ROUNDS:
                self.given_up.add(self.current)  # leave it where it is: the finish no longer waits for it
                ap.log(event="new_d4_give_up", target=self.current, rounds=self.rounds[self.current])
        self._select(objects)  # an item seen inside once is left alone; one that falls back out is packed again
        if self.phase == "final" and self._inventory_open():
            self.phase = "recheck"  # arms hold while the start view is compared again for missed items
            ap.log(event="new_d4_inventory_recheck_start", rechecks=self.inventory_rechecks)
            return True
        if self.phase == "final":
            self.final_looks += 1
            if self.final_looks >= 4:
                missing = [item for item, state in objects.items() if state != "inside" and item not in self.given_up]
                self._note_pause("Final view cannot confirm " + (", ".join(missing) or "the items"))
        return False

    def _note_pause(self, message):
        if message != self.pause_reason:
            ap.log(event="new_d4_waiting", reason=message)
        self.pause_reason = message

    def _command(self, command, hold=False):
        self.hold_reason = "new_d4_review" if hold else None
        if command != self.sent:
            ap.log(event="send", instruction=command, target=self.current, phase=self.phase)
            self.command_chunks = 0
        self.sent = command
        if not hold:
            self.move_chunks += 1
            self.command_chunks += 1
            self.verdict_chunks += 1
        return command

    def _box_side(self, front):
        box = self._ask(BOX_PROMPT, [image_part(front)]).get("box")
        return box if box in ("left", "right", "absent") else None

    def _poll_box(self):
        if self.box_task is None or not self.box_task.done():
            return
        task, self.box_task = self.box_task, None
        try:
            box = task.result()
        except (RuntimeError, OSError, ValueError, AttributeError, TypeError) as exc:
            box = None
            ap.log(event="new_d4_box_side", error=str(exc))
        if box in ("left", "right"):
            self.box_hint = box
            self.park_side = "right" if box == "left" else "left"
        self.carry_side = "left" if box == "right" else "right"
        ap.log(event="new_d4_box_side", box=box, park_side=self.park_side, carry_side=self.carry_side)

    def _lift_command(self):
        return TOWEL_LIFT  # the scripted toss takes over once both measured arms are up

    def _uncover_command(self):
        if self.holding_towel:
            return self._lift_command()
        if self.after_toss:
            return HOLD
        return self.towel_pickup

    def interim_pack_command(self):
        """While the inventory is planned in the background, WALL-X already starts on the first item in the fixed
        order (the requested one for an "only" task) with the same fixed sentence."""
        order = sorted(self.wanted, key=PACK_ORDER.index) if self.scope == "only" and self.wanted else PACK_ORDER
        order = [item for item in order if item not in self.excluded
                 and not (item in self.soft_leave and not self.expected)] or order
        return self.pack_sentence(order[0], self._destination())

    def _motion(self):
        """What WALL-X does right now; looks never make it wait (a hold only when nothing is left to do)."""
        if self.put_back and self.phase in ("pack", "final"):
            return f"Put the {OBJECTS[self.put_back]} back on the table.", False  # a prop that must not move
        if self.phase == "uncover":
            if self.scope == "none" and self.streaks.get("parked", 0) > 0:
                return HOLD, True  # uncover-only task: confirm the parked towel before anything else
            command = self._uncover_command()
            return command, command == HOLD
        if self.phase == "plan":
            return self.interim_pack_command(), False
        if self.phase == "park":
            return (self._lift_command() if self.armed else PARK_AWAY.format(side=self.park_side) if self.park_side
                    else PARK), False
        if self.phase == "pack":
            return (self._lift_command() if self.armed else self.packing_command()), False
        return HOLD, True

    # -- background looks ----------------------------------------------------------------------------------------
    def _launch(self, views, front, holding):
        if self.pending is not None or self.phase in ("verified", "intervention"):
            return
        case_one = self.phase == "uncover" and self.towel_pickup == A_BOARD_CASE_1_GRASP
        needed = 0 if holding or self.phase == "plan" else CASE_1_LOOK_CHUNKS if case_one else MIN_LOOK_CHUNKS
        if self.verdict_chunks < needed:
            return
        fingerprint = hashlib.sha256(front.encode()).digest()
        if fingerprint == self.last_picture:
            return
        self.last_picture = fingerprint
        phase, state = self.phase, self.state
        if phase == "recheck":
            self.inventory_rechecks += 1
        if phase in ("plan", "recheck"):
            work = lambda: self._plan_ask(front)
        else:
            work = lambda: self._look(views, state)
        self.pending, self.pending_phase, self.pending_front = (
            Background(work, inline=not self.background), phase, front)

    def _collect(self):
        if self.pending is None or not self.pending.done():
            return
        task, self.pending = self.pending, None
        self.verdict_chunks = 0
        try:
            result = task.result()
            if self.pending_phase != self.phase:
                return  # the robot moved on (a toss or another verdict) while this look was out
            if self.phase == "plan":
                if self._apply_plan(result, self.pending_front) and self.phase == "plan":
                    self.phase = "pack"
                    self._select()
            elif self.phase == "recheck":
                self._merge_inventory(result)
            else:
                self._decide(*result)
            self.bad_looks = 0
            self.pause_reason = None
        except (RuntimeError, OSError, ValueError, AttributeError, TypeError) as exc:
            self.bad_looks += 1
            ap.log(event="new_d4_vision_retry", attempt=self.bad_looks, error=str(exc), phase=self.phase)
            if self.phase == "recheck" and self.inventory_rechecks >= MAX_INVENTORY_RECHECKS:
                self.inventory_settled, self.phase = True, "final"  # no answer: confirm what was planned

    def instruction_for(self, req, last_idle):
        self.n_req += 1
        self.state = req.get("state")
        views = req["views"]
        front = views.get("camera_front")
        if not front:
            self._note_pause("Waiting for the head camera")
            return self._command(HOLD, hold=True)
        if self.before is None:
            self.before = front
            self.items = [{"c": "towel", "status": "todo"}]
            os.makedirs(os.path.join(ap.state_dir(), "frames"), exist_ok=True)
            self._save(views, "new_d4_before")
            goal = req["instruction"]
            self.scope, self.wanted = task_scope(goal)
            self.expected = expected_items(goal) if self.scope == "all" else None
            self.aa_named = any(word in goal for word in ("5号", "五号")) or "AA" in goal.upper()
            self.excluded = excluded_items(goal)
            self.soft_leave = ("tissue pack",) if leaves_hand_towel(goal) else ()
            if self.scope == "none":
                self.towel_pickup = A_BOARD_CASE_1_GRASP if goal.strip().rstrip("。.!！") == A_BOARD_CASE_1 else MOVE_TOWEL
            self.box_task = Background(lambda: self._box_side(front), inline=not self.background)
            ap.log(event="episode", demo="d4", variant="new-demo4", task=goal)
            ap.log(event="new_d4_task", scope=self.scope, wanted=list(self.wanted), expected=self.expected,
                   leave=list(self.excluded))
            return self._command(self.towel_pickup)
        if self.phase in ("verified", "intervention"):
            return self._command(HOLD, hold=True)
        self._poll_box()
        if self.toss is not None:
            if not self.toss.finished:
                return self._command(TOSS)
            self._finish_toss()
        else:
            self._track_grasp()
            if self._toss_ready() and self._start_toss():
                return self._command(TOSS)
        self._collect()
        if self.phase in ("verified", "intervention"):
            return self._command(HOLD, hold=True)
        if self.toss is not None:
            return self._command(TOSS)
        if self._toss_ready() and self._start_toss():
            return self._command(TOSS)
        command, hold = self._motion()
        self._launch(views, front, hold)
        return self._command(command, hold=hold)

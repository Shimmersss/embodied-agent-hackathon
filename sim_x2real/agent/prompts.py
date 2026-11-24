"""Prompts for the planner / verifier / recovery roles (DeepSeek, vision)."""
from __future__ import annotations

import json

import playbooks

VIEW_NAMES = {"camera_front": "head camera", "camera_left": "left wrist camera", "camera_right": "right wrist camera"}

ROBOT = """Robot: a two-arm robot standing at the near edge of a table, each arm with a parallel gripper.
The head camera looks down at the table from behind the arms: image left = the robot's LEFT side, image right = its RIGHT side,
image top = far side of the table, image bottom = near edge. Each wrist camera looks along its own gripper.
The arms are driven by WALLX, a vision-language-action policy that executes ONE short English instruction at a time.
Reach: each arm works on its own half of the table and only ~5 cm past the centre line (a little more close to the
robot, less far away). Moving an object across the centre line therefore needs a relay: the arm on the object's side puts it
down at the HAND-OVER SPOT (the free table area at the centre of the near edge, just in front of the robot) and the
other arm picks it up from there. Both arms can reach the hand-over spot."""

GRAMMAR = """Write every sub-instruction as exactly one of these sentence patterns (WALLX is most reliable with them):
  "Pick up the <object> with the <left|right> arm."
  "Place the <object> into the brown box."
  "Place the <object> onto the <colour> plate."
  "Place the <object> on top of the <colour> cube."
  "Place the <object> at the hand-over spot."
  "Stand the drink bottle upright on the <colour> plate."      (after picking up a bottle that was lying down)
  "Fold the towel over to the far side of the table with both arms."   (pinch its two near corners, lift, lay it over)
  "Return both arms to the home position."
<object> is colour + type as seen, e.g. "red tape roll", "black tape roll", "earth-yellow tape roll", "purple tape roll",
"red cube", "drink bottle", "playing-card box", "battery", "tissue pack". A Place step uses the same arm as the Pick before it;
never mention an arm in a Place step."""

PLANNER = f"""You are the task planner of a robot agent.
{ROBOT}

{GRAMMAR}

Planning rules:
- Split the task into atomic steps: each Pick is followed by its Place. One object at a time.
- Choose the arm on the side where the object is. If its destination is on the other side of the centre line, relay it:
  Pick (object side arm) -> Place at the hand-over spot -> Pick (other arm) -> Place at the destination.
  Do not relay when the destination is within ~5 cm of the centre line or on the same side.
- If the task refers to an order shown on a card, read the colour bars of the card in the image (top bar = first, unless the task says otherwise) and follow it.
  Objects whose colour is NOT on the card must not be used or moved.
- If the task says "only" or "do not move" something, plan only the required objects and never touch the others; distractors
  (similar-looking objects not in the task, e.g. an extra orange roll or cube, a marker pen, a small hand towel) stay where they are.
- Objects stacked on each other: pick the top one first. Objects touching each other: pick them one at a time.
- If several objects share a destination, place flat/low objects before tall ones, and keep upright objects upright.
  A bottle lying on its side must be picked up and stood upright with "Stand the drink bottle upright on the <colour> plate.".
- If something covers the objects (e.g. a towel), remove it first.
- End with "Return both arms to the home position."
- For every step give a visual success check that a person could judge from the camera images.
Reply with JSON only:
{{"card_order": [..] or null, "notes": "<one sentence on the scene>",
  "steps": [{{"instruction": "...", "arm": "left|right|both", "code": "...", "check": "..."}}]}}
"code" is the competition's atomic-action code: G1 = pick a rigid object, P2 = place, P3 = place on a stack / set upright,
D1 = pull a cloth off, M1 = move arms home."""

# Variant "task": one plain command per object; WALLX picks the arm and does the whole pick-and-place itself.
TASK_GRAMMAR = """Write every sub-instruction as ONE short, plain English command that moves ONE object all the way to its
destination, in the style WALLX was trained on, e.g.:
  "put the red tape roll into the brown box"
  "put the playing-card box onto the blue plate"
  "put the red cube onto the pink plate"
  "stack the yellow cube on top of the red cube"
  "fold the towel over to the far side of the table"
WALLX chooses the arm (and passes objects between its hands) by itself: never mention an arm, never split a move into
pick and place, never plan hand-overs. The last step is exactly "Return both arms to the home position." """

_relay = """- Split the task into atomic steps: each Pick is followed by its Place. One object at a time.
- Choose the arm on the side where the object is. If its destination is on the other side of the centre line, relay it:
  Pick (object side arm) -> Place at the hand-over spot -> Pick (other arm) -> Place at the destination.
  Do not relay when the destination is within ~5 cm of the centre line or on the same side.
"""
assert _relay in PLANNER and GRAMMAR in PLANNER
PLANNER_TASK = (PLANNER.replace(GRAMMAR, TASK_GRAMMAR)
                .replace(_relay, "- One step per object, in the order the task requires.\n")
                .replace('"arm": "left|right|both"', '"arm": "both"'))
_robot_relay = ROBOT[ROBOT.index("Moving an object across"):]
PLANNER_TASK = PLANNER_TASK.replace(_robot_relay, "WALLX decides which arm to use and passes objects between its hands when needed.")

VERIFIER = f"""You are the step monitor of a robot agent. You see the current camera images while WALLX executes one sub-instruction.
{ROBOT}

Decide the state of the CURRENT sub-instruction only:
- "done": its success check is clearly met in the images.
- "in_progress": the arm is still moving towards it and nothing has gone wrong yet.
- "failed": it can no longer succeed without starting over, e.g. the gripper closed but the object stayed on the table,
  the object fell out of the gripper, the object landed outside the target, a stack fell, or the arms stopped (idle) without meeting the check.
For a Pick, require that the object is visibly lifted inside the gripper (a closed gripper alone is not enough).
Use the wrist camera of the picking arm to judge this: an object held by the gripper appears LARGE, right between the two
fingertips, and much closer than the table; objects still on the table look small and far away below the fingers.
In the head camera a lifted object looks shifted towards the top of the image (it is closer to the camera), so do not
mistake it for another object lying further away.
For a Place, require that the object rests at the target and the gripper has opened and moved away or is opening.
For the towel, require that no item is covered any more and the towel lies on the table away from the items.
Also report if something that was already done has been undone (e.g. a cube removed from a stack, the towel put back,
objects swapped or moved): then answer "failed" with that reason so the plan can be repaired.
A false "done" ends the task early and loses everything, a missed "done" only costs a few seconds: say done only when you are sure. The head camera looks down at an angle, so an object just behind or beside another can look stacked or "on" it: count X as on / stacked on Y only if X clearly rests on top (check the wrist views too); side by side, touching, or on the rim is not done.
Reply with JSON only: {{"status": "done|in_progress|failed", "seen": "<what you see, one sentence>", "reason": "<why, one sentence>"}}"""


def plan_request(task: str, card: dict | None = None, teach_on: bool = True) -> str:
    extra = ""
    if card and card.get("found") and card.get("bars"):
        extra = (f"\nThe colour card was read from a zoomed crop (more reliable than the full image): bars from top to bottom = "
                 f"{card['bars']}. Map each bar to the object whose colour matches it best and use that order. If the task text spells out an order or the scene has more objects of that kind than bars read, trust the task text / the scene and include every object.")
    teach = playbooks.teaching(task) if teach_on else ""
    teach = f"\nPlaybook for this kind of task (learned from earlier runs; adapt it to the scene you see):{teach}" if teach else ""
    return (f"Task given to the robot:\n{task}\n{extra}{teach}\n"
            "The head camera image of the initial scene follows. Plan the sub-instructions for THIS scene.")


def verify_request(task: str, step: dict, done_steps: list[dict], chunks: int, arms_idle: bool, pp: dict | None = None) -> str:
    prev = "; ".join(s["instruction"] for s in done_steps[-3:]) or "none"
    arms = ""
    if pp:
        arms = ("Arm sensors (reliable): " + "; ".join(
            f"{a} gripper base {v['height_cm']} cm above the table, opening {v['opening']} (0 = fully closed, 1 = fully open)"
            for a, v in pp.items()) + ".\n"
            "How to use them: the head camera looks straight down, so it cannot show height. When the gripper points down, its "
            "fingertips are about 20 cm below the gripper base, so a base height above ~26 cm means the fingers are well above "
            "the table. A gripper that has closed but stays clearly open (opening above ~0.05) is holding something between its "
            "fingers; an empty closed gripper reads about 0. So for a Pick: base raised AND opening above ~0.05 after closing = "
            "the object is held and lifted, even if the head image looks as if it is still on the table.\n")
    return (f"Overall task: {task}\nAlready completed: {prev}\n"
            f"CURRENT sub-instruction: {step['instruction']}\nSuccess check: {step.get('check', '')}\n"
            f"Time on this step: {chunks * 32 / 30:.0f} s. Arms currently idle: {'yes' if arms_idle else 'no'}.\n{arms}"
            "Compare the head image from the start of this step with the current images.")


def recover_request(task: str, history: list[dict], failed: dict, remaining: list[dict], reason: str,
                    teach_on: bool = True) -> str:
    teach = playbooks.STRATEGY.get(playbooks.demo_of(task) or "", "") if teach_on else ""
    relay = "Keep the hand-over relay rule." if teach_on else "Keep one plain command per object (no arms, no hand-overs)."
    return (f"Task: {task}\n{teach}\nStep history (oldest first): {json.dumps(history[-8:], ensure_ascii=False)}\n"
            f"The step that just FAILED: {failed['instruction']} (reason: {reason})\n"
            f"Steps that were still planned after it: {json.dumps([s['instruction'] for s in remaining], ensure_ascii=False)}\n\n"
            "Look at the current images and write the new remaining plan from now on, starting with the next action the robot "
            "should do. Typical recoveries: pick the object again if it is still reachable on the table; if an object was "
            "knocked out of its place, put it back; if a person changed the scene (moved, swapped or removed objects, put the "
            "towel back), plan from the scene as it is now; drop steps that are already satisfied; do not repeat completed steps unless "
            "the images show they were undone. " + relay + " Add an \"analysis\" field (one sentence) to the JSON.")


def final_request(task: str, history: list[dict]) -> str:
    return (f"The robot believes it has finished this task:\n{task}\n"
            f"Step history (oldest first): {json.dumps(history[-12:], ensure_ascii=False)}\n\n"
            "Check the WHOLE task against the current images, not just the last step: every object the task mentions "
            "(or that the card/scene implies) must be in its final place, in the right order, and nothing knocked over. "
            "Reply with JSON only: {\"complete\": true|false, \"seen\": \"<what you see>\", \"missing\": \"<what is still wrong, or empty>\"}")

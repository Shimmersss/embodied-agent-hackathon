"""Reusable skills for task programs, written only against the cap_runtime API (no simulator access).

Every skill checks its own result with the cameras and retries a bounded number of times, so task programs
stay short. Lessons behind each skill are in skills/*.md; edit both together.
"""
from __future__ import annotations

import re

__all__ = ["pick", "place", "move", "relay", "side_of", "scene", "fold_towel", "towel_clear", "parse_task",
           "stack", "in_box", "HANDOVER"]

API = {}
HANDOVER = "at the hand-over spot"


def bind(api: dict):
    API.clear()
    API.update(api)


def _a(name):
    return API[name]


def other(arm: str) -> str:
    return "right" if arm == "left" else "left"


# ---------------------------------------------------------------------------------------------- perception helpers
def scene(kinds: str) -> dict:
    """Ask once for a list of the relevant objects: [{name, colour, side, stacked_on}] plus container sides."""
    out = _a("see")(
        f"List every {kinds} you can see on the table. For each give: name (colour + type, e.g. 'red tape roll'), "
        "side ('left', 'right' or 'centre' = within ~5 cm of the table's centre line; image left = robot's left), "
        "and stacked_on (name of the object it lies on, or null). Also give the side of the brown box and of each plate "
        "if present, and whether a towel covers anything.",
        cams=("head",), keys=("objects", "containers", "towel_covers_items"))
    _a("log")(scene=out)
    return out


def side_of(thing: str) -> str:
    out = _a("see")(f"Where is the {thing}: on the robot's 'left' half of the table, the 'right' half, or at the 'centre' "
                    "(within ~5 cm of the centre line)? Image left = robot's left.", cams=("head",), keys=("side",))
    s = str(out.get("side", "")).lower()
    return s if s in ("left", "right", "centre") else "centre"


def parse_task(task: str) -> dict:
    """Structured goal from the instruction text (no images needed)."""
    out = _a("see")(
        "Parse the robot task below into JSON. Keys: 'objects' (list of object names to handle, in the order the task "
        "gives, empty if the order comes from the card), 'use_card' (true if the order comes from the colour card), "
        "'only' (true if the task restricts to some objects), 'do_not_move' (list of object names that must stay), "
        "'destination' (e.g. 'brown box', 'pink plate', per-category plates).\nTask: " + task,
        cams=(), keys=("objects", "use_card", "only", "do_not_move", "destination"))
    return out


# ---------------------------------------------------------------------------------------------- manipulation skills
def pick(obj: str, arm: str, tries: int = 3) -> bool:
    """Pick `obj` with `arm`; confirmed with the wrist camera (the head camera cannot see height)."""
    for k in range(tries):
        _a("wallx")(f"Pick up the {obj} with the {arm} arm.")
        if _a("holding")(arm, obj):
            return True
        _a("log")(skill="pick", obj=obj, arm=arm, attempt=k, result="not held")
    return False


def place(obj: str, where: str, arm: str, success: str | None = None, tries: int = 2) -> bool:
    """Place the held `obj` `where` (e.g. 'into the brown box', 'onto the blue plate', 'at the hand-over spot').
    If `success` is given it is checked on the head camera afterwards."""
    _a("wallx")(f"Place the {obj} {where}.")
    if not success:
        return True
    ok, why = _a("check")(success, cams=("head", arm))
    if ok:
        return True
    _a("log")(skill="place", obj=obj, where=where, result="check failed", why=why)
    return False


def relay(obj: str, from_arm: str) -> str:
    """Hand `obj` across the centre line: `from_arm` puts it at the hand-over spot, the other arm picks it up.
    Returns the arm now holding it ('' on failure)."""
    if not pick(obj, from_arm):
        return ""
    place(obj, HANDOVER, from_arm)
    to = other(from_arm)
    return to if pick(obj, to) else ""


def move(obj: str, where: str, obj_side: str, dest_side: str, success: str | None = None, tries: int = 2) -> bool:
    """Bring `obj` (on `obj_side`) to `where` (on `dest_side`), relaying through the hand-over spot when the sides
    differ. Re-tries from the start if the success check fails (e.g. the object fell off)."""
    for k in range(tries):
        if obj_side in ("left", "right") and dest_side in ("left", "right") and obj_side != dest_side:
            arm = relay(obj, obj_side)
        else:
            arm = dest_side if dest_side in ("left", "right") else (obj_side if obj_side in ("left", "right") else "right")
            arm = arm if pick(obj, arm) else ""
        if not arm:
            obj_side = side_of(obj)
            continue
        if place(obj, where, arm, success):
            return True
        obj_side = side_of(obj)
    return False


def in_box(obj: str) -> bool:
    return _a("check")(f"the {obj} lies inside the brown box", cams=("head",))[0]


def towel_clear() -> bool:
    ok, _ = _a("check")("the towel lies folded on the far side of the table and does not cover any item; every item "
                        "(tape roll, card box, battery, tissue pack) is fully visible", cams=("head",))
    return ok


def fold_towel(tries: int = 3) -> bool:
    """Both grippers pinch the towel's two near corners and lay it over to the far side; verify nothing is covered."""
    for k in range(tries):
        _a("wallx")("Fold the towel over to the far side of the table with both arms.", max_s=60)
        _a("home")()
        if towel_clear():
            return True
        _a("log")(skill="fold_towel", attempt=k, result="still covering")
    return False


def stack(order: list, plate: str = "pink plate", cube_side: str = "right", plate_side: str = "centre") -> bool:
    """Build a tower in `order` (bottom first). Before each cube, check the tower so far is intact and rebuild the
    missing top if a person took it off."""
    placed = []
    i = 0
    guard = 0
    while i < len(order) and guard < 2 * len(order) + 4 and _a("time_left")() > 30:
        guard += 1
        if placed:
            ok, why = _a("check")(f"the tower on the {plate} is, from bottom to top: {', '.join(placed)}", cams=("head",))
            if not ok:
                top = placed.pop()
                _a("log")(skill="stack", repair=top, why=why)
                i -= 1
                continue
        cube = order[i]
        where = f"onto the {plate}" if not placed else f"on top of the {placed[-1]}"
        succ = (f"the {cube} rests on the {plate}" if not placed else f"the {cube} sits on top of the {placed[-1]}")
        side = side_of(cube)
        if move(cube, where, side, plate_side if plate_side != "centre" else side, success=succ):
            placed.append(cube)
            i += 1
    return i >= len(order)

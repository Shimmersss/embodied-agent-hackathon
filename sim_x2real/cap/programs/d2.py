"""D2: desk trash onto plates (blue = recyclables: drink bottle, playing-card box; red = hazardous: battery;
yellow = other: tissue pack). Variants: only one category, bottle lying down, plates moved/turned, a person swaps
two plates mid-task (items on them move along), a marker pen that must not be moved."""

PLATE = {"playing-card box": "blue", "drink bottle": "blue", "battery": "red", "tissue pack": "yellow"}
ORDER = ["playing-card box", "drink bottle", "battery", "tissue pack"]   # flat card box before the tall bottle


def main():
    goal = parse_task(task)
    wanted = [o for o in ORDER if not goal.get("only") or any(w in o or o in w for w in
              [str(x).lower() for x in (goal.get("objects") or [])])]
    if goal.get("only") and not wanted:                       # e.g. "only the hazardous waste"
        t = task.lower()
        wanted = [o for o in ORDER if ("hazard" in t and o == "battery") or ("recycl" in t and PLATE[o] == "blue")
                  or ("other" in t and o == "tissue pack")]
    present = see("Which of these items are on the table and NOT yet on a plate: playing-card box, drink bottle, "
                  "battery, tissue pack? For the drink bottle also say if it is lying on its side.",
                  cams=("head",), keys=("items", "bottle_lying"))
    names = " ".join(str(x).lower() for x in (present.get("items") or []))
    todo = [o for o in wanted if o.split()[0] in names or o.split()[-1] in names] or wanted
    lying = bool(present.get("bottle_lying"))
    log(todo=todo, bottle_lying=lying)
    for item in todo:
        if time_left() < 40:
            break
        colour = PLATE[item]
        plate_side = side_of(f"{colour} plate")               # look every time: plates may have been swapped
        item_side = side_of(item)
        if item == "drink bottle" and lying:
            arm = plate_side if plate_side in ("left", "right") else (item_side if item_side in ("left", "right") else "left")
            if item_side in ("left", "right") and item_side != arm:
                arm = item_side                               # stand it up with the arm that can reach it
            if pick(item, arm):
                wallx(f"Stand the drink bottle upright on the {colour} plate.", max_s=60)
            continue
        succ = f"the {item} lies on the {colour} plate" + (" and stands upright" if item == "drink bottle" else "")
        move(item, f"onto the {colour} plate", item_side, plate_side, success=succ)
    home()
    done(True)

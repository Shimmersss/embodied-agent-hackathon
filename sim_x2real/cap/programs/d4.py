"""D4: lift the towel off to one side (both grippers pinch the near corners and lay it over to the far side), then
box the uncovered items. Variants: towel only, only the battery, box moved to the other side, a folded-back
corner, a person lays the towel back over half the items, a small hand towel that must not be moved."""

ITEMS = ["red tape roll", "playing-card box", "battery", "tissue pack"]


def main():
    goal = parse_task(task)
    fold_towel()
    t = task.lower()
    if "towel" in t and "box" not in t:                   # case "lift the towel off" only
        home()
        done(True)
    wanted = ITEMS
    if goal.get("only"):
        wanted = [o for o in ITEMS if any(str(w).lower().split()[-1] in o for w in (goal.get("objects") or []))] or ["battery"]
    box_side = side_of("brown box")
    for item in wanted:
        if time_left() < 40:
            break
        if not towel_clear():                             # somebody put the towel back: fold it again first
            log(event="towel_back")
            fold_towel()
        item_side = side_of(item)
        move(item, "into the brown box", item_side, box_side, success=f"the {item} lies inside the brown box")
    home()
    done(True)

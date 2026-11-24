"""D3: cube tower on the pink plate (card order: top bar = bottom cube / only some cubes / distractor cube /
a person removes the top cube)."""

COLOURS = ("red", "yellow", "green", "blue", "orange")


def cube_name(c):
    c = str(c).lower()
    for k in COLOURS:
        if k in c:
            return f"{k} cube"
    if "cyan" in c or "sky" in c:
        return "blue cube"
    return c if "cube" in c else f"{c} cube"


def main():
    goal = parse_task(task)
    if goal.get("use_card") and not goal.get("objects"):
        order = [cube_name(b) for b in read_card()]
    else:
        order = [cube_name(o) for o in (goal.get("objects") or [])]
    plate_side = side_of("pink plate")
    log(order=order, plate_side=plate_side)
    stack(order, plate="pink plate", plate_side=plate_side)
    home()
    done(True)

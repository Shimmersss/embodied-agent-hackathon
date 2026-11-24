"""D1: tape rolls into the brown box (card order / only one roll / stacked rolls / distractor roll / swapped rolls)."""

ROLL_COLOURS = {"red": "red tape roll", "black": "black tape roll", "purple": "purple tape roll", "orange": "orange tape roll",
                "yellow": "earth-yellow tape roll", "earth": "earth-yellow tape roll", "ochre": "earth-yellow tape roll",
                "beige": "earth-yellow tape roll", "cream": "earth-yellow tape roll", "tan": "earth-yellow tape roll",
                "lavender": "purple tape roll", "violet": "purple tape roll", "magenta": "red tape roll", "pink": "red tape roll"}


def roll_name(colour):
    c = str(colour).lower()
    for k, v in ROLL_COLOURS.items():
        if k in c:
            return v
    return c if "roll" in c else f"{c} tape roll"


def main():
    goal = parse_task(task)
    if goal.get("use_card"):
        order = [roll_name(b) for b in read_card()]
    else:
        order = [roll_name(o) for o in (goal.get("objects") or [])]
    sc = scene("tape roll")
    objs = sc.get("objects") or []
    if not order:                                    # "put the tape roll into the box": whatever roll is there
        order = [roll_name(o.get("name", "")) for o in objs][:1]
    box_side = side_of("brown box")
    log(order=order, box_side=box_side)
    for roll in order:
        if time_left() < 40:
            break
        # a roll lying on top of the one we need goes aside first (to its own side of the table)
        info = next((o for o in objs if roll_name(o.get("name", "")) == roll), {})
        above = [o for o in objs if o.get("stacked_on") and roll_name(o["stacked_on"]) == roll]
        for o in above:
            top = roll_name(o["name"])
            if top in order[: order.index(roll)]:
                continue
            s = side_of(top)
            arm = s if s in ("left", "right") else "left"
            if pick(top, arm):
                wallx(f"Put the {top} down on the table on the {arm} side.")
        side = side_of(roll)
        ok = move(roll, "into the brown box", side, box_side, success=f"the {roll} lies inside the brown box")
        log(roll=roll, ok=ok)
        sc = scene("tape roll")                      # people may swap rolls: look again before the next one
        objs = sc.get("objects") or objs
    home()
    done(True)

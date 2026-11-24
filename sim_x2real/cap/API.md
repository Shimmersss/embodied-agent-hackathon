# Program API (injected names; no imports needed)

A program defines `main()`. It runs in its own thread while the robot is driven chunk by chunk (1 chunk = 32
control steps = 1.07 s of sim time). Everything below is injected into the program's globals, together with the
public functions of `skills.py`.

| Name | What it does |
|---|---|
| `task` | The task instruction text given to the robot (str). |
| `wallx(instruction, max_s=45, settle_chunks=6)` | Sends ONE sub-instruction to WALLX and blocks until the arms have moved and then stayed still for `settle_chunks` chunks, or `max_s` sim seconds passed. Re-sending the same text restarts it (a "Try again:" prefix is added). Returns `{chunks, moved, settled}`. |
| `home()` | `wallx("Return both arms to the home position.")`. |
| `see(question, cams=("head",), keys=None)` | Asks the vision-language model about the CURRENT images and returns its JSON answer as a dict. `cams` is any of `"head"`, `"left"`, `"right"` (wrist cameras), or `()` for text-only questions. `keys` names the JSON keys you want. |
| `check(condition, cams=("head",))` | Yes/no: is `condition` true now? Returns `(bool, reason)`. |
| `holding(arm, obj)` | Wrist-camera check, compared with reference images of a good grasp: is `obj` held by `arm`? Use it after every pick; the head camera looks straight down and cannot show height. |
| `read_card()` | Colour bars of the order card, top to bottom (zoomed in, read until two readings agree). Returns a list of colour descriptions, possibly empty. |
| `arms()` | `{"left": {height_cm, forward_cm, opening}, "right": {...}}`. The height is reliable; the gripper `opening` is not (it reads ~0 whether or not something is held). |
| `elapsed()`, `time_left()` | Sim seconds used and left (a case lasts 480 s). |
| `log(**kw)` | Write to the agent log (shown in the eval report). |
| `done(complete=True)` | Declares the task finished; ends the case. Call `home()` first. |

## WALLX sentence patterns (the only ones it understands)

```
Pick up the <object> with the <left|right> arm.
Place the <object> into the brown box.
Place the <object> onto the <colour> plate.
Place the <object> on top of the <colour> cube.
Place the <object> at the hand-over spot.
Put the <object> down on the table on the <left|right> side.
Stand the drink bottle upright on the <colour> plate.          (after picking up a bottle that lay on its side)
Fold the towel over to the far side of the table with both arms.
Return both arms to the home position.
```

`<object>` is colour + type as a person would say it: "red tape roll", "earth-yellow tape roll", "purple tape roll",
"green cube", "drink bottle", "playing-card box", "battery", "tissue pack". A Place step is done by the arm that holds
the object (do not name an arm in it).

## Robot facts

- Head camera: image left = robot's LEFT, image top = far side of the table.
- Each arm reaches its own half of the table and only about 5 cm past the centre line (more close to the robot,
  less far away; at tower height even less). To cross the centre line, relay through the hand-over spot
  (`skills.relay`, `skills.move`).
- The open G gripper spans up to 21 cm; WALLX opens it about 13 cm for a 9 cm roll.

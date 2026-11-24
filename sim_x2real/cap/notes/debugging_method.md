# How failures were found (worked examples from the physical tuning, 2026-11-23)

The method: for a lost score item, find the FIRST frame where the world stopped matching the plan, then ask
which command was running at that moment. Never fix the symptom at the end of the run.

1. `report <id>` lists the lost items and every sub-instruction with its sim time. Pick the earliest lost item.
2. Open the frames in `results/<id>/frames/` around the sub-instruction that should have achieved it.
3. Ask: did the object move when nothing should touch it? Then the previous motion swept it (approach path).
   Did it fall after a release? Then the release or the retreat dragged it. Did it never move? Then the grasp missed.

Worked examples (each one cost a full 0 on a case until found):

- D3 four-cube tower: the tower was complete and fell while the arm LEFT the top cube (4 cubes = arm at its reach
  limit). Fix lives in WALLX's release; for a program: after the top cube, `home()` immediately and check the tower
  once more; if it fell, rebuild from what is still standing instead of starting over.
- D2 lying bottle: it was knocked off the table by the gripper coming in sideways from the previous place, before
  the pick even started. For a program: pick the bottle FIRST (before anything is placed near it), and after any
  failed pick look again (`side_of`, `see`) - the object may no longer be where it was.
- D4 towel: one corner was swept inwards by the arm approaching low, so that gripper closed on the bare table.
  For a program: after `fold_towel`, check that nothing is covered; on failure, fold again (the second try starts
  from the new towel shape).
- D1 hand-over: the first roll was knocked off the hand-over spot by the receiving arm. For a program: after every
  hand-over pick, `holding()` must be true; otherwise `side_of(obj)` and pick it from where it is now.
- Disturbances (swap rolls/plates, take the top cube off, put the towel back) happen only while the grippers are away.
  A program that trusts its first look misses them: re-check the scene before each step.

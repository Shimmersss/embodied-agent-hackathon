# Grasping and checking a grasp

- The head camera looks straight down: a lifted object looks almost the same as one lying on the table, and it
  shifts towards the top of the image (closer to the camera), where it is easily mistaken for another object.
  So never judge a pick from the head camera. Use `holding(arm, obj)` (wrist camera + reference images).
- `arms()[arm]["opening"]` reads about 0 whether or not something is held. Do not use it.
- The arm height does rise after a pick, but it rises after a missed grasp too. It is not proof either.
- If `holding` says no, re-send the same Pick; WALLX restarts it. Three tries, then look at the scene again
  (`side_of`, `scene`): the object may have been pushed elsewhere.

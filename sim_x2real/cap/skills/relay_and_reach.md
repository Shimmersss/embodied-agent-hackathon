# Reach and the hand-over relay

- Each arm reaches its own half of the table plus about 5 cm past the centre line near the robot (less far away
  and less at tower height). Measured: at table height, the left arm reaches y = -10 cm only when the object is
  within ~36 cm of the robot; at 42 cm only y = -5 cm.
- When the object and its destination are on different sides, relay: object-side arm picks it, "Place the X at
  the hand-over spot.", then the other arm picks it up there. `skills.move()` does this automatically from the two
  sides you pass it.
- Do not relay when the destination is within ~5 cm of the centre line or on the same side.
- The hand-over spot is the free table area at the centre of the near edge. Containers next to it are not in the way.

# Stacking cubes (D3)

- First cube: "Place the X cube onto the pink plate."; every next one: "Place the X cube on top of the Y cube."
  where Y is the cube currently on top.
- After each placement check the tower from the head camera. A cube that slid off must be picked again.
- A person may take the top cube off the tower: before placing the next cube, check that the tower still is
  what you built; if the top is missing, put it back first (`skills.stack` does this).
- Touching cubes: pick one at a time; WALLX closes its fingers across the free direction.
- Stacking accuracy drops when the arm reaches across the centre line at tower height; prefer the arm on the
  plate's side and relay cubes to it.

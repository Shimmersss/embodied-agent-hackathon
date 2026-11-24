> **ARCHIVED (2026-11-24): not used.** This directory came from a misreading of the goal ("teach Codex/DeepSeek
> to debug task programs"). The actual goal: debug the agent itself (`sim_x2real/agent/`), whose LLM calls go to
> DeepSeek. Nothing here has run in the simulator. `notes/debugging_method.md` is still a useful checklist.

# AGENTS.md: task programs for the BRIGHT 2026 demos (program-as-policy on WALLX)

You are improving **task programs** that drive a two-arm Quanta X1 robot through WALLX, a vision-language-action
policy that executes one short English sub-instruction at a time. Programs are evaluated on the organiser's
A-board cases (6 per demo, 10 points each) in the X2Real simulator.

## What you may edit

- `programs/d1.py` … `programs/d4.py`: one program per demo. Each must handle all 6 cases of its demo by looking
  at the scene and parsing the task text. Never branch on the case id; the final B-board uses unseen layouts.
- `skills.py`: reusable skills shared by all programs.
- `skills/*.md`: the lessons behind the skills. When you learn something from a run, write it down here.
- `notes/`: your own experiment notes (create files freely).

Do **not** edit anything outside this directory. Do not read or use simulator ground truth: a program sees only
the API in `API.md`, which is camera images, arm sensors and the vision-language model. The same programs will
run on the real robot.

## The debugging loop (iterative-debugging)

1. Read `API.md`, `skills/*.md` and the program you are about to change.
2. Pick one case, e.g. `d1c3`. Run it:
   `python3 tools/shida_eval.py run d1c3` prints a run id. Then `python3 tools/shida_eval.py wait <id>`, and repeat
   `wait` while it says `queued` or `running`. A case takes 5–15 minutes; one simulation runs at a time.
3. `python3 tools/shida_eval.py report <id>` prints the score, which official score items were lost, every WALLX
   sub-instruction, every vision answer and any program error. Frames are saved under `results/<id>/frames/`.
   Open the last frames to see what really happened.
4. Find the first thing that went wrong, fix the program or skill, and write a one-line lesson into `skills/*.md`.
5. Re-run the same case to confirm the fix, then run the demo's other cases to check that nothing else broke.

Case list with instructions and score items: `python3 tools/shida_eval.py cases`.

## Rules for programs

- Every WALLX sub-instruction must use one of the sentence patterns in `API.md`. WALLX does not understand others.
- Always verify with the cameras after acting (`holding`, `check`), and retry a bounded number of times.
- Watch the clock: a case has 8 minutes of sim time (`time_left()`); finish with `home()` and `done()`.
- A person may change the scene mid-task (swap objects or plates, take the top cube off a tower, put the
  towel back). Look again before each step instead of trusting the first look.
- Distractors (an extra orange roll or cube, a marker pen, a small hand towel) must not be moved.

"""Read gripper feedback as JSON lines and report observed opening or closing."""

import json
import math
import sys


SPEC = None


def gripper_angle(value):
    if hasattr(value, 'tolist'):
        value = value.tolist()
    if isinstance(value, (list, tuple)) and len(value) == 1:
        value = value[0]
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError('expected finite gripper angle in radians')
    return value


class Evaluator:
    def __init__(self, spec):
        self.closed_at = spec['closed_at_rad']
        self.open_at = spec['open_at_rad']
        self.sides = {'left': None, 'right': None}

    def observe(self, grippers):
        angles = {arm: gripper_angle(grippers[arm]) for arm in self.sides}
        transitions = []
        for arm, angle in angles.items():
            previous = self.sides[arm]
            if angle <= self.closed_at:
                current = 'closed'
            elif angle >= self.open_at:
                current = 'open'
            else:
                continue
            self.sides[arm] = current
            if previous is not None and previous != current:
                transitions.append({'arm': arm, 'from': previous, 'to': current, 'angle_rad': angle})
        return transitions


def main():
    if SPEC is None:
        raise SystemExit('Generate the script from a subtask before using it.')
    evaluator = Evaluator(SPEC)
    last_frame = -1
    for line in sys.stdin:
        if not line.strip():
            continue
        frame = None
        try:
            sample = json.loads(line)
            frame = sample['frame']
            if type(frame) is not int or frame <= last_frame:
                raise ValueError('frame must increase')
            transitions = evaluator.observe(sample['grippers'])
        except (KeyError, TypeError, ValueError, OverflowError):
            result = {'frame': frame, 'event': 'invalid_observation', 'transitions': []}
        else:
            last_frame = frame
            result = {'frame': frame, 'event': 'needs_review' if transitions else 'progress',
                      'transitions': transitions}
        print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()

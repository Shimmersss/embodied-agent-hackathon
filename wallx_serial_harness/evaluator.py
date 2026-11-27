import json
from pathlib import Path


def evaluator_spec():
    # WALL-X feedback for the G gripper is in radians. Separate thresholds suppress chatter.
    return {'kind': 'gripper_transition', 'closed_at_rad': 0.65, 'open_at_rad': 0.90}


def evaluator_script(spec):
    template = Path(__file__).with_name('evaluator_template.py').read_text(encoding='utf-8')
    encoded = json.dumps(spec, ensure_ascii=True, separators=(',', ':'))
    return template.replace('SPEC = None', f'SPEC = json.loads({encoded!r})', 1)

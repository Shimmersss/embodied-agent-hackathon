"""Custom termination terms for the 石大极客队 X2Real tasks (resolved by dotted path in task YAML)."""
from __future__ import annotations

import torch


def _nodes(env, cloth_name):
    obj = env.scene[cloth_name]
    pos = obj.data.nodal_pos_w
    pos = pos.torch if hasattr(pos, "torch") else pos
    return torch.as_tensor(pos)


def towel_clear_of_items(env, *, cloth_name: str, item_names: list, radius: float = 0.05, z_above: float = 0.04,
                         **_ignored) -> torch.Tensor:
    """True when no towel node lies over any item: within `radius` (xy) of the item centre and below item z + z_above."""
    nodes = _nodes(env, cloth_name)                      # [E, N, 3]
    clear = torch.ones(nodes.shape[0], dtype=torch.bool, device=nodes.device)
    for name in item_names:
        p = torch.as_tensor(env.scene[name].data.root_pos_w).to(nodes.device)   # [E, 3]
        dxy = torch.linalg.norm(nodes[..., :2] - p[:, None, :2], dim=-1)
        over = (dxy < radius) & (nodes[..., 2] < p[:, None, 2] + z_above)
        clear &= ~over.any(dim=-1)
    return clear


def towel_on_table(env, *, cloth_name: str, z_min: float = 0.70, x_range=(0.30, 1.15), y_range=(-0.70, 0.70),
                   **_ignored) -> torch.Tensor:
    """True when every towel node is above z_min and inside the table rectangle."""
    n = _nodes(env, cloth_name)
    ok = (n[..., 2] > z_min) & (n[..., 0] > x_range[0]) & (n[..., 0] < x_range[1]) & (n[..., 1] > y_range[0]) & (n[..., 1] < y_range[1])
    return ok.all(dim=-1)


def case_done(env, **_ignored) -> torch.Tensor:
    """A-board case finished (full live score with arms home, or the agent declared completion); see shida_case_runtime."""
    try:
        import shida_case_runtime
        try:
            shida_case_runtime.hold_base(env)
        except Exception as exc:
            print(f"[shida_case] hold_base failed: {exc!r}", flush=True)
        try:
            shida_case_runtime.towel_assist(env)
        except Exception as exc:
            print(f"[shida_case] towel_assist failed: {exc!r}", flush=True)
        flag = shida_case_runtime.done()
    except Exception:
        flag = False
    n = getattr(getattr(env, "unwrapped", env), "num_envs", 1)
    return torch.full((n,), bool(flag), dtype=torch.bool, device=getattr(getattr(env, "unwrapped", env), "device", "cpu"))

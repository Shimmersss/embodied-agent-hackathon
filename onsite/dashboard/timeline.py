"""What the agent and relay did, derived only from recorded events (agent_log.jsonl / action_audit)."""
from __future__ import annotations

# Events shown in the "key events" panel, with the fields the operator needs.
KEY_EVENTS = {
    "arm_select": ("选臂", ("target", "arm", "status", "reason", "point_base", "box", "seconds", "rejected")),
    "pickup_check": ("抓取核对", ("arm", "target", "held", "seconds", "error")),
    "pickup_drop_start": ("就地放下", ("arm", "held", "target")),
    "pickup_drop_done": ("放下完成", ("arm", "colour", "requests", "jaw")),
    "pickup_drop_failed": ("放下失败", ("arm", "colour", "jaw")),
    "grasp_confirmed": ("确认抓取", ("arm", "target", "vision", "jaw", "lift_cm")),
    "grasp_jaw_veto": ("夹口否决", ("arm", "target", "jaw")),
    "grasp_retry": ("重抓", ("arm", "target", "reason", "lift_cm")),
    "grasp_release": ("松开", ("arm", "target")),
    "onsite_hold_start": ("保持开始", ("reason",)),
    "onsite_hold_end": ("保持结束", ("reason", "requests")),
    "onsite_hold_expired": ("保持超时", ("reason", "requests")),
    "corrective": ("纠正", ("command", "reason")),
    "corrective_done": ("纠正结束", ("reason", "command")),
    "item_done": ("完成", ("colour", "item", "chunks")),
    "item_lost": ("丢失", ("colour", "item")),
    "scene_plan_retry": ("重读场景", ("look", "head_pitch")),
    "scene_plan_failed": ("场景未读出", ("looks", "head_pitch")),
    "llm_attempt_failed": ("DeepSeek 失败", ("attempt", "error", "s")),
    "onsite_agent_error": ("Agent 错误", ("error",)),
    "onsite_complete": ("Agent 判定完成", ("calls",)),
}

CATEGORY = {
    "card": "plan", "plan": "plan", "episode": "plan", "send": "plan", "struct_empty_plan": "plan",
    "scene_plan_retry": "plan", "scene_plan_failed": "plan",
    "verify": "verify", "recheck_hold": "verify", "recheck_release": "verify",
    "arm_select": "arm", "arm_select_start": "arm",
    "onsite_hold_start": "hold", "onsite_hold_end": "hold", "onsite_hold_expired": "hold",
}


def category(event: dict) -> str:
    name = event.get("event", "")
    if name in CATEGORY:
        return CATEGORY[name]
    if name.startswith(("grasp", "pickup")):
        return "grasp"
    if name.startswith("body"):
        return "body"
    if name in ("item_done", "item_lost", "reopen", "corrective", "corrective_done", "external_dropped"):
        return "ledger"
    if "error" in name or "failed" in name:
        return "error"
    return "other"


def summarize(events: list[dict]) -> dict:
    """Card order, item ledger, current command and the last check, from the events as recorded."""
    card = None
    items: list[dict] = []
    exclude: list = []
    current = None
    last_verify = None
    llm = []
    for ev in events:
        kind = ev.get("event")
        if kind == "card" and ev.get("bars"):
            card = ev["bars"]
        elif kind == "body_review" and ev.get("card_order"):
            card = ev["card_order"]
        elif kind == "plan":
            raw = ev.get("items") or ev.get("steps") or []
            items = [{"name": x if isinstance(x, str) else x.get("instruction", str(x)), "status": "todo"} for x in raw]
            exclude = ev.get("exclude") or []
        elif kind in ("item_done", "item_lost"):
            idx = ev.get("item")
            if isinstance(idx, int) and 0 <= idx < len(items):
                items[idx]["status"] = "done" if kind == "item_done" else "lost"
        elif kind == "reopen":
            for colour in ev.get("reopened") or []:
                for it in items:
                    if it["name"] == colour:
                        it["status"] = "todo"
        elif kind == "send":
            current = ev.get("instruction") or current
            idx = ev.get("step")
            if isinstance(idx, int) and 0 <= idx < len(items) and items[idx]["status"] in ("todo", "active"):
                for it in items:
                    if it["status"] == "active":
                        it["status"] = "todo"
                items[idx]["status"] = "active"
        elif kind == "verify":
            last_verify = ev
            if ev.get("llm_s") is not None:
                llm.append(ev["llm_s"])
    return {"card_order": card, "items": items, "exclude": exclude, "current_instruction": current,
            "last_verify": last_verify, "llm_seconds": llm[-30:]}


def key_events(events: list[dict], limit: int = 120) -> list[dict]:
    out = []
    for ev in events:
        spec = KEY_EVENTS.get(ev.get("event"))
        if spec is None:
            continue
        label, fields = spec
        out.append({"t": ev.get("t"), "event": ev["event"], "label": label, "category": category(ev),
                    "fields": {k: ev[k] for k in fields if ev.get(k) not in (None, "", [])}})
    return out[-limit:]


def hold_state(events: list[dict]) -> dict | None:
    """The relay's current hold, if the last hold event started one."""
    for ev in reversed(events):
        if ev.get("event") == "onsite_hold_start":
            return {"reason": ev.get("reason"), "since": ev.get("t")}
        if ev.get("event") in ("onsite_hold_end", "onsite_hold_expired"):
            return None
    return None


def audit_summary(record: dict) -> dict | None:
    """Keep what the audit table shows from one action_audit line (the raw rows are dropped)."""
    if record.get("event") != "chunk":
        return {"event": record.get("event"), "index": record.get("index"), "reason": record.get("reason"),
                "error_type": record.get("error_type")} if record.get("event") == "failure" else None
    rows = {}
    for arm in ("left_ee", "right_ee"):
        raw = (record.get("raw_actions") or {}).get(arm) or []
        rows[arm] = [round(float(r[6]), 3) for r in raw[::4]] if raw else []
    state = record.get("state") or {}
    return {
        "event": "chunk",
        "index": record.get("index"),
        "instruction": record.get("instruction"),
        "agent_ms": record.get("agent_ms"),
        "wallx_ms": record.get("wallx_ms"),
        "relay_ms": record.get("relay_ms"),
        "valid_rows": record.get("valid_rows"),
        "output_source": record.get("output_source"),
        "adjusted": bool(record.get("adjusted_actions")),
        "left_grip_curve": rows["left_ee"],
        "right_grip_curve": rows["right_ee"],
        "state": {arm: {k: state[arm][k] for k in ("position", "rotation_rpy", "gripper") if k in state[arm]}
                  for arm in ("left_ee", "right_ee") if isinstance(state.get(arm), dict)},
    }

"""Read the colour-order card: locate it in the head image, crop + upscale, then read the bars.

The card is small in the head view (about 110x70 px of 1280x720) and a single whole-image question
misread the bar order in testing, so the agent zooms in. DeepSeek's bounding boxes are not reliable
(one run boxed the bottom edge of the image), so each crop is checked for completeness and the search
falls back to (1) a normalised-coordinate box, then (2) four overlapping zoomed quadrants.
"""
from __future__ import annotations

import base64
import io

from PIL import Image

from deepseek import image_part

LOCATE = "You locate objects in robot camera images. Reply with JSON only."
READ = "You read colour-order cards: a white card with equal horizontal colour bars. Reply with JSON only."
READ_Q = ("Zoomed crop from the robot's head camera (top of the image = far edge of the table = top of the card). "
          "Is a white card with horizontal colour bars visible, and is the WHOLE card inside this crop (no edge cut off)? "
          "If so, list every colour bar from the TOP bar to the BOTTOM bar and describe each shade precisely "
          "(e.g. 'earth yellow / ochre' vs 'bright yellow'). "
          "Reply {\"card_visible\": true|false, \"complete\": true|false, \"bars\": [\"...\"], \"confidence\": \"high|medium|low\"}.")


def _b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    return base64.b64encode(buf.getvalue()).decode()


def _zoom(img: Image.Image, box, target=640) -> Image.Image:
    crop = img.crop(tuple(int(round(v)) for v in box))
    s = target / max(crop.size)
    return crop.resize((max(1, int(crop.width * s)), max(1, int(crop.height * s))), Image.LANCZOS)


def _question(colours, expected_bars=None) -> str:
    """With the task's colour words, the reader names each bar by its broad colour (the team, 2026-11-25: broad
    classes are enough; free shade names such as "dark blue / indigo" for the printed purple bar were dropped)."""
    question = READ_Q
    if colours:
        question = question.replace("and describe each shade precisely (e.g. 'earth yellow / ochre' vs 'bright yellow'). ",
                                    f"naming each bar with ONE of these broad colour words: {', '.join(colours)} (the closest one, "
                                    "even if the shade differs, e.g. a dark or dull purple is still purple). ")
    if expected_bars == 1:
        question = question.replace("a white card with horizontal colour bars",
                                    "a rectangular paper card with a single coloured region (white outlined in black, or pink)")
    return question


def _read_once(llm, crop: Image.Image, colours=None, expected_bars=None) -> dict:
    system = "Read the printed colour-order card. Reply with JSON only." if expected_bars == 1 else READ
    out = llm.ask_json(system, [{"type": "text", "text": _question(colours, expected_bars)},
                                image_part(_b64(crop))], max_tokens=1500)
    count = len(out.get("bars") or [])
    valid_count = count == expected_bars if expected_bars is not None else count >= 2
    out["ok"] = bool(out.get("card_visible") and out.get("complete") and valid_count)
    return out


def _hue(name: str) -> str:
    """Coarse colour key so 'bright red' and 'red' count as the same reading."""
    n = name.lower()
    for key in ("black", "white", "purple", "violet", "lavender", "pink", "magenta", "orange", "brown",
                "ochre", "earth", "mustard", "yellow", "green", "cyan", "blue", "red", "grey", "gray"):
        if key in n:
            return {"violet": "purple", "lavender": "purple", "magenta": "pink", "earth": "ochre", "mustard": "ochre",
                    "gray": "grey"}.get(key, key)
    return n


def _read(llm, crop: Image.Image, colours=None, expected_bars=None) -> dict:
    """Read up to 3 times; accept two agreeing readings (single reads dropped a bar in testing)."""
    seen = []
    for _ in range(3):
        out = _read_once(llm, crop, colours, expected_bars)
        if not out["ok"]:
            if not out.get("card_visible") or not out.get("complete"):
                return out                     # wrong crop: no point re-reading it
            continue
        key = tuple(_hue(b) for b in out["bars"])
        for prev_key, prev in seen:
            if prev_key == key:
                prev["agree"] = 2
                return prev
        seen.append((key, out))
    if seen:                                   # no agreement: keep the reading with the most bars
        best = max(seen, key=lambda kv: len(kv[0]))[1]
        best["agree"] = 1
        best["confidence"] = "low"
        return best
    return {"ok": False, "card_visible": True, "complete": True, "bars": []}


def _around(box, W, H, margin):
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    half = max(x1 - x0, y1 - y0, 60) * margin
    return (max(0, cx - half), max(0, cy - half), min(W, cx + half), min(H, cy + half))


def read_card(llm, head_b64: str, save_path: str | None = None, colours=None, expected_bars=None) -> dict:
    img = Image.open(io.BytesIO(base64.b64decode(head_b64))).convert("RGB")
    W, H = img.size
    tries = []
    # 1) pixel box, 2) box in 0-1000 normalised coordinates
    for mode in ("pixels", "normalised"):
        unit = f"in pixels of this {W}x{H} image" if mode == "pixels" else "in coordinates normalised to 0-1000 (x and y)"
        appearance = ("the small rectangle with one pink or black-outlined white region"
                      if expected_bars == 1 else "the white paper card with horizontal colour bars")
        loc = llm.ask_json(LOCATE, [
            {"type": "text", "text": f"Find {appearance} lying on the table. "
                                     f"Reply {{\"found\": true|false, \"box\": [x0, y0, x1, y1]}} {unit}."},
            image_part(head_b64)], max_tokens=1500)
        box = loc.get("box") or []
        if not loc.get("found") or len(box) != 4:
            tries.append({"mode": mode, "found": False})
            continue
        box = [float(v) for v in box]
        if mode == "normalised":
            box = [box[0] * W / 1000, box[1] * H / 1000, box[2] * W / 1000, box[3] * H / 1000]
        crop = _zoom(img, _around(box, W, H, 1.3))
        out = _read(llm, crop, colours, expected_bars)
        tries.append({"mode": mode, "box": [round(v) for v in box], "ok": out["ok"], "bars": out.get("bars")})
        if out["ok"]:
            if save_path:
                crop.save(save_path)
            return {"found": True, "via": mode, "bars": out["bars"], "confidence": out.get("confidence"),
                    "agree": out.get("agree"), "tries": tries}
    # 3) four overlapping quadrants, each zoomed
    for qi, (fx, fy) in enumerate(((0, 0), (0.45, 0), (0, 0.45), (0.45, 0.45))):
        box = (fx * W, fy * H, (fx + 0.55) * W, (fy + 0.55) * H)
        crop = _zoom(img, box, 1024)
        out = _read(llm, crop, colours, expected_bars)
        tries.append({"mode": f"quadrant{qi}", "ok": out["ok"], "bars": out.get("bars")})
        if out["ok"]:
            if save_path:
                crop.save(save_path)
            return {"found": True, "via": f"quadrant{qi}", "bars": out["bars"], "confidence": out.get("confidence"), "tries": tries}
    return {"found": False, "tries": tries}

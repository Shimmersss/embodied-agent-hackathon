"""Verbatim (Chinese) case instructions -> the English task sentences the structured D1 / D5 policies are tuned on.

The official client must receive the organiser's instruction word for word (A-board update, 2026-11-28); the harness
may process it. The relay converts it here once, so the agent, the grasp feedback and the head reframe all read the
same English task. Text without Chinese characters is passed through unchanged.
"""
import re

D1_CARD_TASK = ("Read the colour card from top to bottom. Put the matching tape rolls into the brown box in that order, "
                "each entirely below the rim. Leave unrelated objects in place.")
D5_CARD_TASK = ("Read the colour card from top to bottom. In that order, spread each indicated towel if needed, fold it in "
                "half once on the table, then put the folded towel fully inside the brown box.")
D1_COLOURS = (("土黄", "yellow"), ("红", "red"), ("黑", "black"), ("紫", "purple"), ("橙", "orange"), ("黄", "yellow"))
D5_COLOURS = (("白", "white"), ("粉", "pink"))
CARD_WORDS = ("提示纸", "色卡", "色条", "顺序")


def has_chinese(text):
    return bool(re.search(r"[一-鿿]", text or ""))


def _colours(text, table):
    found = []
    for word, colour in table:              # longer words first (土黄 before 黄), then keep the order in the text
        position = text.find(word)
        while position >= 0:
            found.append((position, colour))
            text = text[:position] + " " * len(word) + text[position + len(word):]
            position = text.find(word)
    return list(dict.fromkeys(colour for _, colour in sorted(found)))


def _names(colours, noun):
    words = [f"the {colour}" for colour in colours]
    joined = words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]
    return f"{joined} {noun}{'s' if len(colours) > 1 else ''}"


def d1_task(text):
    if any(word in text for word in CARD_WORDS):
        return D1_CARD_TASK  # the blind goal the real D1 runs used; the card itself decides colours and count
    clause = text[text.index("只"):] if "只" in text else text
    colours = _colours(clause.split("，其他")[0].split("；")[0], D1_COLOURS)
    if colours:
        task = f"Put {'only ' if '只' in text else ''}{_names(colours, 'tape roll')} into the brown box."
    else:
        task = "Put the tape roll into the brown box."
    if "不要动" in text or "不要放" in text or "只" in text:
        task += " Do not move the other tape rolls."
    return task


def d5_task(text):
    if any(word in text for word in CARD_WORDS):
        task = D5_CARD_TASK
        if "只" in text:
            colours = _colours(text[text.index("只"):].split("，")[0], D5_COLOURS)
            if len(colours) == 1:
                task += f" Work only on the {colours[0]} towel."
    else:
        target = text.split("，")[0] if "只" not in text else text[text.index("只"):].split("，")[0]
        colours = _colours(target, D5_COLOURS)
        if len(colours) != 1:
            return None
        task = (f"Fold {'only ' if '只' in text else ''}the {colours[0]} towel in half once on the table, then put it "
                "fully inside the brown box and release it.")
        others = [colour for _, colour in D5_COLOURS if colour != colours[0]]
        if "留在原位" in text or "不要动" in text:
            task += f" Leave the {others[0]} towel in place."
    if "擦手巾" in text:
        task += " Leave the small hand towel in place."
    return task


def task_for(demo, text):
    """English task for the verbatim instruction, or the text itself when it is not Chinese or not understood."""
    text = (text or "").strip()
    if not has_chinese(text):
        return text
    task = {"d1": d1_task, "d5": d5_task}.get(demo, lambda _text: None)(text)
    return task or text


def detect_demo(text):
    """Which A/B-board Demo a verbatim instruction belongs to (WebUI evaluation sends only the case text)."""
    text = (text or "").strip()
    low = text.lower()
    if "对折" in text or "fold" in low and "towel" in low:   # before D4: D5 Case 5 says the fold is "掀开"
        return "d5"
    if "毛巾" in text and "掀" in text or "towel" in low and any(w in low for w in ("lift", "uncover")):
        return "d4"
    if any(w in text for w in ("方块", "叠", "摆堆", "一堆")) or "cube" in low:
        return "d3"
    if any(w in text for w in ("丝带卷", "胶带", "提示纸")) or "卷" in text and "收纳盒" in text or "tape roll" in low:
        return "d1"
    if any(w in text for w in ("垃圾", "盘", "可回收", "有害")) or "plate" in low or "waste" in low:
        return "d2"
    return None

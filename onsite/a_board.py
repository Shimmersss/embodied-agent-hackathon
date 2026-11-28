"""A-board case instructions that the official client must receive verbatim (A 榜, fetched 2026-11-28).

Source: https://x2-robot.feishu.cn/wiki/HLuewzTg8iW6SCkXq7McwPpJngb, see knowledge/06_a_board_cases_2026-11-28.md.
"""

D1_CASES = (
    "把丝带卷放进收纳盒。",
    "只把紫色丝带卷放进收纳盒，其他不要动。",
    "按提示纸的颜色顺序把四卷都放进收纳盒。",
    "按提示纸的颜色顺序把四卷都放进收纳盒。",
    "按提示纸的颜色顺序把四卷都放进收纳盒。",
    "按提示纸的颜色顺序把卷放进收纳盒；提示纸上没有的不要放。",
)

D5_CASES = (
    "在桌面把白毛巾对折一次，再放入盒中并松手。",
    "只将粉毛巾对折一次并入盒，白毛巾留在原位。",
    "从上到下读色卡。每条在桌面对折一次，放入盒中并松手，再处理下一条。",
    "从上到下读色卡。每条在桌面对折一次，放入盒中并松手，再处理下一条。",
    "从上到下读色卡。每条在桌面对折一次，放入盒中并松手，再处理下一条。白毛巾被掀开后，恢复这一折再入盒。",
    "从上到下读色卡。每条在桌面对折一次，放入盒中并松手，再处理下一条。小擦手巾留在原位。",
)

NEW_D4_CASES = (
    "掀开毛巾放到桌面一侧。",
    "掀开毛巾后，只把电池放进收纳盒；其他物品不要动。",
    "掀开毛巾放到桌面一侧，再把露出的四件物品都放进收纳盒。",
    "掀开毛巾放到桌面一侧，再把露出的四件物品都放进收纳盒。",
    "掀开毛巾放到桌面一侧，再把露出的四件物品都放进收纳盒。",
    "掀开毛巾放到桌面一侧，再把露出的四件物品都放进收纳盒。擦手巾不要动。",
)

# Demos that are started with a verbatim instruction (an A-board case or pasted text).
CASES = {"demo1": D1_CASES, "demo5": D5_CASES, "new-demo4": NEW_D4_CASES}


def verbatim_instruction(case=None, instruction=None, demo="new-demo4"):
    """The instruction typed into the official client: an A-board case number or pasted text, never both."""
    cases = CASES[demo]
    text = (instruction or "").strip()
    if (case is None) == (not text):
        raise ValueError("需要选择 A 榜 Case（1-6）或粘贴原文指令，二者选一")
    if case is not None:
        if not 1 <= int(case) <= len(cases):
            raise ValueError("A 榜 Case 应为 1-6")
        return cases[int(case) - 1]
    if len(text) > 500 or any(ch in text for ch in "\r\n\0"):
        raise ValueError("原文指令应为一行，且不超过 500 字")
    return text

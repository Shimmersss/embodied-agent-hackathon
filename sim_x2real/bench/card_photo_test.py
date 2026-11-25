"""Can the agent read the PRINTED tape colour card (a phone photo of the print, submission/photos/胶带颜色顺序.jpg)
and match each bar to the right tape roll? Real DeepSeek, the agent's own code (card.read_card / card._read,
agent_struct.norm, agent_struct PARSE "present"), 2026-11-25.

  T1  the photo as the zoomed crop (card._read, which reads up to 3 times and needs 2 agreeing readings)
  T2  the photo on a real table photo at head-camera size, flat on the table (foreshortened), several sizes and
      places -> card.read_card (locate, crop, read) -> norm -> order
  T3  the card and the four real tape-roll photos in one image -> card order (read_card) and the tape colours the
      agent sees (PARSE "present") -> every card colour has its tape
Truth (top to bottom): red, black, yellow (earth-yellow), purple.
usage (4090): python card_photo_test.py <photo dir> <out dir> [repeats]
"""
import base64
import io
import json
import os
import sys

from PIL import Image

sys.path.insert(0, "/home/chase/LZX/shida/agent")
os.environ.setdefault("AGENT_DIR", "/tmp")
import agent_struct as st          # noqa: E402
import card as card_mod            # noqa: E402
from deepseek import DeepSeek, image_part   # noqa: E402

PHOTOS, OUT = sys.argv[1], sys.argv[2]
REP = int(sys.argv[3]) if len(sys.argv) > 3 else 3
os.makedirs(OUT, exist_ok=True)
LLM = DeepSeek("deepseek-flash")
TRUTH = ["red", "black", "yellow", "purple"]
WORDS = st.DEMOS["d1"]["colours"]          # broad colour words, as the agent passes them
CARD = Image.open(os.path.join(PHOTOS, "胶带颜色顺序.jpg")).convert("RGB")
TAPES = {"tape_red.jpg": "red", "tape_black.jpg": "black", "tape_dirty_yellow.jpg": "yellow", "tape_purple.jpg": "purple"}


def b64(im):
    buf = io.BytesIO()
    im.convert("RGB").save(buf, "JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode()


def mapped(bars):
    return [st.norm("d1", b) for b in bars or []]


res = {"T1": [], "T2": [], "T3": []}
# ---------------------------------------------------------------- T1
for k in range(REP):
    # as a real crop looks: the card with some table around it (edge to edge, the reader rightly says "cut off")
    pad = Image.new("RGB", (CARD.width + 120, CARD.height + 120), (70, 120, 70))
    pad.paste(CARD, (60, 60))
    crop = card_mod._zoom(pad, (0, 0, pad.width, pad.height))
    out = card_mod._read(LLM, crop, WORDS)
    got = mapped(out.get("bars"))
    ok = got == TRUTH
    res["T1"].append({"llm_bars": out.get("bars"), "agent": got, "agree": out.get("agree"), "ok": ok})
    print("T1", k, out.get("bars"), "->", got, "OK" if ok else "WRONG", flush=True)

# ---------------------------------------------------------------- T2
bg = Image.open(os.path.join(PHOTOS, "box_brown.jpg")).convert("RGB").resize((1280, 720))
for w, place in ((70, (1000, 80)), (100, (180, 120)), (140, (980, 300))):
    h = int(w * CARD.height / CARD.width * 0.6)          # lying flat, seen at an angle: shorter top to bottom
    scene = bg.copy()
    scene.paste(CARD.resize((w, h)), place)
    scene.save(os.path.join(OUT, f"T2_{w}px.jpg"))
    for k in range(REP):
        out = card_mod.read_card(LLM, b64(scene), None, colours=WORDS)
        got = mapped(out.get("bars"))
        ok = bool(out.get("found")) and got == TRUTH
        res["T2"].append({"card_px": [w, h], "found": out.get("found"), "via": out.get("via"), "llm_bars": out.get("bars"),
                          "agent": got, "ok": ok})
        print("T2", f"{w}x{h}px", k, out.get("found"), out.get("bars"), "->", got, "OK" if ok else "WRONG", flush=True)

# ---------------------------------------------------------------- T3
scene = Image.new("RGB", (1280, 720), (60, 110, 60))
for i, f in enumerate(TAPES):
    scene.paste(Image.open(os.path.join(PHOTOS, f)).convert("RGB").resize((420, 300)), (20 + (i % 2) * 440, 40 + (i // 2) * 340))
scene.paste(CARD.resize((140, int(140 * CARD.height / CARD.width * 0.6))), (1000, 120))
scene.save(os.path.join(OUT, "T3_scene.jpg"))
for k in range(REP):
    c = card_mod.read_card(LLM, b64(scene), None, colours=WORDS)
    order = mapped(c.get("bars"))
    d = st.DEMOS["d1"]
    p = LLM.ask_json(st.PARSE.format(colours=", ".join(d["colours"]), obj=d["obj"], hints=st.HINTS["d1"]),
                     [{"type": "text", "text": "Task: Put the tape rolls into the brown box in the colour order shown on "
                       "the card, from top to bottom.\nHead camera image:"}, image_part(b64(scene))], max_tokens=3000)
    tapes = [st.norm("d1", x) for x in p.get("present", [])]
    ok = order == TRUTH and sorted(t for t in tapes if t) == sorted(TRUTH)
    cmds = [f"put the {st.WORDS['d1'].get(c, c)} tape roll into the brown box" for c in order if c]
    res["T3"].append({"card": c.get("bars"), "order": order, "tapes_llm": p.get("present"), "tapes": tapes,
                      "commands": cmds, "ok": ok})
    print("T3", k, "card", c.get("bars"), "->", order, "| tapes", p.get("present"), "->", tapes, "OK" if ok else "WRONG", flush=True)

summary = {t: f"{sum(r['ok'] for r in res[t])}/{len(res[t])}" for t in res}
res["summary"] = summary
print("SUMMARY", summary)
json.dump(res, open(os.path.join(OUT, "results.json"), "w"), ensure_ascii=False, indent=1)

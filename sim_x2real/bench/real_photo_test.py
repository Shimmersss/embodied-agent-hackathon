"""Test the struct agent's vision steps on REAL photos of the props (submission/photos), with real DeepSeek.

Until now every vision check ran on sim renders only. The real props look different (the "red" roll is magenta,
the earth-yellow roll is pale beige, the red cube leans orange), and the agent maps the LLM's colour words to its
fixed colours (agent_struct.norm). Three tests, each through the agent's own code:
  A. colour naming: one prop per photo -> struct's PARSE prompt ("present") -> norm() == expected colour
  B. scene: four props tiled into one image -> all four colours found
  C. colour card: card bars (exact colours of the printed cards) in 12 orders, pasted at head-camera size
     (~110 x 70 px in 1280 x 720) onto a real table photo -> card.read_card -> norm() order == truth
usage (4090): python real_photo_test.py <photo dir> <out dir>
"""
import base64
import io
import itertools
import json
import os
import random
import sys
import time

from PIL import Image

sys.path.insert(0, "/home/chase/LZX/shida/agent")
os.environ.setdefault("AGENT_DIR", "/tmp")
import agent_struct as st          # noqa: E402
from card import read_card         # noqa: E402
from deepseek import DeepSeek, image_part   # noqa: E402

PHOTOS, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
LLM = DeepSeek("deepseek-flash")
TAPES = {"tape_red.jpg": "red", "tape_black.jpg": "black", "tape_dirty_yellow.jpg": "yellow", "tape_purple.jpg": "purple"}
CUBES = {"cube_red.png": "red", "cube_yellow.png": "yellow", "cube_green.png": "green", "cube_blue.png": "blue"}
BAR = {"d1": {"red": (255, 0, 0), "black": (0, 0, 0), "yellow": (214, 160, 29), "purple": (112, 48, 160)},   # 胶带颜色顺序.png
       "d3": {"red": (255, 0, 0), "yellow": (255, 255, 0), "green": (0, 176, 80), "blue": (0, 176, 240)}}   # 小方块颜色顺序.png


def b64(im, size=(1280, 720)):
    im = im.convert("RGB")
    if size:
        im = im.resize(size)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode()


def present(demo, img_b64, task):
    d = st.DEMOS[demo]
    out = LLM.ask_json(st.PARSE.format(colours=", ".join(d["colours"]), obj=d["obj"], hints=st.HINTS[demo]),
                       [{"type": "text", "text": f"Task: {task}\nHead camera image:"}, image_part(img_b64)], max_tokens=3000)
    raw = out.get("present", [])
    return raw, [st.norm(demo, x) for x in raw]


results = {"A": [], "B": [], "C": []}
# ---------------------------------------------------------------- A. one prop per photo
for demo, table, task in (("d1", TAPES, "Put the tape roll into the brown box."),
                          ("d3", CUBES, "Put the cube onto the pink plate.")):
    for f, truth in table.items():
        raw, got = present(demo, b64(Image.open(os.path.join(PHOTOS, f))), task)
        ok = got == [truth]
        results["A"].append({"photo": f, "truth": truth, "llm_words": raw, "agent_colours": got, "ok": ok})
        print("A", f, truth, raw, got, "OK" if ok else "WRONG", flush=True)

# ---------------------------------------------------------------- B. four props in one image
for demo, table, task in (("d1", TAPES, "Put all four tape rolls into the brown box."),
                          ("d3", CUBES, "Stack the cubes on the pink plate.")):
    tiles = [Image.open(os.path.join(PHOTOS, f)).convert("RGB").resize((640, 360)) for f in table]
    scene = Image.new("RGB", (1280, 720))
    for i, t in enumerate(tiles):
        scene.paste(t, ((i % 2) * 640, (i // 2) * 360))
    scene.save(os.path.join(OUT, f"B_{demo}.jpg"))
    raw, got = present(demo, b64(scene, None), task)
    ok = sorted(c for c in got if c) == sorted(table.values())
    results["B"].append({"demo": demo, "llm_words": raw, "agent_colours": got, "ok": ok})
    print("B", demo, raw, got, "OK" if ok else "WRONG", flush=True)

# ---------------------------------------------------------------- C. colour card at head-camera size on a real table
rnd = random.Random(0)
bg = Image.open(os.path.join(PHOTOS, "box_brown.jpg")).convert("RGB").resize((1280, 720))
for demo in ("d1", "d3"):
    perms = list(itertools.permutations(BAR[demo]))
    rnd.shuffle(perms)
    for order in perms[:6]:
        card = Image.new("RGB", (110, 76), (245, 245, 240))           # white card as the head camera sees it
        for i, c in enumerate(order):                                 # bars top (far edge) to bottom
            card.paste(Image.new("RGB", (94, 13), BAR[demo][c]), (8, 6 + i * 17))
        scene = bg.copy()
        scene.paste(card, (1000, 90))
        name = f"C_{demo}_{''.join(c[0] for c in order)}.jpg"
        scene.save(os.path.join(OUT, name))
        t0 = time.time()
        r = read_card(LLM, b64(scene, None), os.path.join(OUT, name.replace(".jpg", "_crop.jpg")))
        got = [st.norm(demo, b) for b in r.get("bars", [])] if r.get("found") else []
        ok = got == list(order)
        results["C"].append({"demo": demo, "truth": list(order), "bars": r.get("bars"), "agent_order": got,
                             "found": r.get("found"), "ok": ok, "s": round(time.time() - t0, 1)})
        print("C", demo, list(order), r.get("bars"), got, "OK" if ok else "WRONG", flush=True)

summary = {k: f"{sum(x['ok'] for x in v)}/{len(v)}" for k, v in results.items()}
summary["llm_calls"] = LLM.calls
print("SUMMARY", json.dumps(summary))
json.dump({"summary": summary, **results}, open(os.path.join(OUT, "results.json"), "w"), indent=1, ensure_ascii=False)

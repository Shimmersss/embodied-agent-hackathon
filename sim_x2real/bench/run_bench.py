"""Compare vision LLMs as the agent's step checker on the labelled benchmark (build_bench.py).

Question per sample (the agent's most important judgment): given the task, the command being executed and the
three current camera views, has the command been achieved? -> {"done": true|false}. Ground truth comes from the
sim's object poses, not from any model.

usage:
  python run_bench.py <bench_dir> --models models.json [--n 160] [--seed 0] [--workers 4] [--only name,...]
models.json: a list of model configs, e.g.
  [{"name": "deepseek-flash", "provider": "openai_compat", "base_url": "https://api.deepseek.com",
    "model": "deepseek-flash", "key_file": "~/.deepseek_key"},
   {"name": "gpt", "provider": "openai_compat", "base_url": "https://api.openai.com/v1",
    "model": "<fill in the GPT vision model you want>", "key_file": "~/.openai_key"},
   {"name": "claude-opus-5-5", "provider": "anthropic", "model": "claude-opus-5-5", "key_file": "~/.anthropic_key"}]
Keys are read from the files (first line) and never printed. Results: <bench_dir>/results/<name>.jsonl + summary.md
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures as cf
import io
import json
import os
import random
import re
import time
import urllib.request
from pathlib import Path

from PIL import Image

SYSTEM = """You check the progress of a two-arm table-top robot from its cameras. The robot is driven by a
vision-language-action policy that executes one English command at a time. You get the overall task, the command
being executed, and three current images: the head camera (looking down at the table from behind the arms; image
left = robot's left), and the left and right wrist cameras (each looking along its gripper).
Decide whether the COMMAND has been achieved in the scene as it is now (not whether the robot is still moving).
- "pick up X": X is held between the gripper's fingers, clearly lifted off the table.
- "put / place X into / onto Y": X rests inside / on Y now (not still held above it, not on the rim).
- "stack X on top of Y": X sits on Y.
- the whole task: every part of the task is achieved.
Reply with JSON only: {"done": true|false, "seen": "<one short sentence>"}"""


def split_views(path: Path) -> dict:
    """Saved strips are left wrist | head | right wrist at one height; wrist views are 4:3."""
    im = Image.open(path).convert("RGB")
    w, h = im.size
    ww = round(h * 4 / 3)
    parts = {"left_wrist": im.crop((0, 0, ww, h)), "front": im.crop((ww, 0, w - ww, h)), "right_wrist": im.crop((w - ww, 0, w, h))}
    out = {}
    for k, p in parts.items():
        buf = io.BytesIO()
        p.save(buf, "JPEG", quality=90)
        out[k] = base64.b64encode(buf.getvalue()).decode("ascii")
    return out


def question(s: dict) -> str:
    return f"Overall task: {s['task']}\nCommand being executed: {s['instruction']}\nHas the command been achieved now?"


def parse(text: str) -> dict:
    text = (text or "").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            raise ValueError(f"no JSON in reply: {text[:120]!r}")
        return json.loads(m.group(0))


def read_key(path: str) -> str:
    with open(os.path.expanduser(path)) as f:
        return f.readline().strip()


class OpenAICompat:
    """Chat Completions with image_url parts (DeepSeek, OpenAI GPT, any compatible service)."""

    def __init__(self, cfg):
        self.url = cfg["base_url"].rstrip("/") + "/chat/completions"
        self.model, self.key = cfg["model"], read_key(cfg["key_file"])
        self.max_tokens = int(cfg.get("max_tokens", 3000))      # reasoning models spend part of it on thinking
        self.extra = cfg.get("extra", {})
        self.token_param = cfg.get("token_param", "max_tokens")   # newer OpenAI models: max_completion_tokens

    def ask(self, s, views):
        content = [{"type": "text", "text": question(s)}]
        for name, label in (("front", "head camera"), ("left_wrist", "left wrist camera"), ("right_wrist", "right wrist camera")):
            content += [{"type": "text", "text": f"[{label}]"},
                        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + views[name]}}]
        body = {"model": self.model, self.token_param: self.max_tokens,
                "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}], **self.extra}
        req = urllib.request.Request(self.url, json.dumps(body).encode(),
                                     {"Content-Type": "application/json", "Authorization": "Bearer " + self.key})
        with urllib.request.urlopen(req, timeout=120) as r:
            reply = json.load(r)
        return reply["choices"][0]["message"].get("content") or ""


class Claude:
    """Claude via the official anthropic SDK (pip install anthropic)."""

    def __init__(self, cfg):
        import anthropic
        self.anthropic = anthropic
        self.client = anthropic.Anthropic(api_key=read_key(cfg["key_file"])) if cfg.get("key_file") else anthropic.Anthropic()
        self.model = cfg.get("model", "claude-opus-5-5")
        self.effort = cfg.get("effort")                      # optional: low / medium / high ... (model default if unset)

    def ask(self, s, views):
        content = [{"type": "text", "text": question(s)}]
        for name, label in (("front", "head camera"), ("left_wrist", "left wrist camera"), ("right_wrist", "right wrist camera")):
            content += [{"type": "text", "text": f"[{label}]"},
                        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": views[name]}}]
        kw = {"output_config": {"effort": self.effort}} if self.effort else {}
        # server-side fallback: if a safety classifier declines, the API re-runs the request on a fallback model
        resp = self.client.beta.messages.create(
            model=self.model, max_tokens=4000, system=SYSTEM, messages=[{"role": "user", "content": content}],
            betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kw)
        if resp.stop_reason == "refusal":
            raise ValueError("refused")
        return "".join(b.text for b in resp.content if b.type == "text")


def make_client(cfg):
    return Claude(cfg) if cfg["provider"] == "anthropic" else OpenAICompat(cfg)


def pick_samples(all_samples, n, seed):
    """Balanced: half done / half not done, spread over the command kinds."""
    rnd = random.Random(seed)
    out = []
    for lab in (True, False):
        pool = [s for s in all_samples if s["label_done"] is lab]
        kinds = sorted({s["kind"] for s in pool})
        per = {k: [s for s in pool if s["kind"] == k] for k in kinds}
        for v in per.values():
            rnd.shuffle(v)
        take = []
        while len(take) < n // 2 and any(per.values()):
            for k in kinds:
                if per[k] and len(take) < n // 2:
                    take.append(per[k].pop())
        out += take
    rnd.shuffle(out)
    return out


def run_model(cfg, samples, bench, workers):
    client = make_client(cfg)
    out_path = bench / "results" / f"{cfg['name']}.jsonl"
    done_ids = set()
    if out_path.exists():                                    # resume
        done_ids = {json.loads(l)["id"] for l in open(out_path)}

    def one(s):
        t0 = time.time()
        try:
            text = client.ask(s, split_views(bench / s["image"]))
            pred = bool(parse(text).get("done"))
            err = None
        except Exception as exc:                             # never log keys or full replies
            pred, err = None, f"{type(exc).__name__}: {str(exc)[:120]}"
        return {"id": s["id"], "kind": s["kind"], "source": s["source"], "label": s["label_done"], "pred": pred,
                "sec": round(time.time() - t0, 2), "error": err}

    todo = [s for s in samples if s["id"] not in done_ids]
    with cf.ThreadPoolExecutor(workers) as ex, open(out_path, "a") as fo:
        for r in ex.map(one, todo):
            fo.write(json.dumps(r) + "\n")
            fo.flush()
    ids = {s["id"] for s in samples}
    return [r for r in (json.loads(l) for l in open(out_path)) if r["id"] in ids]


def summarise(name, rows):
    ok = [r for r in rows if r["pred"] is not None]
    tp = sum(r["pred"] and r["label"] for r in ok)
    tn = sum((not r["pred"]) and (not r["label"]) for r in ok)
    fp = sum(r["pred"] and not r["label"] for r in ok)
    fn = sum((not r["pred"]) and r["label"] for r in ok)
    pos, neg = tp + fn, tn + fp
    secs = sorted(r["sec"] for r in ok) or [0]
    by_kind = {}
    for k in sorted({r["kind"] for r in ok}):
        kk = [r for r in ok if r["kind"] == k]
        by_kind[k] = f"{sum(r['pred'] == r['label'] for r in kk)}/{len(kk)}"
    return {"model": name, "n": len(rows), "errors": len(rows) - len(ok),
            "accuracy": round((tp + tn) / max(1, len(ok)), 3),
            "balanced_acc": round(((tp / max(1, pos)) + (tn / max(1, neg))) / 2, 3),
            "recall_done": round(tp / max(1, pos), 3),           # finished steps it recognises
            "false_done": round(fp / max(1, neg), 3),            # unfinished steps it calls done (agent stops early)
            "sec_mean": round(sum(secs) / len(secs), 1), "sec_p90": secs[int(0.9 * (len(secs) - 1))],
            "by_kind": by_kind}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bench")
    ap.add_argument("--models", required=True)
    ap.add_argument("--n", type=int, default=160)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    bench = Path(a.bench)
    (bench / "results").mkdir(exist_ok=True)
    allsamp = [json.loads(l) for l in open(bench / "samples.jsonl")]
    samples = pick_samples(allsamp, a.n, a.seed)
    cfgs = json.load(open(a.models))
    only = set(filter(None, a.only.split(",")))
    summaries = []
    for cfg in cfgs:
        if only and cfg["name"] not in only:
            continue
        t0 = time.time()
        rows = run_model(cfg, samples, bench, a.workers)
        s = summarise(cfg["name"], rows)
        s["wall_min"] = round((time.time() - t0) / 60, 1)
        summaries.append(s)
        print(json.dumps(s, ensure_ascii=False), flush=True)
    lines = ["| model | n | errors | accuracy | balanced acc | recall (done) | false done | s/call mean | s/call p90 | by kind |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for s in summaries:
        lines.append(f"| {s['model']} | {s['n']} | {s['errors']} | {s['accuracy']} | {s['balanced_acc']} | {s['recall_done']} | "
                     f"{s['false_done']} | {s['sec_mean']} | {s['sec_p90']} | {s['by_kind']} |")
    (bench / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

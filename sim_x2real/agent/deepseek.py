"""Minimal DeepSeek chat client (OpenAI-compatible endpoint, stdlib only).

The key is read from a file (first line), never from the command line or the log.
deepseek-flash accepts images (OpenAI image_url content parts); deepseek-v4-pro is text only.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request

MIN_TOKENS = int(os.environ.get("DEEPSEEK_MIN_TOKENS", "3000"))
API = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com") + "/chat/completions"


def _key() -> str:
    path = os.environ.get("DEEPSEEK_KEY_FILE", "/home/chase/LZX/shida/agent/.deepseek_key")
    with open(path) as f:
        return f.readline().strip()


def image_part(jpeg_b64: str) -> dict:
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + jpeg_b64}}


def parse_json(text: str) -> dict:
    """Parse the first JSON object in a reply (tolerates ```json fences and surrounding prose)."""
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError(f"no JSON object in reply: {text[:200]!r}")
    return json.loads(m.group(0))


class DeepSeek:
    def __init__(self, model: str = "deepseek-flash", timeout: float = 90.0):
        self.model, self.timeout = model, timeout
        self.key = _key()
        self.calls = 0
        self.seconds = 0.0

    def chat(self, system: str, content, *, max_tokens: int = 1500, temperature: float = 0.0, retries: int = 4) -> str:
        max_tokens = max(max_tokens, MIN_TOKENS)      # reasoning comes out of the same budget
        body = {"model": self.model, "temperature": temperature, "max_tokens": max_tokens,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}]}
        data = json.dumps(body).encode()
        last = None
        for attempt in range(retries):
            req = urllib.request.Request(API, data, {"Content-Type": "application/json",
                                                     "Authorization": "Bearer " + self.key})
            t0 = time.time()
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    reply = json.load(r)
                self.calls += 1
                self.seconds += time.time() - t0
                choice = reply["choices"][0]
                text = choice["message"].get("content") or ""
                if not text.strip() and choice.get("finish_reason") == "length" and body["max_tokens"] < 8000:
                    # deepseek-flash reasons before answering (~450-950 tokens, sometimes more); when the budget
                    # runs out inside the reasoning the answer is empty -> ask again with a bigger budget
                    body["max_tokens"] = min(8000, body["max_tokens"] * 2)
                    data = json.dumps(body).encode()
                    continue
                return text
            except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as exc:
                last = exc
                time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"DeepSeek call failed after {retries} tries: {last!r}")

    def ask_json(self, system: str, content, **kw) -> dict:
        text = ""
        for _ in range(3):
            text = self.chat(system, content, **kw)
            if text.strip():          # an empty reply happens now and then: ask the same question again
                break
        try:
            return parse_json(text)
        except (ValueError, json.JSONDecodeError):
            if not text.strip():
                raise ValueError("DeepSeek returned empty content three times")
            fix = self.chat("Return only the JSON object, nothing else.", f"Rewrite as one valid JSON object:\n{text}", **kw)
            return parse_json(fix)

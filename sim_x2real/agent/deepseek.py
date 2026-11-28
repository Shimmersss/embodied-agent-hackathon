"""Minimal DeepSeek chat client (OpenAI-compatible endpoint, stdlib only).

The key is read from a file (first line), never from the command line or the log.
deepseek-flash accepts images (OpenAI image_url content parts); deepseek-v4-pro is text only.
"""
from __future__ import annotations

from contextvars import ContextVar
import itertools
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request

MIN_TOKENS = int(os.environ.get("DEEPSEEK_MIN_TOKENS", "3000"))
API = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com") + "/chat/completions"
# The same client drives any OpenAI-compatible model (e.g. GPT for the LLM comparison, 2026-11-24):
#   DEEPSEEK_BASE_URL / DEEPSEEK_KEY_FILE / AGENT_MODEL pick the service, key and model;
#   DEEPSEEK_TOKEN_PARAM=max_completion_tokens for newer OpenAI models; DEEPSEEK_TEMPERATURE=none omits temperature;
#   DEEPSEEK_PROXY=http://host:port sends the HTTPS calls through a CONNECT proxy (relay_proxy.py).
TOKEN_PARAM = os.environ.get("DEEPSEEK_TOKEN_PARAM", "max_tokens")
TEMPERATURE = os.environ.get("DEEPSEEK_TEMPERATURE", "")
PROXY = os.environ.get("DEEPSEEK_PROXY", "")
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({"https": PROXY} if PROXY else {}))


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


# DEEPSEEK_TIMEOUT / DEEPSEEK_RETRIES cap one call (on site: a stalled check otherwise leaves WALL-X on an old
# command for minutes; 2026-11-27 Demo1 checks took 68-120 s). Unset: the caller's values.
TIMEOUT_CAP = float(os.environ["DEEPSEEK_TIMEOUT"]) if os.environ.get("DEEPSEEK_TIMEOUT") else None
RETRIES_CAP = int(os.environ["DEEPSEEK_RETRIES"]) if os.environ.get("DEEPSEEK_RETRIES") else None


CASE_RUN_DIR = ContextVar("CASE_RUN_DIR", default=None)

_LOG_LOCK = threading.Lock()
_CALL_IDS = itertools.count(1)


def _call_log(**entry):
    """One line per DeepSeek request / reply / failure in $AGENT_DIR/llm_log.jsonl (the run monitor shows them live).
    The key never appears; prompts and replies are cut to keep the file small."""
    folder = CASE_RUN_DIR.get() or os.environ.get("AGENT_DIR")
    if not folder:
        return
    entry["t"] = round(time.time(), 3)
    try:
        with _LOG_LOCK, open(os.path.join(folder, "llm_log.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError:
        pass


def _prompt_text(content) -> str:
    if isinstance(content, str):
        return content
    parts = [p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"]
    images = sum(1 for p in content if isinstance(p, dict) and p.get("type") == "image_url")
    return "\n".join(parts) + (f"\n[{images} image(s)]" if images else "")


class DeepSeek:
    def __init__(self, model: str = "deepseek-flash", timeout: float = 90.0):
        self.model, self.timeout = model, min(timeout, TIMEOUT_CAP) if TIMEOUT_CAP else timeout
        self.key = _key()
        self.calls = 0
        self.seconds = 0.0

    def chat(self, system: str, content, *, max_tokens: int = 1500, temperature: float = 0.0, retries: int = 4) -> str:
        max_tokens = max(max_tokens, MIN_TOKENS)      # reasoning comes out of the same budget
        body = {"model": self.model, TOKEN_PARAM: max_tokens,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}]}
        if TEMPERATURE.lower() != "none":
            body["temperature"] = float(TEMPERATURE) if TEMPERATURE else temperature
        data = json.dumps(body).encode()
        last = None
        if RETRIES_CAP:
            retries = min(retries, RETRIES_CAP)
        call = f"{os.getpid()}-{next(_CALL_IDS)}"
        started = time.time()
        _call_log(event="llm_request", id=call, model=self.model, system=system[:400],
                  prompt=_prompt_text(content)[:3000])
        for attempt in range(retries):
            req = urllib.request.Request(API, data, {"Content-Type": "application/json",
                                                     "Authorization": "Bearer " + self.key})
            t0 = time.time()
            try:
                with _OPENER.open(req, timeout=self.timeout) as r:
                    reply = json.load(r)
                self.calls += 1
                self.seconds += time.time() - t0
                choice = reply["choices"][0]
                text = choice["message"].get("content") or ""
                if not text.strip() and choice.get("finish_reason") == "length" and body[TOKEN_PARAM] < 8000:
                    # deepseek-flash reasons before answering (~450-950 tokens, sometimes more); when the budget
                    # runs out inside the reasoning the answer is empty -> ask again with a bigger budget
                    body[TOKEN_PARAM] = min(8000, body[TOKEN_PARAM] * 2)
                    data = json.dumps(body).encode()
                    _call_log(event="llm_retry", id=call, reason="empty answer, reasoning ran out of tokens",
                              reasoning=(choice["message"].get("reasoning_content") or "")[-2000:])
                    continue
                _call_log(event="llm_reply", id=call, seconds=round(time.time() - started, 2), content=text[:6000],
                          reasoning=(choice["message"].get("reasoning_content") or "")[:4000],
                          finish=choice.get("finish_reason"), usage=reply.get("usage"))
                return text
            except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as exc:
                last = exc
                print(json.dumps({"event": "llm_attempt_failed", "attempt": attempt + 1, "error": type(exc).__name__,
                                  "s": round(time.time() - t0, 1), "t": round(time.time(), 3)}), flush=True)
                _call_log(event="llm_retry", id=call, reason=f"{type(exc).__name__} after {time.time() - t0:.1f} s")
                time.sleep(2 * (attempt + 1))
        _call_log(event="llm_error", id=call, seconds=round(time.time() - started, 2), error=repr(last)[:300])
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

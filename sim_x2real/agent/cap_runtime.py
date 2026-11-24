"""Program-as-policy runtime (ASPIRE-style) on top of WALLX.

A task program (programs/<demo>.py) is plain Python that runs in its own thread and calls the injected API below.
The websocket side (agent_proxy.handler) hands every policy request to Robot.on_request() and forwards the
current sub-instruction to WALLX. The program never sees simulator state: only camera images, the arm state
that is part of every WALLX request, and the answers of the vision-language model.

API available to programs (see API.md):
  task                         the task instruction (str)
  wallx(instruction, ...)      send one sub-instruction to WALLX, block until the arms settle (or a time limit)
  home()                       "Return both arms to the home position."
  see(question, cams, keys)    ask the VLM about the current images, returns a dict (JSON answer)
  check(condition, cams)       yes/no question about the current images -> (bool, reason)
  holding(arm, obj)            wrist-camera check: is `obj` held by `arm`? -> bool
  read_card()                  colour bars of the order card, top to bottom -> list[str] (may be empty)
  arms()                       arm sensors {left/right: height_cm, forward_cm, opening}
  elapsed(), time_left()       sim seconds used / left of the 8-minute case
  log(**kw)                    write to the agent log
  done(complete=True)          declare the task finished (ends the case)
"""
from __future__ import annotations

import base64
import json
import os
import threading
import time
import traceback

import numpy as np

import prompts
from card import read_card as _read_card
from deepseek import DeepSeek, image_part

HOME = "Return both arms to the home position."
CHUNK_S = 32 / 30
EPISODE_S = float(os.environ.get("AGENT_EPISODE_S", "480"))
CAM = {"head": "camera_front", "left": "camera_left", "right": "camera_right"}


class Stop(Exception):
    pass


class Robot:
    def __init__(self, log, state_dir: str, done_file: str = ""):
        self.log, self.state_dir, self.done_file = log, state_dir, done_file
        self.llm = DeepSeek(os.environ.get("AGENT_MODEL", "deepseek-flash"))
        self.cv = threading.Condition()
        self.obs = None
        self.n = 0
        self.instr = HOME
        self.sent = HOME
        self.idle_run = 0
        self.moved = False
        self.finished = False
        self.task = None
        self.reissue = {}
        self.thread = None
        self.t0 = time.time()

    # ------------------------------------------------------------------ websocket side
    def on_request(self, req: dict) -> str:
        with self.cv:
            self.obs = {"views": req.get("views") or {}, "state": req.get("state")}
            self.n += 1
            if self.task is None:
                self.task = req.get("instruction") or ""
            self.cv.notify_all()
            return self.instr

    def on_response(self, arms_idle: bool):
        with self.cv:
            self.idle_run = self.idle_run + 1 if arms_idle else 0
            if not arms_idle:
                self.moved = True
            self.cv.notify_all()

    def start(self, program_path: str):
        def run():
            try:
                self._wait_chunks(3)                        # let the head tilt down to the table first
                ns = self.namespace()
                with open(program_path) as f:
                    src = f.read()
                exec(compile(src, program_path, "exec"), ns)
                if "main" in ns:
                    ns["main"]()
                if not self.finished:
                    self.done(True)
            except Stop:
                pass
            except Exception as exc:
                self.log(event="program_error", error=repr(exc), tb=traceback.format_exc()[-2000:])
                self.instr = HOME
                if not self.finished:
                    self.done(False)
        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()

    # ------------------------------------------------------------------ helpers
    def _wait_chunks(self, k: int):
        with self.cv:
            target = self.n + k
            while self.n < target:
                self.cv.wait(timeout=600)

    def _views(self, cams) -> list:
        parts = []
        views = (self.obs or {}).get("views") or {}
        for c in cams:
            key = CAM.get(c, c)
            if views.get(key):
                parts += [{"type": "text", "text": f"[{prompts.VIEW_NAMES[key]}]"}, image_part(views[key])]
        return parts

    def _save(self, tag: str):
        try:
            from PIL import Image
            import io
            views = (self.obs or {}).get("views") or {}
            ims = [Image.open(io.BytesIO(base64.b64decode(views[k]))).convert("RGB")
                   for k in ("camera_left", "camera_front", "camera_right") if views.get(k)]
            h = min(im.height for im in ims)
            ims = [im.resize((int(im.width * h / im.height), h)) for im in ims]
            strip = Image.new("RGB", (sum(im.width for im in ims), h))
            x = 0
            for im in ims:
                strip.paste(im, (x, 0))
                x += im.width
            d = os.path.join(self.state_dir, "frames")
            os.makedirs(d, exist_ok=True)
            strip.save(os.path.join(d, f"{self.n:04d}_{tag}.jpg"), quality=80)
        except Exception:
            pass

    # ------------------------------------------------------------------ API
    def elapsed(self) -> float:
        return self.n * CHUNK_S

    def time_left(self) -> float:
        return EPISODE_S - self.elapsed()

    def arms(self) -> dict:
        out = {}
        st = (self.obs or {}).get("state") or {}
        for arm, key in (("left", "follow1_pos"), ("right", "follow2_pos")):
            try:
                v = np.asarray(st.get(key), dtype=float).reshape(-1)
                out[arm] = {"height_cm": round((0.164 + v[2]) * 100, 1), "forward_cm": round(v[0] * 100, 1),
                            "opening": round(float(v[6]), 2)}
            except Exception:
                pass
        return out

    def wallx(self, instruction: str, max_s: float = 45.0, settle_chunks: int = 6) -> dict:
        """Send one sub-instruction and block until the arms have moved and then stayed still for `settle_chunks`
        chunks (WALLX finished), or `max_s` sim seconds passed. Re-sending the same text restarts it."""
        if self.finished:
            raise Stop()
        text = instruction
        if self.sent.endswith(instruction):
            k = self.reissue.get(instruction, 0) + 1
            self.reissue[instruction] = k
            text = ("Try again: " if k == 1 else f"Attempt {k + 1}: ") + instruction
        with self.cv:
            self.instr = text
            self.moved = False
            self.idle_run = 0
            start = self.n
            self.log(event="send", instruction=text, t_sim=round(self.elapsed(), 1))
            limit = start + max(2, int(max_s / CHUNK_S))
            while True:
                if self.n >= limit:
                    break
                if self.n - start >= 2 and self.moved and self.idle_run >= settle_chunks:
                    break
                if self.n - start >= 8 and not self.moved:      # nothing happens (e.g. already done / not understood)
                    break
                if self.time_left() <= 0:
                    break
                self.cv.wait(timeout=600)
            self.sent = text
            out = {"chunks": self.n - start, "moved": self.moved, "settled": self.idle_run >= settle_chunks}
        self._save("wallx")
        self.log(event="wallx_end", instruction=text, **out)
        return out

    def home(self):
        return self.wallx(HOME, max_s=20, settle_chunks=3)

    def see(self, question: str, cams=("head",), keys=None) -> dict:
        schema = ("Reply with JSON only" + (f" with keys {list(keys)}" if keys else "") + ".")
        content = [{"type": "text", "text": f"Task of the robot: {self.task}\n{prompts.ROBOT}\n\nQuestion: {question}\n{schema}"}]
        content += self._views(cams)
        try:
            out = self.llm.ask_json("You are the eyes of a robot agent. Answer precisely from the images.", content, max_tokens=1500)
        except Exception as exc:
            out = {"error": repr(exc)}
        self.log(event="see", question=question[:300], cams=list(cams), answer=out)
        return out

    def check(self, condition: str, cams=("head",)) -> tuple[bool, str]:
        out = self.see(f"Is this true now: {condition}? Look carefully; the head camera looks down and cannot show height.",
                       cams, keys=("answer_true", "reason"))
        return bool(out.get("answer_true")), str(out.get("reason", ""))

    def holding(self, arm: str, obj: str) -> bool:
        views = (self.obs or {}).get("views") or {}
        cam = CAM[arm]
        if not views.get(cam):
            return False
        ref_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ref")
        content = [{"type": "text", "text": "Reference images: wrist cameras of grippers that ARE holding an object - the object "
                                            "appears large, right between the two black fingertips, close to the camera."}]
        for f in sorted(os.listdir(ref_dir)):
            with open(os.path.join(ref_dir, f), "rb") as fh:
                content.append(image_part(base64.b64encode(fh.read()).decode()))
        content += [{"type": "text", "text": f"Current {arm} wrist camera. Is the {obj} held between this gripper's fingertips "
                                             "(large and close, like in the references), or are the fingers empty? "
                                             "Reply JSON only: {\"holding\": true|false, \"seen\": \"<one sentence>\"}"},
                    image_part(views[cam])]
        try:
            out = self.llm.ask_json("You check robot grasps from wrist camera images. Reply with JSON only.", content, max_tokens=800)
        except Exception as exc:
            out = {"error": repr(exc)}
        self.log(event="holding", arm=arm, obj=obj, answer=out)
        return out.get("holding") is True

    def read_card(self) -> list:
        views = (self.obs or {}).get("views") or {}
        try:
            out = _read_card(self.llm, views.get("camera_front", ""), os.path.join(self.state_dir, "frames", "card_crop.jpg"))
        except Exception as exc:
            out = {"found": False, "error": repr(exc)}
        self.log(event="card", **out)
        return list(out.get("bars") or [])

    def done(self, complete: bool = True):
        self.finished = True
        self.instr = HOME
        self._save("done")
        if self.done_file:
            with open(self.done_file, "w") as fh:
                fh.write(json.dumps({"complete": complete, "t": time.time(), "program": True}))
        self.log(event="program_done", complete=complete, sim_s=round(self.elapsed(), 1), llm_calls=self.llm.calls,
                 wall=round(time.time() - self.t0, 1))
        raise Stop()

    def namespace(self) -> dict:
        api = {"task": self.task, "wallx": self.wallx, "home": self.home, "see": self.see, "check": self.check,
               "holding": self.holding, "read_card": self.read_card, "arms": self.arms, "elapsed": self.elapsed,
               "time_left": self.time_left, "done": self.done, "HOME": HOME,
               "log": lambda **kw: self.log(event="program", **kw)}
        import skills                       # reusable skills, written against the same API
        skills.bind(api)
        api.update({k: getattr(skills, k) for k in skills.__all__})
        return api

"""Incremental readers: parse only what was appended to a log since the last poll."""
from __future__ import annotations

from collections import deque
import json
from pathlib import Path
import threading


class JsonlTail:
    """Keep the records of a growing JSON-lines file; `summarize` may shrink each record (or drop it with None)."""

    def __init__(self, path: Path, summarize=None, keep: int = 4000):
        self.path = Path(path)
        self.summarize = summarize
        self.records: deque = deque(maxlen=keep)
        self.count = 0
        self._offset = 0
        self._partial = b""
        self._lock = threading.Lock()

    def poll(self) -> list:
        with self._lock:
            try:
                size = self.path.stat().st_size
            except OSError:
                return list(self.records)
            if size < self._offset:               # the file was replaced: start over
                self.records.clear()
                self.count, self._offset, self._partial = 0, 0, b""
            if size > self._offset:
                with self.path.open("rb") as f:
                    f.seek(self._offset)
                    data = self._partial + f.read(size - self._offset)
                self._offset = size
                lines = data.split(b"\n")
                self._partial = lines.pop()       # an unfinished last line waits for the next poll
                for line in lines:
                    if not line.strip():
                        continue
                    try:
                        obj = json.loads(line)
                    except ValueError:
                        continue
                    if self.summarize is not None:
                        obj = self.summarize(obj)
                        if obj is None:
                            continue
                    self.records.append(obj)
                    self.count += 1
            return list(self.records)


def text_tail(path: Path, limit: int = 6000) -> str | None:
    """The last `limit` bytes of a text log (read from the end, not the whole file)."""
    try:
        with Path(path).open("rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - limit))
            return f.read().decode("utf-8", errors="replace")
    except OSError:
        return None

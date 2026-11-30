# Copied from the 4090 (/home/chase/LZX/logs/extract_assets.py) on 2026-11-30 before the environment was deleted. Paths are the original ones.
import hashlib, json, tarfile
from pathlib import Path
src = Path("/home/chase/LZX/x2real_assets_dl"); out = Path("/home/chase/LZX/x2real/assets")
up = json.loads((src/"upload-manifest.json").read_text())
n = 0
for sh in up["shards"]:
    a = src/sh["path"]
    if not a.exists(): print("missing (already done?)", a.name, flush=True); continue
    assert a.stat().st_size == sh["bytes"], a
    with a.open("rb") as f: assert hashlib.file_digest(f, "sha256").hexdigest() == sh["sha256"], a
    with tarfile.open(a, "r:") as t:
        ms = [m for m in t.getmembers() if not m.name.lstrip("./").startswith("navigation")]
        t.extractall(out, members=ms, filter="data"); n += sum(m.isfile() for m in ms)
    a.unlink(); print("ok", a.name, "kept", len(ms), flush=True)
rows = [json.loads(l) for l in (src/"bundle/inventory.jsonl").read_text().splitlines()]
want = [r for r in rows if not r["path"].startswith("navigation/")]
bad = [r["path"] for r in want if not (out/r["path"]).is_file() or (out/r["path"]).stat().st_size != r["size"]]
print("expected", len(want), "extracted", n, "missing/size-mismatch", len(bad), bad[:5]); print("EXTRACT_DONE")

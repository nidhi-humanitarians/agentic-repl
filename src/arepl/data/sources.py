"""Pinned raw files: fixed Hugging Face commits, verified by SHA-256.

The first download of a file records its checksum in `sources.lock.json` (committed to git).
Every later download or reuse is checked against it, and a mismatch stops the loader.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = ROOT / "data" / "raw"
LOCK_FILE = ROOT / "sources.lock.json"

# repo -> pinned commit (checked 2026-11-23)
REPOS = {
    "osunlp/HippoRAG_2": "5ec05b38deecc3318bb432c69865959c56058990",
    "dgslibisey/MuSiQue": "c8f4f8c9465fb69d31a8eae894c3fd509c4ca321",
    "kensho/DocFinQA": "64ebaff62f692495bcc182f45cf9a9606251b19b",
}

# local subfolder for each repo
_LOCAL = {"osunlp/HippoRAG_2": "hipporag2", "dgslibisey/MuSiQue": "musique", "kensho/DocFinQA": "docfinqa"}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _read_lock() -> dict:
    if LOCK_FILE.exists():
        return json.loads(LOCK_FILE.read_text(encoding="utf-8"))
    return {}


def _write_lock(lock: dict) -> None:
    LOCK_FILE.write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def fetch(repo: str, filename: str) -> Path:
    """Return the local path of a pinned raw file, downloading it if needed, and verify it."""
    rev = REPOS[repo]
    path = RAW_DIR / _LOCAL[repo] / filename
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{filename}"
        tmp = path.with_suffix(path.suffix + ".part")
        print(f"  downloading {repo}/{filename} @ {rev[:8]} ...", flush=True)
        with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f, length=1 << 20)
        tmp.replace(path)

    key = f"{repo}@{rev}/{filename}"
    digest = _sha256(path)
    lock = _read_lock()
    if key not in lock:
        lock[key] = {"sha256": digest, "bytes": path.stat().st_size}
        _write_lock(lock)
    elif lock[key]["sha256"] != digest:
        raise RuntimeError(
            f"checksum mismatch for {key}: expected {lock[key]['sha256']}, got {digest}. "
            f"Delete {path} and re-download, or investigate the change.")
    return path

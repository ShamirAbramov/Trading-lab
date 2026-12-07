"""Crash-safe JSON persistence: atomic writes (tmp + os.replace) and tolerant reads."""
from __future__ import annotations

import json
import os
import shutil
import time


def write_json(path: str, obj, **kw) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, **kw)
    os.replace(tmp, path)


def read_json(path: str, default=None):
    """Missing -> default. Corrupt -> keep a .corrupt copy for inspection and return default."""
    if not os.path.exists(path):
        return default
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (ValueError, OSError):
        try:
            shutil.copy(path, f"{path}.corrupt-{int(time.time())}")
        except OSError:
            pass
        return default


class locked:
    """Exclusive lock for a read-modify-write of a shared state file (the 20-second watch and the 5-minute
    scan run side by side in the cloud). Linux/macOS only; a no-op where fcntl is missing (Windows)."""

    def __init__(self, path: str):
        self.path = path + ".lock"
        self.f = None

    def __enter__(self):
        try:
            import fcntl
        except ImportError:
            return self
        os.makedirs(os.path.dirname(os.path.abspath(self.path)) or ".", exist_ok=True)
        self.f = open(self.path, "a")
        fcntl.flock(self.f, fcntl.LOCK_EX)
        return self

    def __exit__(self, *a):
        if self.f:
            import fcntl
            fcntl.flock(self.f, fcntl.LOCK_UN)
            self.f.close()
        return False

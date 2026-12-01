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

"""Small helper: run I/O-bound calls in parallel (rate limits are enforced inside HttpClient)."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Dict, Iterable, Tuple, TypeVar

T = TypeVar("T")
R = TypeVar("R")


def pmap(fn: Callable[[T], R], items: Iterable[T], workers: int = 6) -> Dict[T, Tuple[bool, object]]:
    """Returns {item: (ok, result_or_exception)} preserving every outcome; never raises."""
    items = list(items)
    out: Dict[T, Tuple[bool, object]] = {}
    if not items:
        return out

    def run(x):
        try:
            return x, True, fn(x)
        except Exception as e:  # collected, not raised
            return x, False, e
    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(items)))) as ex:
        for x, ok, r in ex.map(run, items):
            out[x] = (ok, r)
    return out

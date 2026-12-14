"""Experience store: what the robot decided in replay, what it saw at that moment, and what came of it.

- `vectors`   fixed, a-priori scaling of the decision features (no statistics taken from the data, so the scaling
              itself cannot leak the future). Missing values -> 0 (neutral).
- `AsOfKnn`   nearest past cases. A case enters the index only from the day AFTER its outcome became known
              (replay trades are intraday, so outcomes of day d are usable from day d+1). Optional FAISS backend
              (same answers, faster on very large indexes); numpy brute force otherwise.
- `experience_filter`  the controlled test: take a new decision only if its k most similar past cases (same
              strategy) averaged more than `thr` R after costs. Parameters are fixed before the run (k=50, at least
              30 neighbours, thr=0) and are not tuned on the results.
- `journal_records`  decisions + outcomes in the AI brain's journal format (kind/key/t_event/t_known/...), so the
              brain's similar-case lookup can use replay experience with the same point-in-time rule."""
from __future__ import annotations

from datetime import datetime, time as dtime, timedelta, timezone
from typing import Dict, Iterable, Iterator, List, Optional, Sequence
from zoneinfo import ZoneInfo

import numpy as np

ET = ZoneInfo("America/New_York")
SCALE = (  # name, transform
    ("gap", lambda a: a / 0.05),
    ("rvol_cum", lambda a: np.log(np.maximum(a, 1e-3)) / 0.7),
    ("rvol_bar", lambda a: np.log(np.maximum(a, 1e-3)) / 0.7),
    ("z", lambda a: a / 2.0),
    ("rs", lambda a: a / 0.02),
    ("ext", lambda a: a / 2.0),
    ("day_ret", lambda a: a / 0.05),
    ("spy_ret", lambda a: a / 0.01),
    ("spy_trend", lambda a: a),
    ("spy_rv", lambda a: (a - 0.18) / 0.08),
    ("minute", lambda a: a / 120.0 - 1.0),
    ("dist_hod", lambda a: a / 2.0),
    ("atr_pct", lambda a: a / 0.03 - 1.0),
    ("price", lambda a: np.log(np.maximum(a, 0.5) / 50.0) / 1.5),
    ("adv_m", lambda a: np.log(np.maximum(a, 0.1) / 100.0) / 1.5),
    ("earn", lambda a: a),
)


def vectors(F: Dict[str, np.ndarray]) -> np.ndarray:
    cols = []
    for name, fn in SCALE:
        with np.errstate(invalid="ignore", divide="ignore"):
            v = fn(np.asarray(F[name], dtype=np.float64))
        cols.append(np.clip(np.nan_to_num(v, nan=0.0, posinf=3.0, neginf=-3.0), -3, 3))
    return np.stack(cols, axis=1).astype(np.float32)


class AsOfKnn:
    """Index of past cases per group; query(as_of_day) sees only cases whose outcome day < as_of_day."""

    def __init__(self, X: np.ndarray, y: np.ndarray, known_day: np.ndarray, group: np.ndarray, backend: str = "numpy"):
        self.X, self.y, self.kd, self.g = X.astype(np.float32), y.astype(np.float64), known_day, group
        self.backend = backend
        self.order = np.argsort(known_day, kind="stable")
        self._faiss = None
        if backend == "faiss":
            import faiss  # optional research dependency
            self._faiss = faiss

    def query(self, Xq: np.ndarray, gq: np.ndarray, as_of_day: int, k: int = 50):
        """Mean outcome and count of the k nearest cases known before as_of_day, same group. Returns (mean, n)."""
        n = len(Xq)
        mean = np.full(n, np.nan)
        cnt = np.zeros(n, int)
        avail = self.kd < as_of_day
        for gv in np.unique(gq):
            qi = np.where(gq == gv)[0]
            pool = np.where(avail & (self.g == gv))[0]
            if not len(pool):
                continue
            kk = min(k, len(pool))
            P = self.X[pool]
            Q = Xq[qi].astype(np.float32)
            if self._faiss is not None:
                idx = self._faiss.IndexFlatL2(P.shape[1])
                idx.add(np.ascontiguousarray(P))
                _, nb = idx.search(np.ascontiguousarray(Q), kk)
            else:
                d2 = (Q * Q).sum(1)[:, None] - 2 * Q @ P.T + (P * P).sum(1)[None, :]
                nb = np.argpartition(d2, kk - 1, axis=1)[:, :kk] if kk < len(pool) else np.tile(np.arange(len(pool)), (len(qi), 1))
            mean[qi] = self.y[pool][nb].mean(axis=1)
            cnt[qi] = kk
        return mean, cnt


def experience_filter(X, y, day, group, k: int = 50, min_n: int = 30, thr: float = 0.0, backend: str = "numpy"):
    """Walk forward day by day. For each decision on day D, look up the k most similar same-group decisions whose
    outcomes were known before D. keep = enough neighbours and their mean R > thr. Returns (keep, nb_mean, nb_n)."""
    day = np.asarray(day)
    knn = AsOfKnn(X, y, day, group, backend)
    keep = np.zeros(len(y), bool)
    nb_mean = np.full(len(y), np.nan)
    nb_n = np.zeros(len(y), int)
    for D in np.unique(day):
        qi = np.where(day == D)[0]
        m, c = knn.query(X[qi], group[qi], int(D), k)
        nb_mean[qi], nb_n[qi] = m, c
        keep[qi] = (c >= min_n) & (np.nan_to_num(m, nan=-9) > thr)
    return keep, nb_mean, nb_n


def _utc(day_int: int, minute: int) -> str:
    d = datetime(1970, 1, 1) + timedelta(days=int(day_int))
    t = datetime.combine(d.date(), dtime(9, 30), tzinfo=ET) + timedelta(minutes=int(minute) + 1)  # bar close
    return t.astimezone(timezone.utc).isoformat(timespec="seconds")


def journal_records(rows: Iterable[dict], account: str = "replay", version: str = "replay-1") -> Iterator[dict]:
    """rows: dicts with sym, day (int days), sid, side, t, fill, xm, ret, risk, R, why, features{}, tags[].
    Yields brain-journal records: one 'trade' (or 'reject' when the policy skipped it) at the decision moment and
    one 'outcome' known at the exit minute."""
    for r in rows:
        key = f"{account}-{r['sym']}-{(datetime(1970, 1, 1) + timedelta(days=int(r['day']))).date()}-{r['sid']}"
        t_ev = _utc(r["day"], r["t"])
        taken = bool(r.get("taken", True))
        yield dict(kind="trade" if taken else "reject", key=key, t_event=t_ev, t_known=t_ev, market="us",
                   symbol=r["sym"], strategy=r["sid"], side="long" if r["side"] > 0 else "short",
                   features={k: (None if v is None or not np.isfinite(v) else round(float(v), 4))
                             for k, v in r.get("features", {}).items()},
                   context=dict(tags=list(r.get("tags", [])), source="historical-replay"),
                   decision=dict(action="enter" if taken else "skip", account=account,
                                 reason_he=r.get("reason_he", "")),
                   versions=dict(strategy=version))
        if r.get("xm", -1) >= 0 and np.isfinite(r.get("ret", np.nan)):
            yield dict(kind="outcome", key=key, t_event=t_ev, t_known=_utc(r["day"], r["xm"]), market="us",
                       symbol=r["sym"], strategy=r["sid"],
                       result=dict(ret_pct=round(100 * float(r["ret"]), 4), r=round(float(r["R"]), 4),
                                   exit_reason=r.get("why", ""), net_of_cost=True, simulated=True))

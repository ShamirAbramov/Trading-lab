"""Run from repo root with codex_data dependencies. No broker or network."""
import hashlib
from datetime import datetime
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiments.codex_paper.paper import Ledger, model_digest, record_event
from tradinglab import ml, ml_us

DATA = Path(__file__).resolve().parents[1] / "codex_data"


class Integration(unittest.TestCase):
    def test_frozen_minutes_to_real_model_and_outcome(self):
        import duckdb
        with patch.object(sys, "path", [str(DATA), *sys.path]):
            from minute_store import index_store

        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        (root / "raw").mkdir()
        inv = root / "inventory"
        inv.mkdir()
        source = root / "raw/AAA.parquet"
        with duckdb.connect() as db:
            db.execute("""COPY (
                SELECT 'AAA' AS symbol, day + i * INTERVAL 1 MINUTE AS ts,
                    100.0 AS open, 101.0 AS high, 99.0 AS low,
                    100.0 AS close, 300 AS volume
                FROM range(TIMESTAMPTZ '2023-01-03 14:30:00Z',
                           TIMESTAMPTZ '2023-02-11 14:30:00Z',
                           INTERVAL 1 DAY) AS days(day)
                CROSS JOIN range(5) AS minutes(i)
                WHERE isodow(day) <= 5 AND day::DATE <> DATE '2023-01-16'
            ) TO ? (FORMAT parquet)""", [str(source)])
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        for name in ("per_symbol", "catalog", "per_year"):
            (inv / (name + ".csv")).write_text(f"symbol,digest\nAAA,{digest}\n")
        index_store(root)
        source.unlink()  # inference must use the frozen copy
        signal = datetime.fromisoformat("2023-02-10T10:00:00-05:00")
        epoch = int(signal.timestamp())
        with duckdb.connect(str(root / "minute_index.duckdb"), read_only=True) as db:
            rows = db.execute("""SELECT min(ts), first(open ORDER BY ts),
                    last(close ORDER BY ts), sum(volume)
                FROM development_minutes WHERE symbol='AAA' AND ts < ?
                GROUP BY ts::DATE ORDER BY min(ts)""", [signal]).fetchall()
        bars = [SimpleNamespace(time=t, open=float(o), close=float(c), volume=v)
                for t, o, c, v in rows]
        self.assertGreaterEqual(len(bars[:-1]), 22)
        self.assertEqual(bars[-1].volume, 1500)
        provider = SimpleNamespace(
            daily=lambda *args: SimpleNamespace(bars=bars[:-1]),
            intraday=lambda *args: SimpleNamespace(bars=bars[-1:]))
        setup = dict(score=1, rvol=2, change_pct=1, above_vwap_pct=1,
                     risk_pct=.5, minutes=30)
        for kind in ("logit", "gbm"):
            with self.subTest(kind=kind):
                samples = [[float((i+j) % 7) for j in range(len(ml_us.FEATS))]
                           for i in range(70)]
                model = ml.model_fit(kind, samples, [int(x[0] > 3) for x in samples])
                doc = dict(model=model, kind=kind, active=False)
                ledger = Ledger(root / (kind + ".db"), sha="a"*40,
                                model_hash=model_digest(doc), data_hash=digest,
                                freeze=epoch-3600, threshold=.5, cost_pct=.25)
                self.addCleanup(ledger.db.close)
                def score():
                    return record_event(ledger, doc, provider, "AAA", setup,
                                        signal.isoformat(), available_at=epoch,
                                        max_age=5, clock=lambda: epoch+1)
                result = score()
                self.assertTrue(0 <= result["prob"] <= 1)
                self.assertFalse(doc["active"])
                self.assertEqual(ledger.report()["all"]["pending"], 1)
                ledger.settle(result["key"], epoch+60, 1)
                report = ledger.report()
                bucket = "selected" if result["selected"] else "skipped"
                self.assertEqual(report[bucket]["mean_net_r"], .5)
                self.assertEqual(report["all"]["signals"], 1)

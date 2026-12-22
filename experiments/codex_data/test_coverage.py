import unittest
import pandas as pd
import numpy as np
from .coverage_audit import count_minutes, summarize, calendar, epoch_minute, inventory, REV


class TestInventory(unittest.TestCase):
    def setUp(self):
        self.s = calendar().iloc[:5]
        self.start = epoch_minute(self.s.open)
        self.end = epoch_minute(self.s.close)

    def test_interval_boundaries(self):
        seconds = np.array([self.start[1]-1, self.start[1], self.start[1],
                            self.start[1]+.001,self.end[1]-1,self.end[1]])*60
        t = count_minutes(self.s,seconds)
        self.assertEqual(t.seen.sum(),2)
        self.assertEqual(t.duplicates.sum(),1)
        self.assertEqual(t.partial.sum(),1)

    def test_no_imputed_listing_dates(self):
        seconds = self.start[[1,3]]*60
        t = count_minutes(self.s,seconds)
        self.assertEqual(summarize(t)['interior_unobserved'],t.expected.iloc[1:4].sum()-2)
        report=summarize(t)
        self.assertEqual(report['pre_observation']+report['post_observation']+
                         report['interior_unobserved'],t.unobserved.sum())
        self.assertEqual(t.absent.sum(),3)
        self.assertTrue((t.seen+t.unobserved==t.expected).all())

    def test_empty(self):
        t = count_minutes(self.s,np.array([]))
        self.assertIsNone(summarize(t)['first'])
        self.assertEqual(t.absent.sum(),5)

    def test_short_day(self):
        s = calendar()
        small = s[s.close-s.open==pd.Timedelta(minutes=210)].iloc[:1]
        ticks = np.arange(epoch_minute(small.open)[0],epoch_minute(small.close)[0])*60
        self.assertEqual(count_minutes(small,ticks).full_grid.sum(),1)

    def test_duplicate_paths(self):
        rows=[dict(rfilename='data/stocks/1m/'+letter+'/XYZ.parquet') for letter in 'XY']
        with self.assertRaises(ValueError):
            inventory(dict(sha=REV,siblings=rows))

    def test_manifest_freezes_membership(self):
        import tempfile, hashlib, duckdb
        from pathlib import Path
        from .minute_store import index_store
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            raw=root/'raw'
            raw.mkdir()
            inv=root/'inventory'
            inv.mkdir()
            with duckdb.connect() as db:
                for ticker in ['X','Y']:
                    db.execute("""COPY (SELECT ? AS symbol, TIMESTAMPTZ '2020-01-01 00:00:00Z' AS ts,
                        1 AS open,1 AS high,1 AS low,1 AS close,1 AS volume)
                        TO ? (FORMAT parquet)""",[ticker,str(raw/(ticker+'.parquet'))])
            digest=hashlib.sha256((raw/'X.parquet').read_bytes()).hexdigest()
            for name in ['catalog','per_year','per_symbol']:
                (inv/(name+'.csv')).write_text('symbol,digest\nX,'+digest+'\n')
            index_store(root)
            with duckdb.connect(str(root/'minute_index.duckdb')) as db:
                self.assertEqual(db.sql('SELECT symbol FROM development_minutes').fetchall(),[('X',)])
            (raw/'X.parquet').write_bytes(b'changed')
            with self.assertRaises(ValueError):
                index_store(root)

class Snapshot(unittest.TestCase):
    def setUp(self):
        import tempfile
        from pathlib import Path
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root/'raw').mkdir()
        self.inv = self.root/'inventory'
        self.inv.mkdir()
        for name in ('catalog', 'per_year'):
            (self.inv/(name+'.csv')).write_text('symbol\nAAA\n')
        self.source = self.root/'raw/AAA.parquet'
        self.manifest = self.inv/'per_symbol.csv'
        self.write("('AAA',100)")

    def write(self, rows):
        import duckdb, hashlib
        with duckdb.connect() as db:
            db.execute("""COPY (SELECT symbol,TIMESTAMPTZ '2023-01-04 14:30:00Z' ts,
                1 AS open,1 AS high,1 AS low,1 AS close,volume
                FROM (VALUES """ + rows + ") v(symbol,volume)) TO ? (FORMAT parquet)",[str(self.source)])
        self.manifest.write_text('symbol,digest\nAAA,' + hashlib.sha256(self.source.read_bytes()).hexdigest()+'\n')

    def test_identity(self):
        from .minute_store import index_store
        for values in ("('BBB',100)", "(NULL,100)", "('AAA',100),('AAA',900)", "('AAA',100),('AAA',100)"):
            with self.subTest(values=values):
                self.write(values)
                with self.assertRaises(ValueError):
                    index_store(self.root)

    def test_manifest_key(self):
        from .minute_store import index_store
        data = self.manifest.read_text()
        self.manifest.write_text(data + data.splitlines(True)[1])
        with self.assertRaises(ValueError):
            index_store(self.root)

    def test_frozen(self):
        import duckdb
        from .minute_store import index_store
        index_store(self.root)
        original = self.manifest.read_text()
        query = 'SELECT sum(volume) FROM development_minutes'
        with duckdb.connect(str(self.root/'minute_index.duckdb')) as db:
            self.write("('AAA',900)")
            self.assertEqual(db.execute(query).fetchone()[0],100)
        updated = self.manifest.read_text()
        self.manifest.write_text(original)
        with self.assertRaises(ValueError):
            index_store(self.root)
        with duckdb.connect(str(self.root/'minute_index.duckdb')) as db:
            self.assertEqual(db.execute(query).fetchone()[0],100)
        self.manifest.write_text(updated)
        index_store(self.root)
        with duckdb.connect(str(self.root/'minute_index.duckdb')) as db:
            self.assertEqual(db.execute(query).fetchone()[0],900)

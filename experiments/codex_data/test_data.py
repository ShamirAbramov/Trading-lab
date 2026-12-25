import tempfile
import unittest
from .build import calendar, setup, aggregate, duckdb, pd
from .finviz import ingest


class Data(unittest.TestCase):
    def setUp(self):
        self.db = duckdb.connect()
        self.addCleanup(self.db.close)

    def test_clock(self):
        grid = calendar()
        self.assertEqual(len(grid),2012)
        self.assertIn(210,grid.expected.values)
        self.assertEqual(set(grid.start_ts.dt.hour),{13,14})

    def test_grid(self):
        grid=calendar().iloc[:7].copy()
        grid['end_ts']=grid.start_ts+pd.Timedelta('2min')
        grid['expected']=2
        setup(self.db,grid)
        records=[]
        for i,ts in enumerate(grid.start_ts):
            offsets=[[0,1],[0],[],[0,0],[0,1],[0,1],[0,1]][i]
            for j in offsets:
                records.append((ts+pd.Timedelta(minutes=j),'X',2.,3.,1.,4. if i==4 else 2.,1.))
        frame=pd.DataFrame(records,columns='ts symbol open high low close volume'.split())
        with tempfile.TemporaryDirectory() as tmp:
            self.db.register('t',frame)
            self.db.execute("COPY t TO ? (FORMAT parquet)",[tmp+'/test.parquet'])
            aggregate(self.db,'X',tmp+'/test.parquet')
        rows=self.db.sql('SELECT quality,raw_price_return FROM returns_review ORDER BY session').fetchall()
        self.assertEqual([r[0] for r in rows],['complete','partial','absent','duplicate','invalid','complete','complete'])
        self.assertEqual([r[1] for r in rows],[None]*6+[0.])

        self.assertEqual(self.db.execute('SELECT count(*) FROM closing_pairs').fetchone()[0],1)

    def test_finviz(self):
        raw=b'Ticker,Sector,Price\nSPY,ETF,123\n'
        self.assertEqual(ingest(self.db,raw),1)
        self.assertEqual(ingest(self.db,raw),0)
        self.assertEqual(self.db.execute("SELECT count(*) FROM snapshots WHERE available_at<'2024-01-01'").fetchone()[0],0)

    def test_reject_bad_files(self):
        for raw in [b'Ticker,Ticker\nA,B',b'Ticker\nA\nA',b'Symbol\nA',b'Ticker\n=abc',b'Ticker,Price\nA']:
            with self.assertRaises(ValueError):
                ingest(self.db,raw)

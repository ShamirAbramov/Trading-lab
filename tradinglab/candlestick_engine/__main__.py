"""Offline closed-bar runner: python -m tradinglab.candlestick_engine [DOT]."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .engine import analyze_closed_bars


def main():
    ap=argparse.ArgumentParser(description='Offline confluence study, no broker connection or order submission')
    ap.add_argument('--bars', required=True, type=Path, help='Single-symbol normalized CSV/parquet; timestamp is UTC bar start')
    ap.add_argument('--symbol',required=True)
    ap.add_argument('--asset-class',required=True,choices=['EQUITY','CRYPTO'])
    ap.add_argument('--timeframe',required=True)
    ap.add_argument('--as-of',required=True,help='Timezone-aware ISO-8601 observation cutoff')
    ap.add_argument('--out',required=True,type=Path)
    args=ap.parse_args()
    f=pd.read_parquet(args.bars) if args.bars.suffix.lower()=='.parquet' else pd.read_csv(args.bars)
    if 'timestamp' in f.columns:
        # Do not silently interpret naive local timestamps as UTC.
        stamps=[pd.Timestamp(t) for t in f.pop('timestamp')]
        if any(pd.isna(t) or t.tzinfo is None for t in stamps):raise ValueError('explicit UTC offset required on all timestamps')
        f.index=pd.DatetimeIndex(pd.to_datetime(stamps, utc=True))
    if not isinstance(f.index,pd.DatetimeIndex) or f.index.tz is None:raise ValueError('aware bar-start index required')
    rows=analyze_closed_bars(f,asset_class=args.asset_class,symbol=args.symbol,timeframe=args.timeframe,as_of=pd.Timestamp(args.as_of))
    # JSON round trip prevents NaN/infinity from becoming fabricated zero values.
    result=dict(mode='OFFLINE_RESEARCH',trading_enabled=False,is_simulated_fill=False,
                source='local snapshot; point-in-time receipt not verified',count=len(rows),
                status_counts=rows['status'].value_counts().to_dict(),
                signals=json.loads(rows[rows['status']!='NO_SIGNAL'].to_json(orient='records',date_format='iso')))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
    print(json.dumps({k:v for k,v in result.items() if k!='signals'},ensure_ascii=False))

if __name__=='__main__':main()

"""Download pinned research files locally, never into the source tree."""
import subprocess
import sys
from pathlib import Path
from time import sleep

REV = "eff0dac55d843b3b83caec819efa213021a3e3e5"
URL = f"https://huggingface.co/datasets/syncster-data/historical-market-data/resolve/{REV}/data/stocks/1m"
ETF = """SPY QQQ DIA IWM MDY RSP VTI IWF IWD XLF XLK XLY XLP XLE XLU XLI XLV XLB XLC XLRE
SMH XBI KRE XRT ITB IYT EFA EEM EWJ FXI TLT IEF SHY TIP HYG LQD GLD SLV USO DBC VNQ""".split()
STOCK = """AAPL MSFT NVDA AMZN GOOGL META JPM BAC GS XOM CVX JNJ PFE WMT KO PG CAT BA HD DIS""".split()


def download(folder):
    folder.mkdir(exist_ok=True, parents=True)
    for symbol in ETF + STOCK:
        dest = folder / (symbol + '.parquet')
        if dest.exists():
            continue
        tmp = dest.with_suffix('.part')
        url = f'{URL}/{symbol[0]}/{symbol}.parquet'
        job = subprocess.run(['curl','-fsSL','--max-time','60','--proto','=https',
                              '-o',str(tmp),'-w','%{http_code}',url],capture_output=True,text=True)
        print(symbol, job.stdout, flush=True)
        if job.returncode == 0:
            with tmp.open('rb') as f:
                if f.read(4) == b'PAR1':
                    tmp.replace(dest)
        if job.stdout == '429':
            break
        sleep(.35)


if __name__ == '__main__':
    download(Path(sys.argv[1]))

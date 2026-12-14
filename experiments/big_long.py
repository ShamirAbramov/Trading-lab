"""Same as big_returns.py part A, buys only (short selling is hard for a private account in Tel Aviv)."""
import os
import runpy
import sys

os.environ["LONG_ONLY"] = "1"
sys.argv = [sys.argv[0]]
runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "big_returns.py"), run_name="__main__")

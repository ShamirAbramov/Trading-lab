"""Dry check of the paper_patterns runner on a past week (14-18.12.2026), writing to out/ only (never to lab/).
SANDBOX BRANCH ONLY, never merge."""
import os
import sys
from datetime import date

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, ".github", "scripts"))
sys.path.insert(0, ROOT)
os.makedirs("out", exist_ok=True)
import paper_patterns_run as P  # noqa: E402

P.PP.START = date(2026, 12, 14)
P.HB = os.path.abspath("out/harmonic.json")
P.OB = os.path.abspath("out/opening15.json")
P.main()

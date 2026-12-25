"""Backward-compatible standalone entry point for the offline replay."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tradinglab.opening_watch_replay import main  # noqa: E402

if __name__ == "__main__":
    main()

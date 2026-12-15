"""The AI "brain" of Trading-Lab (owner 14.12: deep AI upgrade). Built in stages, next to the live engine, never inside it.

Stage 1 (this package's first version):
- memory.py    long-term, point-in-time decision journal (every signal, review, trade, rejection, outcome, lesson,
               experiment), stored as small monthly JSONL files under lab/memory/. Outcomes are separate records with
               the time they became known, so a replay "as of" a past moment can never see the future.
- ingest.py    copies what the running system already writes (agents.json, tase.json, track_radar.json, opening.json)
               into the journal. Idempotent: running it twice adds nothing.
- quality.py   data-quality agent (rules, no AI): stale / missing / broken / spiking bars, cross-source price check,
               and a verdict ok / warn / block. Block = "do not decide on this data".
- evaluate.py  per-agent measurement on the journal: hit rate, profit contribution after cost, losses avoided,
               winners wrongly rejected, record per market state, stability over time, bootstrap confidence interval,
               calls and latency; and AI vs rules-only on the same signals.
- guard.py     keeps outside text (news, web pages, filings) as data: cleans it, caps it, and wraps it so the model
               is told it can never be an instruction.

Nothing here places, changes or blocks a trade. Rollback: delete lab/memory/ and lab/brain.json, or set
TRADINGLAB_BRAIN=off; the live engine does not import this package. Paper trading only.
"""
import os

VERSION = "brain-1"


def enabled() -> bool:
    return os.environ.get("TRADINGLAB_BRAIN", "on").lower() not in ("off", "0", "false", "no")

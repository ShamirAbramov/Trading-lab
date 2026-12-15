# Twenty-year timestamp audit

Run from this directory using the dependencies in README.md. This extends
the daily study in PR 9 without changing it. Save the JSON metadata and card
for the pinned revision of syncster-data/historical-market-data first.

    REV=eff0dac55d843b3b83caec819efa213021a3e3e5
    curl -fsSL "https://huggingface.co/api/datasets/syncster-data/historical-market-data/revision/$REV" -o /tmp/metadata.json
    curl -fsSL "https://huggingface.co/datasets/syncster-data/historical-market-data/raw/$REV/README.md" -o /tmp/card.md
    python3 minute_store.py /path/to/private-store /tmp/metadata.json /tmp/card.md --download
    python3 -m unittest discover -s . -v

Omit --download to inventory existing files only. Use a separate store per
snapshot. Existing raw files are reused, not verified against vendor checksums.
The source provides research data as-is. Do not redistribute files.
The DIA30 and NAS100 lists are static vendor groups with survivorship bias.
A file path identifies a ticker, not an enduring instrument.

The reference grid uses XNYS regular hours with early closes, 2006-12-15 to
2026-12-14 inclusive, 5,029 sessions, 1,953,570 minutes per continuously listed
symbol. It does not represent Tel Aviv, extended hours or listing lifetimes.
inventory/catalog.csv separates available names from local files. per_symbol
and per_year count unique aligned UTC minute starts, not verified OHLCV.
review_sessions.csv.gz lists dates between first and last observations
with gaps or duplicate minute starts. Pre/post observation windows are
unknown. Missing records may be halts or minutes without trades. Never fill
these gaps with prices or classify them all as vendor outages.

The reference build found 166 local files and 158,065,270 regular minute
observations, zero duplicate aligned timestamps and 6,879,410 unobserved
minute slots within first/last observed sessions. No symbol spans the grid
without holes. This is not a market completeness percentage.

minute_index.duckdb uses a manifest of explicit local paths, checking hashes
when indexing. Rebuild before using a legacy index. Indexing copies each file to temporary
storage, validates its SHA-256, symbol and timestamp uniqueness, and materializes
a transactionally frozen development snapshot. Allow extra disk space for
the snapshot, transaction log and largest input. Changes require an explicit
rebuild. Failed rebuilds preserve the last committed snapshot. Unlisted files
are excluded.
development_minutes includes extended hours and filters strictly before
2024 UTC. Timestamp auditing after that cutoff reads no prices for scoring.
Do not train on coverage metadata from the future. Reconcile historical
identifiers, corporate actions, eligibility and provider terms before use.

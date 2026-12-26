"""Watchdog: an independent check that the always-on system is actually alive.

Runs in its own GitHub workflow (watchdog.yml), NOT inside the live job, so it still works when the
live chain has died. It looks only at public outputs: the list of `live` workflow runs and the data
files published on gh-pages. It never trades and never writes state.

Findings have a severity:
  critical  the system is not running / not publishing (alert + GitHub issue + try to restart the chain)
  warning   something is degraded (stale scans, repeated job failures, data-source errors)
  info      configuration the owner should fix (e.g. no phone alert channel configured)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

from .core import calendar as cal

UTC = timezone.utc
ACTIVE = ("queued", "in_progress", "pending", "waiting", "requested")

# thresholds (minutes). The live loop publishes every ~7 min in session and every ~60 min off-hours.
SITE_MAX_AGE = {"open": 25, "other": 150}
DAY_SCAN_MAX_AGE = 20            # in session, a day scan runs every 5 minutes
SWING_SCAN_MAX_AGE = 510         # hourly off-hours; none during the 6.5h session (+ ~25 min after the bell)
WATCH_MAX_AGE = 12               # in session, the 1-minute price watch writes market_live.json


def _ts(s) -> Optional[datetime]:
    if not s:
        return None
    try:
        t = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except ValueError:
        return None
    return t if t.tzinfo else t.replace(tzinfo=UTC)


def _age_min(now: datetime, s) -> Optional[float]:
    t = _ts(s)
    return None if t is None else (now - t).total_seconds() / 60


def market_state(now: datetime) -> str:
    """'open' during the NYSE session (incl. 10 min after the bell), else 'other'."""
    et = now.astimezone(cal.ET)
    s = cal.session(et.date())
    return "open" if s and s[0] <= et <= s[1] + timedelta(minutes=10) else "other"


def minutes_since_open(now: datetime) -> Optional[float]:
    et = now.astimezone(cal.ET)
    s = cal.session(et.date())
    return (et - s[0]).total_seconds() / 60 if s and et >= s[0] else None


def assess(now: datetime, live_runs: Optional[List[dict]], site: Dict[str, Optional[dict]]) -> List[dict]:
    """live_runs: GitHub API workflow_runs of live.yml (None = API unavailable).
    site: parsed gh-pages data files by name (overview, settings, market_live, scans); missing -> None."""
    out: List[dict] = []

    def add(sev, code, msg):
        out.append(dict(severity=sev, code=code, message=msg))

    state = market_state(now)
    # 1. is the live chain running?
    if live_runs is None:
        add("warning", "runs_unknown", "Could not read the list of live runs from the GitHub API.")
    else:
        active = [r for r in live_runs if r.get("status") in ACTIVE]
        if not active:
            last = live_runs[0] if live_runs else {}
            add("critical", "chain_dead", "No live run is running or queued (the always-on chain stopped). "
                f"Last run: {last.get('conclusion') or last.get('status') or 'none'} at {last.get('updated_at') or '?'}.")
        else:
            running = [r for r in active if r.get("status") == "in_progress"]
            if running:
                age = _age_min(now, running[0].get("job_started_at") or running[0].get("run_started_at")
                               or running[0].get("created_at"))   # job start: a run can wait hours for a runner
                if age is not None and age > 365:
                    add("critical", "run_stuck", f"A live run has been in progress for {age:.0f} min (limit ~355).")
            else:
                age = _age_min(now, active[0].get("created_at"))
                if age is not None and age > 20:
                    add("warning", "run_queued", f"The live run has been queued for {age:.0f} min without starting.")
    # 2. is the app being published?
    ov = site.get("overview")
    if not ov:
        add("critical", "site_missing", "The published app has no overview.json (site not built or not reachable).")
        return out
    age = _age_min(now, ov.get("built"))
    lim = SITE_MAX_AGE[state]
    if age is None or age > lim:
        add("critical" if age is None or age > 2 * lim else "warning", "site_stale",
            f"The app was last published {('%.0f min' % age) if age is not None else 'never'} ago (limit {lim} min).")
    # 3. are the scans running and succeeding?
    health = ov.get("health") or {}
    for mode in ("swing", "day"):
        h = health.get(mode) or {}
        if (h.get("fails") or 0) >= 2:
            add("warning", f"{mode}_failing", f"The {mode} job failed {h['fails']} times in a row: {h.get('error')}")
        if h.get("stale"):
            add("warning", f"{mode}_stale_symbols", f"{len(h['stale'])} {mode} symbol(s) without fresh data: "
                f"{', '.join(h['stale'][:8])}")
        if (h.get("fetch_errors") or 0) >= 25:
            add("warning", f"{mode}_fetch_errors", f"{h['fetch_errors']} {mode} symbols failed to download in the last run.")
    sw = _age_min(now, (health.get("swing") or {}).get("last_ok"))
    if sw is None or sw > SWING_SCAN_MAX_AGE:
        add("warning", "swing_scan_stale", f"Last successful swing scan: {('%.0f min' % sw) if sw is not None else 'never'} ago.")
    # A fresh job heartbeat alone is not proof a usable swing scan was published.
    # An omitted key denotes an older direct caller; an explicitly missing file
    # from the independent publication check must degrade instead of looking green.
    if "scan_swing" in site:
        scan = site.get("scan_swing")
        if not isinstance(scan, dict) or not scan:
            add("warning", "swing_publication_missing", "The published swing scan is unavailable.")
        else:
            age = _age_min(now, scan.get("created"))
            if age is None or not 0 <= age <= SWING_SCAN_MAX_AGE:
                add("warning", "swing_publication_stale", "The published swing scan is not fresh.")
            else:
                requested, fetched = scan.get("universe"), scan.get("fetched")
                counts_valid = (type(requested) is int and type(fetched) is int
                                and 0 <= fetched <= requested and requested > 0)
                if counts_valid:
                    missing = requested - fetched
                    # Keep single missing tickers visible in scan metadata without
                    # creating a perpetual watchdog incident on a broad universe.
                    if missing >= 25 or missing / requested >= 0.05:
                        add("warning", "swing_publication_partial",
                            f"Partial swing scan: {fetched} fresh of {requested} requested.")
                elif scan.get("coverage_status") == "partial":
                    add("warning", "swing_publication_partial", "Partial swing scan: coverage counts unavailable.")
    mins = minutes_since_open(now)
    if state == "open" and mins is not None and mins > 15:
        dy = _age_min(now, (health.get("day") or {}).get("last_ok"))
        scan = site.get("scan_day") or {}
        market_age = _age_min(now, scan.get("market_as_of"))
        recent_core = market_age is not None and 0 <= market_age <= DAY_SCAN_MAX_AGE + lim
        if (dy is None or dy > DAY_SCAN_MAX_AGE) and not recent_core:
            add("critical", "day_scan_stale", f"Market is open but the last day scan was "
                f"{('%.0f min' % dy) if dy is not None else 'never'} ago (expected every 5 min).")
        # A paper heartbeat or a successful process is not proof a scan was actually published.
        if "scan_day" in site:
            data_age = _age_min(now, scan.get("market_as_of") or scan.get("created"))
            if data_age is None or not 0 <= data_age <= DAY_SCAN_MAX_AGE + lim:
                add("critical", "day_publication_stale", "The published day scan has no fresh market data.")
            elif scan.get("scan_status") == "partial":
                cov = scan.get("coverage") or {}
                add("warning", "day_publication_partial", f"Partial day scan: {cov.get('fresh', 0)} fresh "
                    f"of {cov.get('requested', 0)} requested, daily context for {cov.get('daily', 0)}.")
        lv = site.get("market_live")
        la = _age_min(now, (lv or {}).get("updated"))
        if la is None or la > WATCH_MAX_AGE + lim:          # the file is only as fresh as the last publish
            add("warning", "watch_stale", "The 1-minute price watch has not published fresh prices.")
    # 4. configuration the owner must fix
    st = site.get("settings") or {}
    if st and not ((st.get("alerts") or {}).get("channels")):
        add("info", "no_alert_channel", "No phone alert channel is configured (add the NTFY_TOPIC secret).")
    if ov.get("kill_switch"):
        add("info", "kill_switch_on", "The kill switch is ON (no new paper trades).")
    return out


def worst(findings: List[dict]) -> str:
    order = {"critical": 3, "warning": 2, "info": 1}
    return max((f["severity"] for f in findings), key=lambda s: order[s], default="ok")


def _codes(findings: List[dict], sev=("critical", "warning")) -> List[str]:
    return sorted(f["code"] for f in findings if f["severity"] in sev)


def issue_action(open_issue_body: Optional[str], findings: List[dict]) -> str:
    """What to do with the GitHub issue (one issue per incident, few notifications):
    open    problem and no open issue (GitHub notifies the owner; the phone alert goes out once)
    comment a NEW critical problem appeared while the issue is open (notifies again)
    update  same incident: silently refresh the issue text
    close   healthy again
    none    healthy, nothing open"""
    bad = _codes(findings)
    if not bad:
        return "close" if open_issue_body is not None else "none"
    if open_issue_body is None:
        return "open"
    prev = set()
    for line in open_issue_body.splitlines():
        if line.startswith("<!-- codes:"):
            prev = {c for c in line[len("<!-- codes:"):].replace("-->", "").strip().split(",") if c}
    new_crit = set(_codes(findings, ("critical",))) - prev
    return "comment" if new_crit else "update"


def report_md(now: datetime, findings: List[dict]) -> str:
    lines = [f"<!-- codes:{','.join(_codes(findings))} -->",
             f"Watchdog check at {now.strftime('%Y-%m-%d %H:%M UTC')} (market: {market_state(now)})", ""]
    for f in findings:
        lines.append(f"- **{f['severity']}** `{f['code']}`: {f['message']}")
    if not findings:
        lines.append("- all checks passed")
    lines += ["", "This issue is opened and closed automatically by `.github/workflows/watchdog.yml`. "
                  "Paper trading only: no real money is involved."]
    return "\n".join(lines)


def _load(dirpath: str, name: str):
    p = os.path.join(dirpath, f"{name}.json")
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Trading Lab watchdog (read-only health check)")
    ap.add_argument("--site", required=True, help="folder with the published data/*.json files")
    ap.add_argument("--runs", help="JSON file with the GitHub API response for live.yml runs")
    ap.add_argument("--out", help="write findings JSON here")
    ap.add_argument("--now", help="ISO time (tests)")
    ap.add_argument("--issue", help="JSON file with the open watchdog issue ({} or absent = none open)")
    a = ap.parse_args(argv)
    now = _ts(a.now) if a.now else datetime.now(UTC)
    runs = None
    if a.runs:
        try:
            with open(a.runs, encoding="utf-8") as f:
                runs = json.load(f).get("workflow_runs")
        except (OSError, ValueError, AttributeError):
            runs = None
    site = {k: _load(a.site, k) for k in ("overview", "settings", "market_live", "scan_day", "scan_swing")}
    fs = assess(now, runs, site)
    issue = None
    if a.issue:
        try:
            with open(a.issue, encoding="utf-8") as f:
                issue = (json.load(f) or {}).get("body")
        except (OSError, ValueError, AttributeError):
            issue = None
    act = issue_action(issue, fs)
    res = dict(checked=now.isoformat(), market=market_state(now), level=worst(fs), findings=fs,
               restart=any(f["code"] == "chain_dead" for f in fs), issue_action=act, report=report_md(now, fs))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "report"}, ensure_ascii=False))
    if act in ("open", "comment"):              # phone alert once per incident (and on a new critical)
        send_alert(res)
    return 0


def send_alert(res: dict) -> bool:
    """Phone alert (ntfy / Telegram from the environment). Critical bypasses quiet hours."""
    try:
        from .alerts import hub_from_config
        hub = hub_from_config({"alerts": {"quiet_hours": [23, 7]}}, os.path.join("/tmp", "watchdog_alerts.log"))
        bad = [f for f in res["findings"] if f["severity"] in ("critical", "warning")]
        body = "\n".join(f"• {f['message']}" for f in bad[:5]) or "-"
        return hub.notify("halt" if res["level"] == "critical" else "data_warning",
                          "Trading Lab — שומר המערכת" + (" (תקלה)" if res["level"] == "critical" else " (אזהרה)"),
                          body, key=f"wd-{res['checked']}")
    except Exception as e:  # the watchdog must never crash on its own alerting
        print(f"alert failed: {type(e).__name__}: {e}")
        return False


if __name__ == "__main__":
    sys.exit(main())

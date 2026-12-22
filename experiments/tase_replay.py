"""Replay one Tel Aviv day as if the live step had worked (owner 22.12: "תבדוק מה הפסדנו היום במסחר של תל אביב ...
נתח את כל היום"). Uses main's code and main's tase.json plan, today's real Yahoo 5-minute bars, and the robot's
own sizing and exits (live_rows: entry at the 10:00 open, target = the New York price, stop, early exits, the daily
target stop). The 09:55 pre-open bar is ignored (the 22.12 fix). Read-only: writes nothing back.
Usage: tase_replay.py [YYYY-MM-DD]"""
import json, os, subprocess, sys
subprocess.run(["git", "fetch", "-q", "origin", "main"], check=True)
subprocess.run(["git", "checkout", "-q", "FETCH_HEAD", "--", "tradinglab", "lab/tase.json", "lab/robot.json"], check=True)
sys.path.insert(0, os.getcwd())
from datetime import datetime, timezone
from tradinglab import tase, manager
from tradinglab.robot import Robot
from tradinglab.data.providers import YahooProvider
day = sys.argv[1] if len(sys.argv) > 1 else datetime.now(timezone.utc).date().isoformat()
tase.PREOPEN_FIX_SINCE = day
doc = json.load(open("lab/tase.json"))
dd = doc["days"][day]
bot = Robot("lab", "lab/KILL_SWITCH")
eq = bot.equity({}, 3.6)
tgt = bot.day_target(day)
budget = eq  # the morning reserve held the whole free cash (TASE_FRACTION 1.0)
live = tase.live_rows(YahooProvider(), day, dd["plan"], budget, eq / 3, manager.multiplier("lab", "tase"),
                      equity=eq, target_ils=tgt)
print("REPLAY_JSON " + json.dumps(dict(day=day, equity=round(eq, 2), target_ils=tgt,
      planned=[(p["symbol"], p.get("skip"), p.get("expected_gap_pct")) for p in dd["plan"]],
      recorded_trades=dd.get("trades"), live=live), ensure_ascii=False, default=str), flush=True)

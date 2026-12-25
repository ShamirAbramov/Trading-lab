"""Tel Aviv late entry (owner 24.12 "תל אביב תסחר"), replayed on the last ~58 sessions of Yahoo 5-minute bars with the
robot's OWN code: tase.plan() for the morning plan (New York close x ratio x USD/ILS, turnover filter), live_rows() for
the gap test at the 10:00 open, the 2-a-day pick, stop, New York price target, VWAP exit and day stop/target.
Fills compared, same picks each day:
  open    the 10:00 open (what the robot used before 24.12; not tradeable with a feed 17 minutes late)
  late17  decision 10:17:45, fill = first 5-minute bar from then on (what runs from 25.12)
  late25  decision 10:25, late40 decision 10:40 (the latest the window allows)
Cost 0.2% per trade. Universes: 'robot' = the robot's 14 pairs (tase.PAIRS); 'dual' = the 18 dual listings that
experiments/ta_dual.py found from lab/tase_universe.json on 24.12 by ratio stability (no hand-picked names).
Limits: 58 sessions only (Yahoo keeps 60 days of 5-minute bars); the plan's 'negative own record' skip is not
replayed; Yahoo prints, not the order book; sizes from a flat ₪20,000 account."""
import json, sys
from datetime import date, datetime, time as dtime, timedelta, timezone
from zoneinfo import ZoneInfo
sys.path.insert(0, ".")
from tradinglab import tase
from tradinglab.data.providers import YahooProvider

IL = ZoneInfo("Asia/Jerusalem")
DUAL18 = "ALLT AUDC CAMT CGEN ELLO ENLT ESLT FORTY GILT ICL KEN KMDA NICE NVMI OPK ORA TEVA TSEM".split()
yp = YahooProvider()
CACHE_D, CACHE_I = {}, {}


def d_all(sym):
    if sym not in CACHE_D:
        try:
            CACHE_D[sym] = yp.daily(sym, date(2025, 9, 1), date.today() + timedelta(days=1)).bars
        except Exception as e:
            print("daily fail", sym, e, flush=True)
            CACHE_D[sym] = []
    return CACHE_D[sym]


def i_all(sym):
    if sym not in CACHE_I:
        try:
            CACHE_I[sym] = yp.intraday(sym, "5m", 59).bars
        except Exception as e:
            print("intraday fail", sym, e, flush=True)
            CACHE_I[sym] = []
    return CACHE_I[sym]


class Hist:
    """The provider as the robot saw it on `day`: daily bars before that day, 5-minute bars of that day only."""
    def __init__(self, day):
        self.day = day

    def daily(self, sym, start, end):
        return type("S", (), {"bars": [b for b in d_all(sym) if start <= b.time.date() < self.day]})()

    def intraday(self, sym, interval="5m", days=2):
        return type("S", (), {"bars": [b for b in i_all(sym) if b.time.astimezone(IL).date() == self.day]})()


def main(universe):
    if universe == "dual":
        tase.PAIRS = {s: s + ".TA" for s in DUAL18}
    syms = list(tase.PAIRS.values())
    days = sorted({b.time.astimezone(IL).date() for b in i_all(syms[0]) if b.time.astimezone(IL).hour >= 10})
    for s in syms[1:]:
        i_all(s)
    out = {k: [] for k in ("open", "late17", "late25", "late40")}
    eq = 20000.0
    for day in days:
        if day.weekday() > 4 or day >= date.today():
            continue
        h = Hist(day)
        now = datetime.combine(day, dtime(7, 30), tzinfo=timezone.utc)
        fxb = h.daily("ILS=X", day - timedelta(days=10), day).bars
        if not fxb:
            continue
        try:
            plan = tase.plan(h, now, fxb[-1].close)
        except Exception as e:
            print("plan fail", day, e, flush=True)
            continue
        ds = day.isoformat()
        base = tase.live_rows(h, ds, plan, eq, eq / 3, 1.0, equity=eq, max_entries=2)
        if not base:
            continue
        fixed = {s: r["size_ils"] for s, r in base.items()}
        for k, r in base.items():
            out["open"].append(dict(day=ds, sym=k, ret=r["ret_pct"] - tase.COST, size=r["size_ils"]))
        for name, hm in (("late17", (10, 17, 45)), ("late25", (10, 25, 0)), ("late40", (10, 40, 0))):
            at = datetime.combine(day, dtime(*hm), tzinfo=IL).astimezone(timezone.utc).isoformat()
            rows = tase.live_rows(h, ds, plan, eq, eq / 3, 1.0, equity=eq, fixed_sizes=fixed,
                                  entries={s: at for s in fixed})
            for k, r in rows.items():
                if r.get("entry_pending"):
                    continue
                out[name].append(dict(day=ds, sym=k, ret=r["ret_pct"] - tase.COST, size=r["size_ils"],
                                      fill_vs_open=round(100 * (r["entry"] / r["open"] - 1) * (1 if r["side"] == "קנייה" else -1), 3)))
    res = dict(universe=universe, sessions=len(days))
    for k, v in out.items():
        n = len(v)
        pnl = sum(x["size"] * x["ret"] / 100 for x in v)
        res[k] = dict(n=n, mean_pct=round(sum(x["ret"] for x in v) / n, 3) if n else None,
                      win=round(100 * sum(x["ret"] > 0 for x in v) / n, 1) if n else None, pnl_ils=round(pnl, 0),
                      fill_cost_pct=round(sum(x.get("fill_vs_open", 0) for x in v) / n, 3) if n and k != "open" else 0.0)
        half = [x for x in v if x["day"] < days[len(days) // 2].isoformat()], [x for x in v if x["day"] >= days[len(days) // 2].isoformat()]
        res[k]["halves_pct"] = [round(sum(x["ret"] for x in hh) / len(hh), 3) if hh else None for hh in half]
    print("MP_JSON", json.dumps(res, ensure_ascii=False), flush=True)
    for x in out["late17"][-12:]:
        print("MP_JSON", json.dumps(dict(universe=universe, **x), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    for u in (sys.argv[1:] or ["robot", "dual"]):
        main(u)

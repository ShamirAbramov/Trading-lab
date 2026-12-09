"""Why does the robot earn far less than the +₪23k replay? Sizing. The replay books every confirmed breakout at a
full ₪500 risk; the robot's position is capped at 1/3 of a ₪20,000 account, and with tight stops (~1-2%) a ₪500
risk would need a ₪25-50k position. This replays the same confirmed (ANY rule) trades with a CASH SIMULATION:
₪20,000 account, risk 2.5% of equity, per-position cap = CAP x equity, cash shared by open positions (intraday),
compounding, for CAP = 1/3 (live), 1/2, 1 (whole account), 2 and 4 (2x / 4x intraday buying power = margin)."""
import os
import sys
from statistics import mean

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import radar_dayon as rd  # noqa: E402

FX = 3.3


def sim(trades, cap_mult, start=20000.0):
    eq = start
    by = {}
    for t in trades:
        by.setdefault(t["day"], []).append(t)
    risk_used, pnl_days = [], []
    for d in sorted(by):
        day0 = eq
        opens = []                      # (close_time, position_ils)
        for t in sorted(by[d], key=lambda x: x["t"]):
            R, t_close = t["res"]["T2"]
            opens = [o for o in opens if o[0] > t["t"]]
            buying_power = eq * max(1.0, cap_mult if cap_mult > 1 else 1.0)
            free = buying_power - sum(p for _, p in opens)
            rp = (t["entry"] - t["stop"]) / t["entry"]
            if rp <= 0:
                continue
            want = eq * 0.025 / rp
            pos = min(want, eq * cap_mult, free)
            if pos < want * 0.5 and pos < eq * cap_mult * 0.5:
                continue
            risk = pos * rp
            risk_used.append(risk)
            eq += R * risk
            opens.append((t_close, pos))
        pnl_days.append(eq - day0)
    return eq, risk_used, pnl_days


def main():
    trades = rd.collect()
    flags = rd.any_rule_flags(trades)
    conf = [t for t in trades if flags[id(t)]]
    rps = sorted(100 * (t["entry"] - t["stop"]) / t["entry"] for t in conf)
    print(f"confirmed trades {len(conf)} | stop distance median {rps[len(rps)//2]:.2f}% "
          f"p25 {rps[len(rps)//4]:.2f}% p75 {rps[3*len(rps)//4]:.2f}%")
    print(f"position needed for ₪500 risk at the median stop: ₪{500 / (rps[len(rps)//2] / 100):,.0f}")
    days = len({t['day'] for t in trades})
    for cap in (1 / 3, 0.5, 1.0, 2.0, 4.0):
        eq, ru, pd = sim(conf, cap)
        print(f"RESULT cap {cap:4.2f}x equity: end ₪{eq:,.0f} ({100*(eq/20000-1):+.1f}% in {days} sessions) | "
              f"avg risk/trade ₪{mean(ru):,.0f} | trades {len(ru)} | worst day ₪{min(pd):,.0f} best ₪{max(pd):,.0f}")


if __name__ == "__main__":
    main()

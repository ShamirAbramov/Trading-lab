"""Backtest outputs: summary.json, trades.csv, equity.csv, report.html (Hebrew, RTL, mobile, no deps)."""
from __future__ import annotations

import csv
import html
import json
import os
import re
from datetime import datetime
from typing import List, Optional

from ..engine.engine import EXIT_HE
from ..engine.risk import REASONS_HE
from ..strategies import STRATEGIES

CSS = """:root{--bg:#0b1020;--panel:#121a2e;--line:#22304d;--tx:#e5e7eb;--mut:#94a3b8;--pos:#4ade80;--neg:#f87171;--acc:#60a5fa}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--tx);font:14px/1.5 system-ui,-apple-system,"Segoe UI",Arial,sans-serif}
.wrap{max-width:1100px;margin:auto;padding:14px}h1{font-size:20px;margin:4px 0}h2{font-size:15px;margin:22px 0 8px;color:var(--mut)}
.sub{color:var(--mut);font-size:12px}.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:8px;margin-top:12px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:10px}.k{color:var(--mut);font-size:12px}
.v{font-size:18px;font-weight:650;direction:ltr;text-align:right}.pos{color:var(--pos)}.neg{color:var(--neg)}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:8px;overflow:auto}
svg.chart{width:100%;height:220px;display:block;direction:ltr}.ax{fill:var(--mut);font-size:11px}
.banner{padding:10px 12px;border-radius:10px;margin:10px 0;font-weight:600}.synth{background:#4a1d1d;border:1px solid #b91c1c;color:#fecaca}
.warn{background:#3b2a0a;border:1px solid #a16207;color:#fde68a}.ok{background:#0f2e1d;border:1px solid #15803d;color:#bbf7d0}
table{width:100%;border-collapse:collapse;font-size:12.5px}th,td{padding:6px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th{color:var(--mut);font-weight:600}.badge{display:inline-block;padding:1px 8px;border-radius:99px;font-size:11px;border:1px solid var(--line)}
.legend span{margin-left:14px;font-size:12px}.note{color:var(--mut);font-size:12px;margin-top:18px}"""


def _down(seq, n=1000):
    if len(seq) <= n:
        return list(seq)
    step = len(seq) / n
    return [seq[int(i * step)] for i in range(n)] + [seq[-1]]


def svg_lines(series: List[tuple], h=220, base=None, w=900):
    """series: [(values, color, fill?)]"""
    vals = [v for s in series for v in s[0]]
    if not vals:
        return ""
    lo, hi = min(vals), max(vals)
    if base is not None:
        lo, hi = min(lo, base), max(hi, base)
    if hi == lo:
        hi = lo + 1
    pad = 8
    X = lambda i, n: pad + (w - 2 * pad) * (i / max(1, n - 1))  # noqa: E731
    Y = lambda v: pad + (h - 2 * pad) * (1 - (v - lo) / (hi - lo))  # noqa: E731
    out = [f'<svg class="chart" viewBox="0 0 {w} {h}" preserveAspectRatio="none">']
    if base is not None:
        out.append(f'<line x1="{pad}" x2="{w - pad}" y1="{Y(base):.1f}" y2="{Y(base):.1f}" stroke="#334155" stroke-dasharray="4 4"/>')
    for vals_, color, fill in series:
        n = len(vals_)
        d = " ".join(f"{'M' if i == 0 else 'L'}{X(i, n):.1f},{Y(v):.1f}" for i, v in enumerate(vals_))
        if fill:
            yb = Y(base if base is not None else lo)
            out.append(f'<path d="{d} L{X(n - 1, n):.1f},{yb:.1f} L{X(0, n):.1f},{yb:.1f} Z" fill="{fill}"/>')
        out.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="1.6" vector-effect="non-scaling-stroke"/>')
    out.append(f'<text x="{w - pad}" y="14" class="ax" text-anchor="end">{hi:,.0f}</text>')
    out.append(f'<text x="{w - pad}" y="{h - 4}" class="ax" text-anchor="end">{lo:,.0f}</text></svg>')
    return "".join(out)


def ils(v):
    return "—" if v is None else f"{'-' if v < 0 else ''}₪{abs(v):,.0f}"


def fmt(v, suf=""):
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:,.2f}{suf}"
    return f"{v}{suf}"


def synthetic_banner(synthetic: bool) -> str:
    if not synthetic:
        return ""
    return ('<div class="banner synth">⚠️ נתונים סינתטיים (הליכה אקראית) — זה אינו נתון שוק אמיתי. '
            'התוצאות כאן בודקות שהמערכת עובדת, לא אם אסטרטגיה רווחית.</div>')


def evidence_banner(ev: dict) -> str:
    g = ev.get("grade")
    cls = "ok" if g == "positive" else "warn"
    txt = ev.get("grade_he", "")
    if ev.get("n"):
        txt += f" · {ev['n']} עסקאות · תוחלת {fmt(ev.get('mean_r'))}R · רווח סמך 90%: [{fmt(ev.get('ci_low'))}, {fmt(ev.get('ci_high'))}]"
    return f'<div class="banner {cls}">{html.escape(txt)}</div>'


_EXPLICIT_EVENT_TIME = re.compile(r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d{1,9})?(?:Z|[+-]\d{2}:\d{2})$")


def event_time_html(value) -> str:
    """Display the captured provider/detection value only; entry/exit times are not substitutes."""
    if not isinstance(value, str) or not _EXPLICIT_EVENT_TIME.fullmatch(value):
        return "לא נרשם"
    try:
        t = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return "לא נרשם"
    if t.utcoffset() is None or (not value.endswith("Z") and (int(value[-5:-3]) > 23 or int(value[-2:]) > 59)):
        return "לא נרשם"
    return f'<time dir="ltr" datetime="{html.escape(value.replace(" ", "T"), quote=True)}">{html.escape(value.replace("T", " "))}</time>'


def render_html(res: dict, s: dict, mc: Optional[dict] = None, title: str = "דוח בדיקה היסטורית") -> str:
    e = html.escape
    eq = [v for _, v, *_ in res["equity"]]
    daily = list(res["daily_equity"].values())
    start = res["start_ils"]
    peak, dd = start, []
    for v in daily:
        peak = max(peak, v)
        dd.append(v - peak)
    bm = s.get("benchmark")
    tone = "pos" if s["net_pnl_ils"] > 0 else "neg" if s["net_pnl_ils"] < 0 else ""
    cards = [
        ("רווח/הפסד נטו", ils(s["net_pnl_ils"]), tone), ("תשואה", fmt(s["return_pct"], "%"), tone),
        ("תשואה שנתית", fmt(s["cagr_pct"], "%"), ""),
        ("מדד ייחוס " + (bm["symbol"] if bm else ""), fmt(bm["return_ils_pct"], "%") if bm else "—", ""),
        ("עסקאות", fmt(s["trades"]), ""), ("אחוז הצלחה", fmt(s["win_rate_pct"], "%"), ""),
        ("Profit Factor", fmt(s["profit_factor"]), ""), ("תוחלת (R)", fmt(s["evidence"].get("mean_r")), ""),
        ("ירידה מקס'", f"{ils(s['max_drawdown_ils'])} ({fmt(s['max_drawdown_pct'], '%')})", "neg" if s["max_drawdown_ils"] else ""),
        ("Sharpe", fmt(s["sharpe"]), ""), ("עמלות ($)", fmt(s["fees_usd"]), ""),
        ("עלות המרת מט\"ח ($)", fmt(s["fx_costs_usd"]), ""),
    ]
    cards_html = "".join(f'<div class="card"><div class="k">{e(k)}</div><div class="v {c}">{e(str(v))}</div></div>'
                         for k, v, c in cards)
    strat_rows = "".join(
        f"<tr><td>{e(STRATEGIES[n].title_he if n in STRATEGIES else n)}</td><td>{r['trades']}</td>"
        f"<td class='{'pos' if r['net_pnl_ils'] > 0 else 'neg'}'>{ils(r['net_pnl_ils'])}</td><td>{r['win_rate_pct']}%</td>"
        f"<td>{fmt(r['evidence']['mean_r'])}</td><td>[{fmt(r['evidence']['ci_low'])}, {fmt(r['evidence']['ci_high'])}]</td>"
        f"<td><span class='badge'>{e(r['evidence']['grade_he'])}</span></td></tr>"
        for n, r in s["by_strategy"].items())
    trade_rows = "".join(
        f"<tr><td>{e(t['symbol'])}</td><td>{event_time_html(t.get('quote_at'))}</td>"
        f"<td>{event_time_html(t.get('observed_at'))}</td><td>{e(t['entry_time'][:16].replace('T', ' '))}</td>"
        f"<td>{e(t['exit_time'][:16].replace('T', ' '))}</td><td>{t['qty']:g}</td><td>{t['entry']:,.2f}</td>"
        f"<td>{t['exit']:,.2f}</td><td class='{'pos' if t['pnl_ils'] > 0 else 'neg'}'>{ils(t['pnl_ils'])}</td>"
        f"<td>{fmt(t['r_multiple'])}</td><td>{e(EXIT_HE.get(t['reason'], t['reason']))}</td>"
        f"<td>{e(STRATEGIES[t['strategy']].title_he if t['strategy'] in STRATEGIES else t['strategy'])}</td></tr>"
        for t in reversed(res["trades"][-300:]))
    rej = " · ".join(f"{e(REASONS_HE.get(k, k))}: {v}" for k, v in sorted(s["rejections"].items(), key=lambda x: -x[1])) or "—"
    exits = " · ".join(f"{e(EXIT_HE.get(k, k))}: {v}" for k, v in s["exit_reasons"].items()) or "—"
    mc_html = ""
    if mc and mc.get("runs"):
        mc_html = (f"<h2>מונטה קרלו ({mc['runs']:,} סימולציות של סדר העסקאות)</h2><div class='grid'>"
                   f"<div class='card'><div class='k'>תשואה — 5% גרוע</div><div class='v'>{mc['return_p5']}%</div></div>"
                   f"<div class='card'><div class='k'>תשואה — חציון</div><div class='v'>{mc['return_p50']}%</div></div>"
                   f"<div class='card'><div class='k'>תשואה — 5% טוב</div><div class='v'>{mc['return_p95']}%</div></div>"
                   f"<div class='card'><div class='k'>הסתברות להפסד</div><div class='v'>{mc['prob_loss_pct']}%</div></div>"
                   f"<div class='card'><div class='k'>ירידה מקס' (95%)</div><div class='v'>{mc['maxdd_p95']}%</div></div>"
                   f"<div class='card'><div class='k'>סיכוי לירידה מעל {mc['dd_threshold_pct']}%</div><div class='v'>{mc['prob_dd_over_pct']}%</div></div></div>")
    cfg = res["config"]
    meta = (f"מצב: {'מסחר יומי' if res['mode'] == 'day' else 'סווינג'} · חשבון {'מזומן (T+' + str(cfg['t_plus']) + ')' if cfg['account'] == 'cash' else 'מרג׳ין'}"
            f" · עמלות: {e(cfg['costs']['commission_name'])} · מרווח {fmt(cfg['costs']['half_spread_bps']) if cfg['costs']['half_spread_bps'] is not None else 'לפי נזילות'}bps"
            f" · החלקה {cfg['costs']['slippage_bps']}bps · המרה {cfg['costs']['fx_spread_bps']}bps · שער: {e(cfg['fx_source'])}"
            f" · סיכון לעסקה {100 * cfg['risk']['risk_per_trade_pct']:.2f}% · מקור נתונים: {e(', '.join(res['sources']))}")
    eq_d = _down(daily)
    return f"""<!doctype html><html lang="he" dir="rtl"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{e(title)}</title><style>{CSS}</style></head>
<body><div class="wrap"><h1>{e(title)} — סימולציה בלבד (Simulated)</h1>
<div class="sub">{e((res['start'] or '')[:10])} → {e((res['end'] or '')[:10])} · {len(res['symbols'])} מניות · {s['trading_days']} ימי מסחר</div>
<div class="sub">{meta}</div>
{synthetic_banner(res.get('synthetic'))}{evidence_banner(s['evidence'])}
{'<div class="banner warn">המסחר נעצר במהלך הבדיקה בגלל חריגה מתקרת הירידה המקסימלית.</div>' if s['halted'] else ''}
<div class="grid">{cards_html}</div>
<h2>עקומת הון (₪)</h2><div class="panel">{svg_lines([(eq_d, '#4ade80', 'rgba(74,222,128,.08)')], base=start)}</div>
<h2>ירידה מהשיא (₪)</h2><div class="panel">{svg_lines([(_down(dd), '#f87171', 'rgba(248,113,113,.12)')], base=0)}</div>
<h2>לפי אסטרטגיה</h2><div class="panel"><table><thead><tr><th>אסטרטגיה</th><th>עסקאות</th><th>רווח</th><th>הצלחה</th><th>תוחלת R</th><th>רווח סמך 90%</th><th>ראיה</th></tr></thead><tbody>{strat_rows or '<tr><td colspan=7>אין עסקאות</td></tr>'}</tbody></table></div>
{mc_html}
<h2>סיבות יציאה</h2><div class="sub">{exits}</div>
<h2>כניסות שנחסמו על ידי מערכת הסיכונים</h2><div class="sub">{rej}</div>
<h2>עסקאות מדומות אחרונות</h2>
<div class="sub">מועדי הציטוט והזיהוי מוצגים רק אם נרשמו במקור; הם אינם מועדי הכניסה והיציאה בסימולציה.</div>
<div class="panel"><table><thead><tr><th>מניה</th><th>זמן ציטוט (Quote Time)</th><th>זמן זיהוי (Detection Time)</th><th>כניסה מדומה</th><th>יציאה מדומה</th><th>כמות</th><th>מחיר כניסה</th><th>מחיר יציאה</th><th>רווח</th><th>R</th><th>סיבה</th><th>אסטרטגיה</th></tr></thead>
<tbody>{trade_rows or '<tr><td colspan=12>אין עסקאות</td></tr>'}</tbody></table></div>
<div class="note">ההנחות: כניסה בפתיחת הנר הבא אחרי האיתות, סטופ לפני יעד בנר דו-משמעי, מרווח והחלקה בכל פקודת שוק, עמלות ועמלות רגולטוריות, המרת מט"ח וסליקה T+1.
תוצאות עבר אינן מבטיחות תוצאות עתידיות. רשימת מניות של היום יוצרת הטיית שרידות (survivorship bias) כלפי מעלה.
נוצר {datetime.now().strftime('%Y-%m-%d %H:%M')} · Trading Lab 0.4</div></div></body></html>"""


def write_outputs(res: dict, s: dict, out_dir: str, mc: Optional[dict] = None, title: str = "דוח בדיקה היסטורית") -> dict:
    os.makedirs(out_dir, exist_ok=True)
    p = {k: os.path.join(out_dir, f) for k, f in (("summary", "summary.json"), ("trades", "trades.csv"),
                                                  ("equity", "equity.csv"), ("html", "report.html"))}
    with open(p["summary"], "w", encoding="utf-8") as f:
        json.dump(dict(stats=s, montecarlo=mc, config=res["config"], strategies=res["strategies"],
                       symbols=res["symbols"], synthetic=res["synthetic"], sources=res["sources"],
                       start=res["start"], end=res["end"]), f, ensure_ascii=False, indent=1)
    cols = ["symbol", "strategy", "tag", "entry_time", "exit_time", "qty", "entry", "exit", "stop", "target",
            "pnl_usd", "pnl_ils", "fees_usd", "r_multiple", "ret_pct", "bars_held", "reason", "mfe_pct", "mae_pct"]
    with open(p["trades"], "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(res["trades"])
    with open(p["equity"], "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["date", "equity_ils"])
        w.writerows(res["daily_equity"].items())
    with open(p["html"], "w", encoding="utf-8") as f:
        f.write(render_html(res, s, mc, title))
    return p

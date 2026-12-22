"""Pure simulated-book checks. Never submit orders or rewrite ledgers."""
from collections import defaultdict
from datetime import datetime, timezone
from hashlib import sha256
from math import isfinite


def proof_set(db, mode, minimum):
    """Keep only dated, positive out-of-sample results for the matching market mode."""
    try:
        if db["synthetic"] is not False or db["mode"] != mode:
            return {}
        stamp = datetime.fromisoformat(db["published_at"])
        start, end = map(datetime.fromisoformat, db["period"])
        if any(t.tzinfo is None for t in (stamp, start, end)) or not start <= end <= stamp:
            return {}
        result = {}
        for name, record in db["strategies"].items():
            ev = record["evidence"]
            if ev.get("grade") != "positive":
                continue
            if (type(ev["n"]) is int and ev["n"] >= minimum and
                    all(type(ev[k]) in (float, int) and isfinite(ev[k]) and ev[k] > 0
                        for k in ("mean_r", "ci_low_adj"))):
                result[name] = stamp
        return result
    except (KeyError, ValueError, TypeError, AttributeError, OverflowError):
        return {}


def eligible(engine, name, when):
    rules = getattr(engine, "proof_rules", None)
    return rules is None or (name in rules and when.tzinfo is not None and rules[name] < when)


def tie_key(t, symbol, name):
    # Rotate equal scores without consuming RNG state or preferring early tickers.
    stamp = t.astimezone(timezone.utc) if t.tzinfo else t
    return sha256(f"{stamp.isoformat()}|{symbol}|{name}".encode()).digest()


def attribution(pf, start_ils, day):
    rate = pf.fx.rate(day)
    initial = start_ils / pf.start_rate
    net = pf.equity_usd() - (initial - pf.fx_costs_usd)
    return dict(trading_net_usd=round(net, 2),
                before_fees_ils=round((net + pf.fees_usd) * rate, 2),
                fees_ils=round(-pf.fees_usd * rate, 2),
                conversion_ils=round(-pf.fx_costs_usd * rate, 2),
                currency_ils=round(initial * (rate - pf.start_rate), 2),
                total_ils=round(pf.equity_usd() * rate - start_ils, 2))


def payoff(rows):
    values = [r["pnl_ils"] for r in rows]
    wins = [x for x in values if x > 0]
    losses = [-x for x in values if x < 0]
    w = sum(wins) / len(wins) if wins else None
    loss = sum(losses) / len(losses) if losses else None
    return dict(n=len(values), wins=len(wins), net_ils=round(sum(values), 2),
                avg_win_ils=round(w, 2) if wins else None,
                avg_loss_ils=round(loss, 2) if losses else None,
                breakeven_nonflat_pct=round(100 * loss / (loss + w), 2) if wins and losses else None)


def concentration(rows, et):
    groups = defaultdict(list)
    for row in rows:
        t = datetime.fromisoformat(row["entry_time"])
        minute = t.astimezone(et).strftime("%H:%M") if t.tzinfo else "unknown"
        groups[row["strategy"], minute].append(row)
    return [dict(strategy=k, entry_et=m, **payoff(v)) for (k, m), v in sorted(groups.items())]


def reconciled(rows, days, exit_price, outcomes):
    """Return a reporting copy. Match only unique records with equal booked economics."""
    def key(day, r, price):
        return day, r.get("symbol"), price, r.get("size_ils"), r.get("pnl_ils")

    source = defaultdict(list)
    booked = defaultdict(int)
    for row in rows:
        if row.get("market") == "תל אביב":
            booked[key(row["day"], row, row.get("entry"))] += 1
    for day, data in days.items():
        for r in data.get("trades") or []:
            source[key(day, r, r.get("open"))].append(r)
    view = []
    for row in rows:
        item = row.copy()
        view.append(item)
        if row.get("market") != "תל אביב" or row.get("exit_reason"):
            continue
        k = key(row["day"], row, row.get("entry"))
        item["audit"] = "unmatched"
        if None in k or booked[k] != 1 or len(source[k]) != 1:
            continue
        src = source[k][0]
        if (src.get("side") not in ("קנייה", "שורט") or not src.get("exit")
                or src.get("ret_pct") is None or not src.get("close")):
            continue
        why, price = exit_price(src)
        item.update(exit_reason=why, exit=price, outcome=outcomes.get(why, "time"),
                    side=src["side"], audit="source_reconciled",
                    price_basis="close" if why == "close" else "implied")
    return view


def paired_ai(signals, reviews):
    """Equal notional per opportunity, abstention earns zero. Only unique pre-entry decisions."""
    def instant(s):
        t = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if not t.tzinfo:
            raise ValueError("timezone required")
        return t.astimezone(timezone.utc)

    def key(row):
        return row["symbol"], instant(row["signal_time"])

    pool, decisions = defaultdict(list), defaultdict(list)
    skipped = 0
    for r in reviews.values():
        if r.get("market") == "us" and r.get("side") == "long":
            try:
                decisions[key(r)].append(r)
            except (KeyError, AttributeError, ValueError):
                continue
    for s in signals:
        if s.get("status") == "closed":
            try:
                pool[key(s)].append(s)
            except (KeyError, AttributeError, ValueError):
                skipped += 1
    pairs = []
    for k, group in pool.items():
        if len(group) != 1 or len(decisions[k]) != 1:
            skipped += len(group)
            continue
        s, r = group[0], decisions[k][0]
        try:
            ret = s["ret_final"]
            if (r["verdict"] not in ("approve", "reject") or not isfinite(ret)
                    or not k[1] <= instant(r["reviewed_at"]) < instant(s["entry_time"])
                    or instant(s["entry_time"]) > instant(s["exit_time"])):
                raise ValueError
            pairs.append((ret, r["verdict"] == "approve"))
        except (KeyError, AttributeError, TypeError, ValueError):
            skipped += 1
    n = len(pairs)
    return dict(matched=n, excluded=skipped, approved=sum(ok for _, ok in pairs),
                rules_mean_pct=sum(x for x, _ in pairs) / n if n else None,
                filtered_mean_pct=sum(x for x, ok in pairs if ok) / n if n else None)

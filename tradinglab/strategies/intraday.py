"""8 intraday (day-trading) strategies for 5-minute US-equity bars. Long only.
All positions are force-closed by the DayEngine before the close."""
from __future__ import annotations

from collections import deque
from math import sqrt

from ..core.indicators import ATR, EMA, RSI, SMA, Bollinger
from .base import DAY_EXIT_PARAMS, Buy, Context, Sell, Strategy, apply_exit_overrides


class _DayStrategy(Strategy):
    kind = "day"
    exit_params = DAY_EXIT_PARAMS

    def setup(self):
        self.day = None
        self.atr = ATR(14)
        self.vol = SMA(20)
        self.init()

    def init(self):
        pass

    def new_day(self, ctx):
        pass

    def on_bar(self, ctx: Context):
        a = self.atr.update(ctx.bar)
        avg_v = self.vol.update(ctx.bar.volume)
        if ctx.session.day != self.day:
            self.day = ctx.session.day
            self.new_day(ctx)
        act = self.step(ctx, a, avg_v)
        p, s = self.p, ctx.session
        if isinstance(act, Buy):
            # the fill happens at the next bar's open (~5 min later)
            if p.get("x_skip_open_min") and s.minutes_from_open + 5 < p["x_skip_open_min"]:
                return None
            if p.get("x_last_entry_min") is not None and s.minutes_from_open + 5 > p["x_last_entry_min"]:
                return None
            return apply_exit_overrides(act, p, a)
        if act is None and p.get("x_vwap_exit") and ctx.in_position and ctx.bars_held >= 1 and ctx.bar.close < s.vwap:
            return Sell("vwap_lost")
        return act

    def step(self, ctx, atr, avg_vol):
        raise NotImplementedError


class OpeningRangeBreakout(_DayStrategy):
    name, title_he = "orb", "פריצת טווח הפתיחה"
    params = dict(range_min=15, rvol_min=1.2, last_entry_min=120, min_range_pct=0.002, max_range_pct=0.04,
                  stop="low", reward=2.0)

    def new_day(self, ctx):
        self.hi = self.lo = None
        self.done = False

    def step(self, ctx, atr, avg_vol):
        s, b = ctx.session, ctx.bar
        if s.minutes_from_open < self.p["range_min"]:
            self.hi = b.high if self.hi is None else max(self.hi, b.high)
            self.lo = b.low if self.lo is None else min(self.lo, b.low)
            return None
        if self.done or ctx.in_position or self.hi is None or s.minutes_from_open > self.p["last_entry_min"]:
            return None
        rng = (self.hi - self.lo) / self.lo
        if not self.p["min_range_pct"] <= rng <= self.p["max_range_pct"]:
            self.done = True
            return None
        if b.close > self.hi and (s.rvol is None or s.rvol >= self.p["rvol_min"]):
            self.done = True
            stop = self.lo if self.p["stop"] == "low" else (self.hi + self.lo) / 2
            return Buy(stop_price=stop, target_r=self.p["reward"], score=min(1.0, (s.rvol or 1) / 3), tag="orb")
        return None


class VwapReclaim(_DayStrategy):
    name, title_he = "vwap_reclaim", "חזרה מעל VWAP"
    params = dict(min_below=3, vol_mult=1.2, reward=2.0, start_min=30, min_to_close=60)

    def new_day(self, ctx):
        self.below = 0
        self.dip_low = None

    def step(self, ctx, atr, avg_vol):
        s, b = ctx.session, ctx.bar
        sig = None
        if b.close < s.vwap:
            self.below += 1
            self.dip_low = b.low if self.dip_low is None else min(self.dip_low, b.low)
        else:
            if (self.below >= self.p["min_below"] and not ctx.in_position and avg_vol
                    and s.minutes_from_open >= self.p["start_min"] and s.minutes_to_close >= self.p["min_to_close"]
                    and b.volume >= self.p["vol_mult"] * avg_vol and self.dip_low < b.close):
                sig = Buy(stop_price=self.dip_low, target_r=self.p["reward"],
                          score=min(1.0, b.volume / avg_vol / 3), tag="vwap_reclaim")
            self.below, self.dip_low = 0, None
        return sig


class VwapMeanReversion(_DayStrategy):
    name, title_he = "vwap_revert", "חזרה לממוצע VWAP"
    params = dict(k=2.0, rsi_max=30, atr_mult=1.5, start_min=30, min_to_close=45, cooldown=6)

    def init(self):
        self.rsi = RSI(14)

    def new_day(self, ctx):
        self.n, self.m, self.m2 = 0, 0.0, 0.0
        self.cool = 0

    def step(self, ctx, atr, avg_vol):
        s, b = ctx.session, ctx.bar
        r = self.rsi.update(b.close)
        dev = b.close - s.vwap
        self.n += 1
        d = dev - self.m
        self.m += d / self.n
        self.m2 += d * (dev - self.m)
        sd = sqrt(self.m2 / self.n) if self.n > 5 else None
        self.cool = max(0, self.cool - 1)
        if (sd and atr and r is not None and not ctx.in_position and not self.cool
                and s.minutes_from_open >= self.p["start_min"] and s.minutes_to_close >= self.p["min_to_close"]
                and dev < -self.p["k"] * sd and r < self.p["rsi_max"] and b.close > b.open and s.vwap > b.close):
            self.cool = self.p["cooldown"]
            return Buy(stop_dist=self.p["atr_mult"] * atr, target_price=s.vwap, target_r=None,
                       score=min(1.0, -dev / sd / 4), tag="vwap_revert")
        return None


class GapAndGo(_DayStrategy):
    name, title_he = "gap_go", "גאפ והמשך"
    params = dict(min_gap=0.02, max_gap=0.15, window_min=60, reward=2.0)

    def new_day(self, ctx):
        self.first = None
        self.gap = None
        self.done = False

    def step(self, ctx, atr, avg_vol):
        s, b = ctx.session, ctx.bar
        if self.first is None:
            self.first = b
            self.gap = (s.open / s.prev_close - 1) if s.prev_close else None
            return None
        if (self.done or ctx.in_position or self.gap is None or s.minutes_from_open > self.p["window_min"]
                or not self.p["min_gap"] <= self.gap <= self.p["max_gap"] or self.first.close <= self.first.open):
            return None
        if b.close > self.first.high:
            self.done = True
            return Buy(stop_price=self.first.low, target_r=self.p["reward"], score=min(1.0, self.gap / 0.08),
                       tag="gap_go")
        return None


class GapDownReversal(_DayStrategy):
    name, title_he = "gap_reversal", "היפוך גאפ שלילי"
    params = dict(max_gap=-0.02, min_gap=-0.12, after_min=15, window_min=120, reward=2.0)

    def new_day(self, ctx):
        self.done = False

    def step(self, ctx, atr, avg_vol):
        s, b = ctx.session, ctx.bar
        if self.done or ctx.in_position or not s.prev_close:
            return None
        gap = s.open / s.prev_close - 1
        if not self.p["min_gap"] <= gap <= self.p["max_gap"]:
            self.done = True
            return None
        if not self.p["after_min"] <= s.minutes_from_open <= self.p["window_min"]:
            return None
        if b.close > s.open and b.close > s.vwap and s.low < b.close:
            self.done = True
            risk = b.close - s.low
            if s.prev_close - b.close >= 1.5 * risk:
                return Buy(stop_price=s.low, target_price=s.prev_close, target_r=None, score=0.6, tag="gap_fill")
            return Buy(stop_price=s.low, target_r=self.p["reward"], score=0.5, tag="gap_reversal")
        return None


class EmaPullback(_DayStrategy):
    name, title_he = "ema_pullback", "תיקון לממוצע נע במגמה"
    params = dict(fast=9, slow=20, start_min=30, min_to_close=60, reward=2.0, cooldown=6)

    def init(self):
        self.f, self.s = EMA(self.p["fast"]), EMA(self.p["slow"])
        self.cool = 0

    def step(self, ctx, atr, avg_vol):
        s, b = ctx.session, ctx.bar
        f, sl = self.f.update(b.close), self.s.update(b.close)
        self.cool = max(0, self.cool - 1)
        if (f is None or sl is None or atr is None or ctx.in_position or self.cool
                or s.minutes_from_open < self.p["start_min"] or s.minutes_to_close < self.p["min_to_close"]):
            return None
        if f > sl and b.close > s.vwap and b.low <= sl * 1.001 and b.close > f and b.close > b.open:
            self.cool = self.p["cooldown"]
            return Buy(stop_price=min(b.low, sl) - 0.5 * atr, target_r=self.p["reward"],
                       score=min(1.0, (f - sl) / atr), tag="ema_pullback")
        return None


class HighOfDayBreakout(_DayStrategy):
    name, title_he = "hod_breakout", "פריצת שיא יומי"
    params = dict(after_min=60, rvol_min=1.5, atr_mult=1.5, reward=2.0, min_to_close=60, cooldown=12)

    def new_day(self, ctx):
        self.prior_high = None
        self.cool = 0

    def step(self, ctx, atr, avg_vol):
        s, b = ctx.session, ctx.bar
        ph, self.prior_high = self.prior_high, b.high if self.prior_high is None else max(self.prior_high, b.high)
        self.cool = max(0, self.cool - 1)
        if (ph is None or atr is None or ctx.in_position or self.cool or s.minutes_from_open < self.p["after_min"]
                or s.minutes_to_close < self.p["min_to_close"]):
            return None
        if b.close > ph and b.close > s.vwap and s.rvol is not None and s.rvol >= self.p["rvol_min"]:
            self.cool = self.p["cooldown"]
            return Buy(stop_dist=self.p["atr_mult"] * atr, target_r=self.p["reward"], score=min(1.0, s.rvol / 4),
                       tag="hod_breakout")
        return None


class BollingerSqueeze(_DayStrategy):
    name, title_he = "bb_squeeze", "פריצה מכיווץ בולינגר"
    params = dict(n=20, k=2.0, lookback=100, pct=0.2, recent=5, reward=2.0, min_to_close=60, fresh_bands=True)

    def init(self):
        self.bb = Bollinger(self.p["n"], self.p["k"])
        self.widths = deque(maxlen=self.p["lookback"])
        self.since_squeeze = 999

    def new_day(self, ctx):
        # 22.12 (Codex's finding, Claude's fix): bands carried over from yesterday's quiet last bars made the first bar
        # of the day, gap included, look like a breakout in almost every stock that opened higher (21 of the day book's
        # 32 trades, all at 9:35). The bands now start fresh each session, so a breakout needs n bars of today.
        if self.p["fresh_bands"]:
            self.bb = Bollinger(self.p["n"], self.p["k"])
            self.since_squeeze = 999

    def step(self, ctx, atr, avg_vol):
        s, b = ctx.session, ctx.bar
        self.bb.update(b.close)
        w = self.bb.width
        if w is None:
            return None
        if len(self.widths) >= self.p["lookback"] // 2:
            q = sorted(self.widths)[int(len(self.widths) * self.p["pct"])]
            self.since_squeeze = 0 if w <= q else self.since_squeeze + 1
        self.widths.append(w)
        if (not ctx.in_position and self.since_squeeze <= self.p["recent"] and b.close > self.bb.upper
                and b.close > s.vwap and s.minutes_to_close >= self.p["min_to_close"] and self.bb.mid < b.close):
            self.since_squeeze = 999
            return Buy(stop_price=self.bb.mid, target_r=self.p["reward"], score=0.5, tag="bb_squeeze")
        return None


class OpeningDrive(_DayStrategy):
    """Strong first half hour: +1% from the open on heavy volume, closing near the high of day."""
    name, title_he = "opening_drive", "דחיפת פתיחה חזקה"
    params = dict(from_min=25, to_min=60, min_move=0.01, near_high=0.003, rvol_min=2.0, reward=2.0)

    def new_day(self, ctx):
        self.done = False

    def step(self, ctx, atr, avg_vol):
        s, b = ctx.session, ctx.bar
        if self.done or ctx.in_position or not self.p["from_min"] <= s.minutes_from_open <= self.p["to_min"]:
            return None
        if (b.close >= s.open * (1 + self.p["min_move"]) and b.close >= s.high * (1 - self.p["near_high"])
                and s.rvol is not None and s.rvol >= self.p["rvol_min"] and s.low < b.close):
            self.done = True
            return Buy(stop_price=max(s.open, s.low), target_r=self.p["reward"], score=min(1.0, s.rvol / 4),
                       tag="opening_drive")
        return None


class VwapBounce(_DayStrategy):
    """Uptrend day held above VWAP; first dip that touches VWAP and closes green above it."""
    name, title_he = "vwap_bounce", "קפיצה מ-VWAP במגמה"
    params = dict(min_above=6, start_min=45, min_to_close=60, reward=2.0, cooldown=12)

    def new_day(self, ctx):
        self.above = 0
        self.cool = 0

    def step(self, ctx, atr, avg_vol):
        s, b = ctx.session, ctx.bar
        self.cool = max(0, self.cool - 1)
        sig = None
        touched = b.low <= s.vwap * 1.001
        if (self.above >= self.p["min_above"] and touched and b.close > s.vwap and b.close > b.open and atr
                and not ctx.in_position and not self.cool and s.minutes_from_open >= self.p["start_min"]
                and s.minutes_to_close >= self.p["min_to_close"]):
            self.cool = self.p["cooldown"]
            sig = Buy(stop_price=min(b.low, s.vwap) - 0.5 * atr, target_r=self.p["reward"], score=0.5, tag="vwap_bounce")
        self.above = self.above + 1 if b.low > s.vwap else (self.above if touched and b.close > s.vwap else 0)
        return sig


class FirstPullbackGap(_DayStrategy):
    """Gap up >= 3%: after the first push, the first pullback that holds above the open, then a break of the prior bar high."""
    name, title_he = "gap_pullback", "תיקון ראשון אחרי גאפ"
    params = dict(min_gap=0.03, max_gap=0.20, window_min=120, reward=2.0)

    def new_day(self, ctx):
        self.state, self.pb_low, self.prev = "wait_push", None, None
        self.done = False

    def step(self, ctx, atr, avg_vol):
        s, b = ctx.session, ctx.bar
        prev, self.prev = self.prev, b
        if self.done or ctx.in_position or not s.prev_close or s.minutes_from_open > self.p["window_min"]:
            return None
        gap = s.open / s.prev_close - 1
        if not self.p["min_gap"] <= gap <= self.p["max_gap"]:
            self.done = True
            return None
        if self.state == "wait_push" and b.close > s.open and b.high >= s.high:
            self.state = "pushing"
        elif self.state == "pushing" and b.close < b.open:
            self.state, self.pb_low = "pullback", b.low
        elif self.state == "pullback":
            self.pb_low = min(self.pb_low, b.low)
            if self.pb_low <= s.open:
                self.done = True        # pullback lost the open: setup failed
                return None
            if prev is not None and b.close > prev.high:
                self.done = True
                return Buy(stop_price=self.pb_low, target_r=self.p["reward"], score=min(1.0, gap / 0.08),
                           tag="gap_pullback")
        return None


class RedToGreen(_DayStrategy):
    """Opens below yesterday's close, then crosses back above it on volume (red-to-green move)."""
    name, title_he = "red_to_green", "מאדום לירוק"
    params = dict(min_gap=-0.08, max_gap=-0.005, last_min=120, rvol_min=1.5, reward=2.0)

    def new_day(self, ctx):
        self.done = False
        self.was_below = True

    def step(self, ctx, atr, avg_vol):
        s, b = ctx.session, ctx.bar
        if self.done or ctx.in_position or not s.prev_close or s.minutes_from_open > self.p["last_min"]:
            return None
        gap = s.open / s.prev_close - 1
        if not self.p["min_gap"] <= gap <= self.p["max_gap"]:
            self.done = True
            return None
        if b.close > s.prev_close and self.was_below and (s.rvol is None or s.rvol >= self.p["rvol_min"]) \
                and s.low < b.close:
            self.done = True
            return Buy(stop_price=s.low, target_r=self.p["reward"], score=min(1.0, (s.rvol or 1) / 3), tag="red_to_green")
        self.was_below = b.close <= s.prev_close
        return None


INTRADAY = [OpeningRangeBreakout, VwapReclaim, VwapMeanReversion, GapAndGo, GapDownReversal, EmaPullback,
            HighOfDayBreakout, BollingerSqueeze, OpeningDrive, VwapBounce, FirstPullbackGap, RedToGreen]

"""8 swing strategies for daily US-equity bars. Long only. Holding period: days to weeks."""
from __future__ import annotations

from ..core.indicators import ATR, EMA, MACD, RSI, SMA, Bollinger, Lag, RollingMax, RollingMin
from .base import Buy, Context, Sell, Strategy


class _Swing(Strategy):
    kind = "swing"

    def setup(self):
        self.atr = ATR(14)
        self.init()

    def init(self):
        pass

    def on_bar(self, ctx: Context):
        a = self.atr.update(ctx.bar)
        return self.step(ctx, ctx.bar, a)


class SmaCross(_Swing):
    name, title_he = "sma_cross", "חציית ממוצעים במגמה"
    params = dict(fast=20, slow=50, trend=200, atr_mult=2.5, trail_atr=3.0)

    def init(self):
        self.f, self.s, self.t = SMA(self.p["fast"]), SMA(self.p["slow"]), SMA(self.p["trend"])
        self.prev = None

    def step(self, ctx, b, atr):
        f, s, t = self.f.update(b.close), self.s.update(b.close), self.t.update(b.close)
        if None in (f, s, t, atr):
            return None
        d, prev = f - s, self.prev
        self.prev = d
        if prev is None:
            return None
        if not ctx.in_position and prev <= 0 < d and b.close > t:
            return Buy(stop_dist=self.p["atr_mult"] * atr, target_r=None, trail_dist=self.p["trail_atr"] * atr,
                       score=min(1.0, max(0.0, (b.close / t - 1) * 5)), tag="sma_cross")
        if ctx.in_position and prev >= 0 > d:
            return Sell("sma_cross_down")
        return None


class DonchianBreakout(_Swing):
    name, title_he = "donchian", "פריצת ערוץ דונצ'יאן (צבים)"
    params = dict(entry=55, exit=20, atr_mult=2.0)

    def init(self):
        self.hi, self.lo = RollingMax(self.p["entry"]), RollingMin(self.p["exit"])
        self.phi = self.plo = None

    def step(self, ctx, b, atr):
        phi, plo = self.phi, self.plo
        self.phi, self.plo = self.hi.update(b.high), self.lo.update(b.low)
        if atr is None or phi is None:
            return None
        if not ctx.in_position and b.close > phi:
            return Buy(stop_dist=self.p["atr_mult"] * atr, target_r=None, score=0.5, tag="donchian")
        if ctx.in_position and plo is not None and b.close < plo:
            return Sell("donchian_exit")
        return None


class Rsi2Reversion(_Swing):
    name, title_he = "rsi2", "RSI(2) קניית חולשה במגמה"
    params = dict(rsi_max=10, trend=200, exit_sma=5, atr_mult=3.0, time_stop=10)

    def init(self):
        self.r, self.t, self.x = RSI(2), SMA(self.p["trend"]), SMA(self.p["exit_sma"])

    def step(self, ctx, b, atr):
        r, t, x = self.r.update(b.close), self.t.update(b.close), self.x.update(b.close)
        if None in (r, t, x, atr):
            return None
        if not ctx.in_position and b.close > t and r < self.p["rsi_max"]:
            return Buy(stop_dist=self.p["atr_mult"] * atr, target_r=None, time_stop=self.p["time_stop"],
                       score=min(1.0, (self.p["rsi_max"] - r) / self.p["rsi_max"]), tag="rsi2")
        if ctx.in_position and b.close > x:
            return Sell("rsi2_exit")
        return None


class BollingerReversion(_Swing):
    name, title_he = "bb_revert", "חזרה מרצועת בולינגר תחתונה"
    params = dict(n=20, k=2.0, trend=200, atr_mult=2.5, time_stop=10)

    def init(self):
        self.bb, self.t = Bollinger(self.p["n"], self.p["k"]), SMA(self.p["trend"])

    def step(self, ctx, b, atr):
        self.bb.update(b.close)
        t = self.t.update(b.close)
        if self.bb.mid is None or t is None or atr is None:
            return None
        if not ctx.in_position and b.close < self.bb.lower and b.close > t:
            return Buy(stop_dist=self.p["atr_mult"] * atr, target_r=None, time_stop=self.p["time_stop"], score=0.5,
                       tag="bb_revert")
        if ctx.in_position and b.close > self.bb.mid:
            return Sell("bb_mid")
        return None


class MacdTrend(_Swing):
    name, title_he = "macd_trend", "MACD במגמה עולה"
    params = dict(trend=50, atr_mult=2.0, trail_atr=3.0)

    def init(self):
        self.m, self.t = MACD(), SMA(self.p["trend"])
        self.prev = None

    def step(self, ctx, b, atr):
        self.m.update(b.close)
        t = self.t.update(b.close)
        if self.m.hist is None or t is None or atr is None:
            return None
        h, prev = self.m.hist, self.prev
        self.prev = h
        if prev is None:
            return None
        if not ctx.in_position and prev <= 0 < h and self.m.macd > 0 and b.close > t:
            return Buy(stop_dist=self.p["atr_mult"] * atr, target_r=None, trail_dist=self.p["trail_atr"] * atr,
                       score=0.5, tag="macd")
        if ctx.in_position and prev >= 0 > h:
            return Sell("macd_down")
        return None


class MaPullback(_Swing):
    name, title_he = "ma_pullback", "תיקון ל-EMA20 במגמה"
    params = dict(ema=20, fast=50, slow=200, touch=0.01, atr_mult=1.0, reward=3.0, trail_atr=2.5)

    def init(self):
        self.e, self.f, self.s = EMA(self.p["ema"]), SMA(self.p["fast"]), SMA(self.p["slow"])

    def step(self, ctx, b, atr):
        e, f, s = self.e.update(b.close), self.f.update(b.close), self.s.update(b.close)
        if None in (e, f, s, atr) or ctx.in_position:
            return None
        if b.close > f > s and b.low <= e * (1 + self.p["touch"]) and b.close > e and b.close > b.open:
            return Buy(stop_price=b.low - self.p["atr_mult"] * atr, target_r=self.p["reward"],
                       trail_dist=self.p["trail_atr"] * atr, score=min(1.0, (f / s - 1) * 10), tag="ma_pullback")
        return None


class High52Momentum(_Swing):
    name, title_he = "high52", "שיא 52 שבועות עם נפח"
    params = dict(n=252, vol_mult=1.5, atr_mult=2.5, trail_atr=3.0, time_stop=40)

    def init(self):
        self.hi, self.v = RollingMax(self.p["n"]), SMA(50)
        self.phi = None

    def step(self, ctx, b, atr):
        phi = self.phi
        self.phi = self.hi.update(b.high)
        v = self.v.update(b.volume)
        if phi is None or v is None or atr is None or ctx.in_position:
            return None
        if b.close > phi and b.volume >= self.p["vol_mult"] * v:
            return Buy(stop_dist=self.p["atr_mult"] * atr, target_r=None, trail_dist=self.p["trail_atr"] * atr,
                       time_stop=self.p["time_stop"], score=min(1.0, b.volume / v / 4), tag="high52")
        return None


class Nr7Breakout(_Swing):
    name, title_he = "nr7", "פריצת NR7 / Inside Bar"
    params = dict(n=7, trend=50, reward=2.0, time_stop=10)

    def init(self):
        self.ranges = Lag(self.p["n"])
        self.hist = []
        self.t = SMA(self.p["trend"])
        self.prev = None
        self.prev_nr7 = False

    def step(self, ctx, b, atr):
        t = self.t.update(b.close)
        rng = b.high - b.low
        self.hist = (self.hist + [rng])[-self.p["n"]:]
        prev, prev_nr7 = self.prev, self.prev_nr7
        self.prev_nr7 = len(self.hist) == self.p["n"] and rng <= min(self.hist) and prev is not None \
            and b.high <= prev.high and b.low >= prev.low
        self.prev = b
        if t is None or ctx.in_position or not prev_nr7:
            return None
        if b.close > prev.high and b.close > t:
            return Buy(stop_price=prev.low, target_r=self.p["reward"], time_stop=self.p["time_stop"], score=0.5,
                       tag="nr7")
        return None


SWING = [SmaCross, DonchianBreakout, Rsi2Reversion, BollingerReversion, MacdTrend, MaPullback, High52Momentum,
         Nr7Breakout]

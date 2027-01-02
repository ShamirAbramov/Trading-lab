"""Separate confidence-weighted alpha sizing research arm [DOT].

Not an order admission gate; fixed .75% paper config is unchanged.
"""
from dataclasses import dataclass
from decimal import Decimal as D
from typing import Optional,Sequence
from .alpaca_executor import dec
from .risk_config import load_risk_config

@dataclass(frozen=True)
class ConfidenceInputs:
    closed_bar: bool
    base_confluence_passed: bool
    vwap_proximity_passed: bool
    rvol: Optional[D]
    mtf_aligned: Optional[bool]=None
    asset_4h_return_pct: Optional[D]=None
    benchmark_4h_return_pct: Optional[D]=None
    rs_aligned_closed_window: Optional[bool]=None
    direction: str="LONG"
    top15_contemporaneous_rank: Optional[int]=None
    require_quant:bool=False
    quant_pass:Optional[bool]=None

@dataclass(frozen=True)
class SetupGrade:
    tier: Optional[str]
    risk_fraction: D
    reason: str

def grade_setup(x:ConfidenceInputs)->SetupGrade:
    """Grades a fully validated closed setup. RVOL is ratio; RS units %-points."""
    no=lambda reason: SetupGrade(None,D(0),reason)
    if x.direction!="LONG": return no("UNLEVERAGED_LONG_ONLY")
    if x.require_quant is True and x.quant_pass is not True:return no("QUANT_CONFLUENCE_UNVERIFIED")
    if not all(v is True for v in (x.closed_bar,x.base_confluence_passed,x.vwap_proximity_passed,x.mtf_aligned)):
        return no("BASE_VWAP_OR_MTF_NOT_CONFIRMED")
    if type(x.top15_contemporaneous_rank) is not int or not 1<=x.top15_contemporaneous_rank<=15:
        return no("TOP15_RANK_MISSING_OR_INELIGIBLE")
    try:r=dec(x.rvol,"RVOL",positive=False)
    except ValueError:return no("RVOL_MISSING_OR_INVALID")
    if r<D("1.5"):return no("RVOL_BELOW_B")
    if r<D("2.2"):return SetupGrade("B",D(".005"),"BASE_VWAP_AND_RVOL")
    if x.mtf_aligned is not True or x.rs_aligned_closed_window is not True:
        return no("A_PLUS_MTF_OR_CLOSED_RS_NOT_CONFIRMED")
    try:
        # Returns may be negative; decimal is intentionally signed.
        if isinstance(x.asset_4h_return_pct,bool) or isinstance(x.benchmark_4h_return_pct,bool):
            raise ValueError("invalid return")
        asset=D(str(x.asset_4h_return_pct))
        benchmark=D(str(x.benchmark_4h_return_pct))
        if not asset.is_finite() or not benchmark.is_finite() or min(asset,benchmark)<-100:
            raise ValueError("invalid returns")
    except (ValueError,ArithmeticError):return no("A_PLUS_RS_MISSING_OR_INVALID")
    if asset-benchmark<=D("1.5"):return no("A_PLUS_RS_BELOW_STRICT_THRESHOLD")
    return SetupGrade("A+",D(".01"),"BASE_VWAP_RVOL_MTF_AND_RS")

@dataclass(frozen=True)
class Exposure:
    """Remaining quantity, actual entry and conservative achievable stop estimate.

    Stop is an estimate not a guarantee; fee and gap stress remain chargeable
    even if a stop has advanced to entry or beyond. All USD values fee-inclusive.
    """
    qty:D
    entry:D
    stop_estimate:D
    estimated_remaining_fees:D
    gap_stress_per_unit:D
    direction:str="LONG"

    def heat(self)->D:
        if self.direction!="LONG":raise ValueError("unleveraged long-only exposure")
        q=dec(self.qty,"remaining qty",positive=False)
        entry=dec(self.entry,"entry")
        stop=dec(self.stop_estimate,"stop estimate")
        fee=dec(self.estimated_remaining_fees,"estimated remaining fees",positive=False)
        gap=dec(self.gap_stress_per_unit,"gap stress",positive=False)
        if q and gap<=0:
            raise ValueError("positive explicit gap stress required for nonzero position")
        return q*max(D(0),entry-stop)+fee+q*gap

@dataclass(frozen=True)
class AlphaBudget:
    allowed:bool
    reason:str
    variant:str="ALPHA_CONFIDENCE_RESEARCH"
    risk_budget_usd:D=D(0)
    modeled_heat_usd:D=D(0)
    equity_usd:D=D(0)
    risk_fraction:D=D(0)

def research_alpha_budget(grade:SetupGrade,*,equity_usd,positions:Sequence[Exposure],
                          outstanding_risk_usd,portfolio_complete:bool,
                          daily_weekly_gate_passed:bool,entry_count:int)->AlphaBudget:
    """Pure A/B research risk budget; do not pass A+ fraction into paper preview.

    A pending candidate is sized only after complete open+pending risk, fee and
    gap stress evidence. Base config remains at .0075. Heat model does not
    guarantee maximum actual loss. Existing portfolio kill guards stay mandatory.
    """
    cfg=load_risk_config()
    if portfolio_complete is not True or daily_weekly_gate_passed is not True:
        return AlphaBudget(False,"PORTFOLIO_OR_KILL_GATE_UNVERIFIED")
    if type(entry_count) is not int or not 0<=entry_count<cfg.max_entries_per_day:
        return AlphaBudget(False,"DAILY_ENTRY_LIMIT")
    if (grade.tier,grade.risk_fraction) not in {("B",D(".005")),("A+",D(".01"))}:
        return AlphaBudget(False,"INVALID_SETUP_GRADE")
    try:
        equity=dec(equity_usd,"equity")
        heat=sum((p.heat() for p in positions),D(0))+dec(outstanding_risk_usd,"pending risk",positive=False)
    except (ValueError,TypeError):return AlphaBudget(False,"EXPOSURE_EVIDENCE_INVALID")
    risk=max(D(0),min(grade.risk_fraction*equity,cfg.max_portfolio_heat*equity-heat))
    if risk<=0:return AlphaBudget(False,"HEAT_EXHAUSTED",modeled_heat_usd=heat,equity_usd=equity)
    return AlphaBudget(True,"RESEARCH_BUDGET_ONLY",risk_budget_usd=risk,modeled_heat_usd=heat,
                       equity_usd=equity,risk_fraction=risk/equity)

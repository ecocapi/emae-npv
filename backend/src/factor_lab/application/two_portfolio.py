"""Two-portfolio factor decomposition (8 banking factors) and deal-level diff between t1 and t2.

Compares portfolio P1 on date t1 against portfolio P2 on date t2 (e.g. k months later)
and attributes the exact change in EC and Base NPV across 8 transparent banking factors:
  1. matured_deals   — deals naturally maturing on or before t2
  2. closed_deals    — deals present in P1 that closed early (maturity > t2, absent in P2)
  3. new_deals       — newly originated deals present only in P2
  4. scheduled_amort — passage of time & scheduled amortisation on continuing deals
  5. prepayment      — unscheduled principal reduction (P2 balance < scheduled balance)
  6. rate_change     — contractual interest rate changes on continuing deals
  7. maturity_change — maturity restructuring / schedule term changes on continuing deals
  8. market_curve    — shift in the discounting yield curve (or <1Y / 1-5Y / >5Y if split_curve=True)

All scenario NPV totals are summed across the whole portfolio BEFORE taking the worst-scenario
minimum for EC, so exact Shapley values sum to the observed change with zero residual and capture
nonlinearity (scenario switching, convexity) and cross-factor interactions accurately.
"""

from __future__ import annotations

import heapq
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from datetime import date
from itertools import combinations
from typing import Any

from ..domain.curves import BASE, CURVE_BUCKETS, ScenarioCurves, blend
from ..domain.metrics import Valuation
from ..domain.portfolio import DealRecord, expected_principal_at, roll_deal_scheduled
from ..domain.shapley import exact_shapley
from .deal_pair import CLOSED as KIND_CLOSED
from .deal_pair import MATURED as KIND_MATURED
from .deal_pair import NEW as KIND_NEW
from .deal_pair import PREPAID, RATE, TERMS, DealPair
from .ports import Calculator, CurveService, CurveSets, DealValues
from .upload import in_batches, upload_batches

MATURED = "matured_deals"
CLOSED = "closed_deals"
NEW = "new_deals"
SCHEDULED_AMORT = "scheduled_amort"
PREPAYMENT = "prepayment"
RATE_CHANGE = "rate_change"
MATURITY_CHANGE = "maturity_change"
MARKET_CURVE = "market_curve"

TWO_PORTFOLIO_FACTORS = [
    MATURED,
    CLOSED,
    NEW,
    SCHEDULED_AMORT,
    PREPAYMENT,
    RATE_CHANGE,
    MATURITY_CHANGE,
    MARKET_CURVE,
]
TWO_PORTFOLIO_SPLIT_FACTORS = [
    MATURED,
    CLOSED,
    NEW,
    SCHEDULED_AMORT,
    PREPAYMENT,
    RATE_CHANGE,
    MATURITY_CHANGE,
    *CURVE_BUCKETS,
]

TWO_PORTFOLIO_LABELS = {
    MATURED: "Matured deals",
    CLOSED: "Closed deals",
    NEW: "New deals",
    SCHEDULED_AMORT: "Time & schedule",
    PREPAYMENT: "Prepayment",
    RATE_CHANGE: "Deal rates",
    MATURITY_CHANGE: "Maturity & terms",
    MARKET_CURVE: "Market curve",
    "curve_short": "Curve <1Y",
    "curve_medium": "Curve 1–5Y",
    "curve_long": "Curve >5Y",
}

TOP_DEALS = 10
MAX_DIFF_DEALS = 200
MAX_DEAL_VALUES = 5_000  # portfolios up to this size get per-deal values for every deal
DIFF_SAMPLE = 500  # in larger ones: this many deals of every kind of change

_IGNORE_DIFF = frozenset({"report_dttm", "deal_report_dttm", "current_principal_amt", "accrued_interest"})
_RATE_FIELDS = frozenset({
    "interest_rate",
    "rate_type_cd",
    "base_indicator",
    "base_indicator_rate",
    "cap_limit_interest_rate",
    "floor_limit_interest_rate",
    "sub_rate_type_cd",
    "sub_interest_rate",
})


@dataclass
class _GroupResult:
    totals: dict[str, dict[str, float]] = field(default_factory=dict)
    deals: dict[str, DealValues] = field(default_factory=dict)


@dataclass
class _PortfolioResult:
    groups: dict[int, _GroupResult] = field(default_factory=dict)  # by kind of deal
    valued: int = 0
    failed_total: int = 0
    failures: dict[str, str] = field(default_factory=dict)
    cashflows: str | None = None


def _float(val: str | None) -> float:
    try:
        return float(val) if val else 0.0
    except ValueError:
        return 0.0


def _rem_months(deal: DealRecord, ref_date: str) -> float:
    mat = date.fromisoformat(deal["maturity_dttm"][:10])
    ref = date.fromisoformat(ref_date[:10])
    return round(max(0.0, (mat - ref).days / 30.4375), 2)


def _field_differs(v1: str, v2: str) -> bool:
    if v1 == v2:
        return False
    try:
        return abs(float(v1) - float(v2)) >= 1e-7
    except ValueError:
        return True


def _changed_categories(d1: DealRecord, d2: DealRecord) -> tuple[bool, bool]:
    """Returns (rate_changed, maturity_or_other_terms_changed)."""
    rate_changed = False
    mat_changed = False
    for k in (set(d1) | set(d2)) - _IGNORE_DIFF:
        v1 = (d1.get(k) or "").strip()
        v2 = (d2.get(k) or "").strip()
        if not _field_differs(v1, v2):
            continue
        if k in _RATE_FIELDS:
            rate_changed = True
        else:
            mat_changed = True
    return rate_changed, mat_changed


def _state_deal(
    d1: DealRecord,
    d2: DealRecord,
    t2: str,
    p_exp: float,
    alpha: float,
    kind: int,
    time: bool,
    active: int,
) -> DealRecord:
    """Counterfactual state of a continuing deal: only the `active` ones of its changes (`kind`) happened.

    Before t2 the state is P1 with the active changes applied, on t2 it is P2 with the others
    undone. So the states between P1 and P2 differ from both only by the changes they are named
    after, and whatever is below the tolerances of `_classify` counts as passage of time.
    """
    if time:
        source, base = roll_deal_scheduled(d1, t2) or d2, dict(d2)
        fields = kind & ~active
        if fields & PREPAID:
            base["current_principal_amt"] = f"{p_exp:.2f}"
    else:
        source, base = d2, dict(d1)
        fields = active
        if fields & PREPAID:
            balance = max(0.01, round(_float(d1.get("current_principal_amt")) * alpha, 2))
            base["current_principal_amt"] = f"{balance:.2f}"

    names: set[str] = set()
    if fields & RATE:
        names |= _RATE_FIELDS
    if fields & TERMS:
        names |= (set(d1) | set(d2)) - _IGNORE_DIFF - _RATE_FIELDS
    for k in names:
        if k in source:
            base[k] = source[k]
        else:
            base.pop(k, None)
    return base


def _value_portfolio(
    calculator: Calculator,
    groups: Iterable[tuple[int, Iterable[DealRecord]]],
    as_of: str,
    curve_sets: CurveSets,
    currency: str,
    prepayment: dict[str, Any] | None,
    wanted: set[str],
    keep_cashflows: bool = False,
) -> _PortfolioResult:
    """Totals of every group of deals (by kind) under every curve set, and per-deal values of
    the `wanted` ones.

    Deals are streamed to the calculator batch by batch and not kept here.
    """
    out = _PortfolioResult()
    count = accepted = 0
    present: dict[str, int] = {}

    def counted(kind: int, deals: Iterable[DealRecord]) -> Iterator[DealRecord]:
        nonlocal count
        for d in deals:
            count += 1
            if d["deal_id"] in wanted:
                present[d["deal_id"]] = kind
            yield d

    session = calculator.open_portfolio(prepayment, keep_cashflows=keep_cashflows)
    try:
        for kind, deals in groups:
            for r in upload_batches(session, in_batches(counted(kind, deals)), currency, group=str(kind)):
                accepted += r["accepted"]
                out.failed_total += r.get("rejected_total", 0)
                for item in r.get("rejected", []):
                    out.failures[str(item.get("deal_id", ""))] = item.get("error", "rejected")
        if not accepted and not keep_cashflows:
            return out  # every deal of a counterfactual state is rejected: it is worth nothing
        sealed = session.seal([as_of])
        out.cashflows = sealed.get("cashflows")
        out.failed_total += sealed.get("failed_total", 0)
        for item in sealed.get("failures", []):
            out.failures[str(item.get("deal_id", ""))] = item.get("error", "seal failed")
        # values under every curve set come back only for `only_ids`; a sample gets the first set
        every = len(present) == count
        v = session.value(as_of, curve_sets, only_ids=list(present) if every else None)
        out.failures.update(v.failures)
        out.failed_total += v.failed_total
        out.valued = v.valued
        for name, g in v.groups.items():
            out.groups[int(name)] = _GroupResult(g.totals)
        if present:
            values = v if every else session.value(as_of, curve_sets, only_ids=list(present))
            for did, dv in values.deals.items():
                out.groups[present[did]].deals[did] = dv
        return out
    finally:
        session.close()


def _add_totals(acc: dict[str, float], part: dict[str, float]) -> None:
    for s, val in part.items():
        acc[s] = acc.get(s, 0.0) + val


def build_deal_diff(
    pairs: Iterable[tuple[DealRecord | None, DealRecord | None]],
    date_before: str,
    date_after: str,
    npv_before: dict[str, dict[str, float]],
    npv_after: dict[str, dict[str, float]],
    worst_before: str,
    worst_after: str,
) -> dict[str, Any]:
    """Direct deal-by-deal diff between P1 and P2: totals over all deals, rows for the largest changes."""
    counts = {
        "total_before": 0,
        "total_after": 0,
        "continuing": 0,
        "new": 0,
        "closed": 0,
        "matured": 0,
        "prepaid": 0,
        "rate_changed": 0,
        "maturity_changed": 0,
        "unchanged_schedule": 0,
    }
    principal_before_sum = principal_after_sum = prepayment_total = 0.0
    rate_w1 = rate_w2 = 0.0
    deals_total = 0

    def row(d1: DealRecord | None, d2: DealRecord | None) -> dict[str, Any]:
        nonlocal principal_before_sum, principal_after_sum, prepayment_total, rate_w1, rate_w2, deals_total
        did = (d1 or d2)["deal_id"]
        deals_total += 1
        counts["total_before"] += d1 is not None
        counts["total_after"] += d2 is not None
        p1 = _float(d1.get("current_principal_amt")) if d1 else 0.0
        p2 = _float(d2.get("current_principal_amt")) if d2 else 0.0
        r1 = _float(d1.get("interest_rate")) if d1 else None
        r2 = _float(d2.get("interest_rate")) if d2 else None
        principal_before_sum += p1
        principal_after_sum += p2
        if r1 is not None:
            rate_w1 += p1 * r1
        if r2 is not None:
            rate_w2 += p2 * r2

        v1 = npv_before.get(did)
        v2 = npv_after.get(did)
        nb1 = v1[BASE] if v1 and BASE in v1 else 0.0
        nb2 = v2[BASE] if v2 and BASE in v2 else 0.0
        dw1 = (v1[worst_before] - v1[BASE]) if v1 and worst_before in v1 else 0.0
        dw2 = (v2[worst_after] - v2[BASE]) if v2 and worst_after in v2 else 0.0

        changed_fields: list[str] = []
        p_exp: float | None = None
        prepay_amt = 0.0
        prepay_pct = 0.0
        rate_delta_bp = 0.0
        mat_shift_mo = 0.0

        if d1 is not None and d2 is not None:
            status = "continuing"
            counts["continuing"] += 1
            p_exp = expected_principal_at(d1, date_after)
            if p_exp is None:
                p_exp = p2
            diff_bal = p_exp - p2
            if abs(diff_bal) > max(1.0, 0.001 * max(p_exp, 1.0)):
                prepay_amt = round(diff_bal, 2)
                prepay_pct = round(diff_bal / p_exp, 6) if p_exp > 0 else 0.0
                if diff_bal > 0:
                    counts["prepaid"] += 1
                    prepayment_total += diff_bal
                    changed_fields.append("prepayment")
                else:
                    changed_fields.append("principal_increase")
            if r1 is not None and r2 is not None and abs(r2 - r1) >= 1e-6:
                rate_delta_bp = round((r2 - r1) * 10_000.0, 2)
                counts["rate_changed"] += 1
                changed_fields.append("interest_rate")
            if d1.get("maturity_dttm") != d2.get("maturity_dttm"):
                m1 = date.fromisoformat(d1["maturity_dttm"][:10])
                m2 = date.fromisoformat(d2["maturity_dttm"][:10])
                mat_shift_mo = round((m2 - m1).days / 30.4375, 1)
                counts["maturity_changed"] += 1
                changed_fields.append("maturity_dttm")
            if d1.get("discriminator") != d2.get("discriminator"):
                changed_fields.append("discriminator")
            if not changed_fields:
                counts["unchanged_schedule"] += 1
                changed_fields.append("scheduled_amortization")
        elif d1 is not None:
            p_exp = expected_principal_at(d1, date_after)
            if p_exp is None:
                status = "matured"
                counts["matured"] += 1
                changed_fields.append("matured")
            else:
                status = "closed"
                counts["closed"] += 1
                changed_fields.append("closed_early")
        else:
            status = "new"
            counts["new"] += 1
            changed_fields.append("new_deal")

        ref = d2 or d1 or {}
        rem1 = _rem_months(d1, date_before) if d1 else None
        rem2 = _rem_months(d2, date_after) if d2 else None
        return {
            "deal_id": did,
            "status": status,
            "discriminator": ref.get("discriminator", ""),
            "rate_type_cd": ref.get("rate_type_cd", ""),
            "product": ref.get("product", ""),
            "principal_before": round(p1, 2),
            "principal_expected": round(p_exp, 2) if p_exp is not None else None,
            "principal_after": round(p2, 2),
            "principal_change": round(p2 - p1, 2),
            "prepayment_amount": prepay_amt,
            "prepayment_pct": prepay_pct,
            "rate_before": r1,
            "rate_after": r2,
            "rate_change_bp": rate_delta_bp,
            "maturity_shift_months": mat_shift_mo,
            "remaining_months_before": rem1,
            "remaining_months_after": rem2,
            "remaining_months_change": round(rem2 - rem1, 2) if rem1 is not None and rem2 is not None else None,
            "npv_base_before": round(nb1, 2),
            "npv_base_after": round(nb2, 2),
            "npv_base_change": round(nb2 - nb1, 2),
            "dnpv_worst_before": round(dw1, 2),
            "dnpv_worst_after": round(dw2, 2),
            "dnpv_worst_change": round(dw2 - dw1, 2),
            "changed_fields": changed_fields,
        }

    def order(r: dict[str, Any]) -> tuple:
        did = r["deal_id"]
        return (-abs(r["npv_base_change"]), -abs(r["principal_change"]),
                (0, int(did), "") if did.isdigit() else (1, 0, did))

    rows = heapq.nsmallest(MAX_DIFF_DEALS, (row(d1, d2) for d1, d2 in pairs), key=order)
    return {
        "from": date_before,
        "to": date_after,
        "summary": {
            **counts,
            "principal_before": round(principal_before_sum, 2),
            "principal_after": round(principal_after_sum, 2),
            "principal_change": round(principal_after_sum - principal_before_sum, 2),
            "prepayment_total": round(prepayment_total, 2),
            "avg_rate_before": round(rate_w1 / principal_before_sum, 6) if principal_before_sum > 0 else 0.0,
            "avg_rate_after": round(rate_w2 / principal_after_sum, 6) if principal_after_sum > 0 else 0.0,
        },
        "deals": rows,
        "deals_total": deals_total,
    }


def _classify(pair: DealPair, date_after: str) -> Iterator[tuple[str, int, float | None, float | None]]:
    """What happened to every deal between the states; for continuing ones also their expected balance."""
    for d1, d2 in pair.pairs():
        if d1 is None:
            yield d2["deal_id"], KIND_NEW, None, None
            continue
        p_exp = expected_principal_at(d1, date_after)
        if d2 is None:
            yield d1["deal_id"], KIND_MATURED if p_exp is None else KIND_CLOSED, None, None
            continue
        p2 = _float(d2.get("current_principal_amt"))
        if p_exp is None:
            p_exp = p2
        prepaid = abs(p2 - p_exp) > max(1.0, 0.001 * max(p_exp, 1.0))
        rate, terms = _changed_categories(d1, d2)
        kind = PREPAID * prepaid + RATE * rate + TERMS * terms
        yield d1["deal_id"], kind, p_exp, (p2 / p_exp) if p_exp > 0 else 1.0


def decompose_two_portfolios(
    pair: DealPair,
    date_before: str,
    date_after: str,
    curves_before: ScenarioCurves,
    curves_after: ScenarioCurves,
    calculator: Calculator,
    curve_service: CurveService,
    currency: str = "RUB",
    prepayment_cfg: dict[str, Any] | None = None,
    split_curve: bool = False,
    metrics: tuple[str, ...] = ("ec", "npv_base"),
    sample_ids: list[str] | None = None,
    progress: Callable[[str, float], None] | None = None,
) -> dict[str, Any]:
    """Exact 8-factor Shapley decomposition + deal-level diff for two distinct portfolio snapshots."""
    step = progress or (lambda _s, _p: None)
    factors = list(TWO_PORTFOLIO_SPLIT_FACTORS if split_curve else TWO_PORTFOLIO_FACTORS)
    curve_factors = list(CURVE_BUCKETS) if split_curve else [MARKET_CURVE]

    curve_map: dict[frozenset[str], str] = {}
    curve_sets: CurveSets = []
    curve_subsets = [
        frozenset(c) for k in range(len(curve_factors) + 1) for c in combinations(curve_factors, k)
    ]
    for cs in curve_subsets:
        cname = "+".join(sorted(cs)) or "start"
        curve_map[cs] = cname
        if not cs:
            sc = curves_before
        elif len(cs) == len(curve_factors):
            sc = curves_after
        else:
            blended_base = blend(curves_before.base, curves_after.base, set(cs))
            sc = curve_service.shock(blended_base)
        curve_sets.append((cname, sc.all()))

    # Group continuing deals by what changed (prepayment, rate, terms): every group needs only
    # the counterfactual states of its own changes.
    pair.classify(_classify(pair, date_after))
    kinds = pair.kinds()
    continuing = [k for k in kinds if k < KIND_MATURED]

    if pair.total() <= MAX_DEAL_VALUES:
        wanted = set(pair.ids())
    else:
        # every kind of change is represented; unchanged deals come only from the sample
        wanted = set(sample_ids or [])
        for kind in kinds:
            if kind != 0:
                wanted.update(pair.kind_ids(kind, DIFF_SAMPLE))

    def value(groups: Iterable[tuple[int, Iterable[DealRecord]]], as_of: str,
              keep_cashflows: bool = False) -> _PortfolioResult:
        return _value_portfolio(calculator, groups, as_of, curve_sets, currency, prepayment_cfg, wanted,
                                keep_cashflows)

    # The two portfolios themselves are the states "nothing happened" and "everything happened" of
    # all deals. One portfolio is open at a time: the calculator holds only a few of them.
    step("Valuing base portfolio (P1)", 0.25)
    p1 = value(((k, pair.state_of_kind(pair.BEFORE, k)) for k in kinds if k != KIND_NEW), date_before, True)
    step("Valuing comparison portfolio (P2)", 0.45)
    p2 = value(((k, pair.state_of_kind(pair.AFTER, k)) for k in kinds if k not in (KIND_MATURED, KIND_CLOSED)),
               date_after, True)

    # What lies between: (passage of time, changes that happened) -> kinds of deals that have such a state.
    between: dict[tuple[bool, int], list[int]] = {}
    for time in (False, True):
        for active in range(PREPAID + RATE + TERMS + 1):
            if with_state := [k for k in continuing if active & ~k == 0 and active != (k if time else 0)]:
                between[time, active] = with_state

    states: dict[tuple[bool, int], _PortfolioResult] = {}
    for idx, ((time, active), with_state) in enumerate(between.items(), start=1):
        step(f"Valuing counterfactual state {idx}/{len(between)}", 0.62 + 0.14 * idx / len(between))
        states[time, active] = value(
            ((k, (_state_deal(d1, d2, date_after, p_exp, alpha, k, time, active)
                  for d1, d2, p_exp, alpha in pair.of_kind(k))) for k in with_state),
            date_after if time else date_before,
        )

    def _state(kind: int, time: bool, happened: int) -> _GroupResult:
        active = happened & kind
        if not time and not active:
            source = p1
        elif time and active == kind:
            source = p2
        else:
            source = states[time, active]
        return source.groups.get(kind, _GroupResult())

    def _sources(c: frozenset[str]) -> list[_GroupResult]:
        """Where the values of every group of deals come from in coalition `c`."""
        happened = PREPAID * (PREPAYMENT in c) + RATE * (RATE_CHANGE in c) + TERMS * (MATURITY_CHANGE in c)
        out = [_state(k, SCHEDULED_AMORT in c, happened) for k in continuing]
        if MATURED not in c:
            out.append(p1.groups.get(KIND_MATURED, _GroupResult()))
        if CLOSED not in c:
            out.append(p1.groups.get(KIND_CLOSED, _GroupResult()))
        if NEW in c:
            out.append(p2.groups.get(KIND_NEW, _GroupResult()))
        return out

    # Assemble exact coalition Valuation for every coalition S subset of factors.
    coalitions = [frozenset(c) for k in range(len(factors) + 1) for c in combinations(factors, k)]
    curve_idx = {name: i for i, (name, _) in enumerate(curve_sets)}
    scenarios = list(curve_sets[0][1])

    coalition_vals: dict[frozenset[str], Valuation] = {}
    for c in coalitions:
        c_curve = frozenset(f for f in c if f in curve_factors)
        cname = curve_map[c_curve]

        tot = {s: 0.0 for s in scenarios}
        for g in _sources(c):
            _add_totals(tot, g.totals.get(cname, {}))

        as_of = date_after if SCHEDULED_AMORT in c else date_before
        c_date = date_after if c_curve else date_before
        coalition_vals[c] = Valuation(report_date=as_of, curve_date=c_date, npv=tot)

    empty, full = frozenset(), frozenset(factors)
    val_start = coalition_vals[empty]
    val_end = coalition_vals[full]

    def _collect_deal_npvs(c: frozenset[str], all_scenarios: bool = False) -> dict[str, Any]:
        c_curve = frozenset(f for f in c if f in curve_factors)
        ci = curve_idx[curve_map[c_curve]]
        out: dict[str, Any] = {}
        for g in _sources(c):
            for did, dv in g.deals.items():
                if ci < len(dv.npv):
                    out[did] = dv.npv[ci] if all_scenarios else dv.npv[ci].get(BASE, 0.0)
        return out

    npv_before_all = _collect_deal_npvs(empty, all_scenarios=True)
    npv_after_all = _collect_deal_npvs(full, all_scenarios=True)

    val_start_full = Valuation(
        report_date=date_before,
        curve_date=date_before,
        npv=val_start.npv,
        deal_npv=npv_before_all,
        failed=p1.failures,
    )
    val_end_full = Valuation(
        report_date=date_after,
        curve_date=date_after,
        npv=val_end.npv,
        deal_npv=npv_after_all,
        failed=p2.failures,
    )

    step("Computing exact 8-factor Shapley attribution and deal diff", 0.78)
    deal_diff = build_deal_diff(
        pair.pairs(),
        date_before,
        date_after,
        npv_before_all,
        npv_after_all,
        val_start_full.worst_scenario,
        val_end_full.worst_scenario,
    )

    decomposition: dict[str, Any] = {
        "from": date_before,
        "to": date_after,
        "factors": [{"id": f, "label": TWO_PORTFOLIO_LABELS[f]} for f in factors],
        "metrics": {},
        "evaluations": len(coalition_vals),
    }
    for metric in metrics:
        phi, inter, _ = exact_shapley(factors, lambda s, m=metric: coalition_vals[s].metric(m))
        before = val_start.metric(metric)
        after = val_end.metric(metric)
        change = after - before
        explained = sum(phi.values())
        oat = {f: coalition_vals[frozenset({f})].metric(metric) - before for f in factors}
        oat_sum = sum(oat.values())
        decomposition["metrics"][metric] = {
            "before": before,
            "after": after,
            "change": change,
            "contributions": [
                {"factor": f, "shapley": phi[f], "one_at_a_time": oat[f]} for f in factors
            ],
            "interactions": sorted(
                ({"factors": [a, b], "value": v} for (a, b), v in inter.items()),
                key=lambda x: -abs(x["value"]),
            ),
            "explained": explained,
            "residual": change - explained,
            "explained_share": explained / change if abs(change) > 1e-9 else 1.0,
            "linear_baseline": {
                "sum": oat_sum,
                "residual": change - oat_sum,
                "unexplained_share": (change - oat_sum) / change if abs(change) > 1e-9 else 0.0,
            },
        }
        if metric == "ec":
            decomposition["metrics"][metric]["worst_scenario_by_coalition"] = {
                "+".join(sorted(s)) or "start": coalition_vals[s].worst_scenario for s in coalitions
            }

    top_rows = deal_diff["deals"][:TOP_DEALS]
    top_ids = {r["deal_id"] for r in top_rows}
    deal_coalition_base: dict[frozenset[str], dict[str, float]] = {}
    for c in coalitions:
        base_map = _collect_deal_npvs(c, all_scenarios=False)
        deal_coalition_base[c] = {did: base_map.get(did, 0.0) for did in top_ids}

    top_deals_out = []
    for row in top_rows:
        did = row["deal_id"]
        phi_d, _, _ = exact_shapley(factors, lambda s, d=did: deal_coalition_base[s].get(d, 0.0))
        top_deals_out.append({
            "deal_id": did,
            "status": row["status"],
            "before": row["npv_base_before"],
            "after": row["npv_base_after"],
            "change": row["npv_base_change"],
            "contributions": {f: phi_d[f] for f in factors},
            "diff": {
                "principal_before": row["principal_before"],
                "principal_expected": row["principal_expected"],
                "principal_after": row["principal_after"],
                "prepayment_amount": row["prepayment_amount"],
                "rate_before": row["rate_before"],
                "rate_after": row["rate_after"],
                "rate_change_bp": row["rate_change_bp"],
                "maturity_shift_months": row["maturity_shift_months"],
                "changed_fields": row["changed_fields"],
            },
        })
    decomposition["deals"] = top_deals_out

    return {
        "valuation_before": val_start_full,
        "valuation_after": val_end_full,
        "valued_before": p1.valued,
        "valued_after": p2.valued,
        "failed_total": p1.failed_total + p2.failed_total,
        "cashflows": [{"date": date_before, "id": p1.cashflows}, {"date": date_after, "id": p2.cashflows}],
        "decomposition": decomposition,
        "deal_diff": deal_diff,
        "counts": {
            "matured": kinds.get(KIND_MATURED, 0),
            "closed": kinds.get(KIND_CLOSED, 0),
            "new": kinds.get(KIND_NEW, 0),
            "continuing_static": kinds.get(0, 0),
            "continuing_changed": sum(n for k, n in kinds.items() if 0 < k < KIND_MATURED),
        },
    }

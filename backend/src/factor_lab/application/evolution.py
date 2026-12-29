"""Portfolio evolution generator: builds a realistic future state P2 from an existing portfolio P1.

Starting from an existing portfolio on `report_date`, advances it by `months` (or to `target_date`):
- Deals maturing on or before `target_date` expire naturally.
- Up to `close_share` of remaining deals close early (removed from P2).
- Up to `new_share` of new deals are originated between `t1` and `t2` (fresh deal_ids).
  By default `close_share = 0.005` and `new_share = 0.005` (<= 1% composition turnover).
- Unchanged continuing deals follow their contractual amortisation schedule (`roll_deal_scheduled`).
- `prepay_share` of continuing deals experience partial unscheduled prepayment (principal below expected).
- `rate_change_share` of continuing deals receive a contractual rate modification (refinancing / reset).
"""

from __future__ import annotations

import math
import random
from array import array
from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from ..domain.portfolio import DealRecord, roll_deal_scheduled
from .generator import COLUMNS, EARLIEST_FLOAT, Range, _money, _rate, add_months


@dataclass
class EvolutionParams:
    months: int = 3
    target_date: str | None = None
    # Default composition turnover: 0.5% closed + 0.5% new <= 1% total composition change.
    close_share: float = 0.005
    new_share: float = 0.005
    # Partial unscheduled prepayment among continuing deals (balance < expected schedule).
    prepay_share: float = 0.08
    prepay_fraction: Range = field(default_factory=lambda: Range(0.05, 0.35))
    # Contractual rate change among continuing deals (basis points).
    rate_change_share: float = 0.05
    rate_delta_bp: Range = field(default_factory=lambda: Range(-200.0, 200.0))
    # Maturity restructuring among continuing deals (months shift).
    maturity_change_share: float = 0.03
    maturity_shift_months: Range = field(default_factory=lambda: Range(-12.0, 24.0))
    seed: int = 42

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EvolutionParams":
        d = dict(data)
        for key in ("prepay_fraction", "rate_delta_bp", "maturity_shift_months"):
            if key in d and not isinstance(d[key], Range):
                d[key] = Range(**d[key])
        params = cls(**d)
        params.validate()
        return params

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def validate(self) -> None:
        if not 1 <= self.months <= 60:
            raise ValueError("months: must be between 1 and 60")
        if self.target_date is not None:
            date.fromisoformat(self.target_date)
        for name, val in (
            ("close_share", self.close_share),
            ("new_share", self.new_share),
            ("prepay_share", self.prepay_share),
            ("rate_change_share", self.rate_change_share),
            ("maturity_change_share", self.maturity_change_share),
        ):
            if not (0.0 <= val <= 0.5 and math.isfinite(val)):
                raise ValueError(f"{name}: must be between 0 and 0.5")
        if self.close_share + self.new_share > 0.5:
            raise ValueError("close_share + new_share must not exceed 0.5")
        if not (0.0 <= self.prepay_fraction.min <= self.prepay_fraction.max <= 0.95):
            raise ValueError("prepay_fraction: need 0 <= min <= max <= 0.95")
        if not (-1000.0 <= self.rate_delta_bp.min <= self.rate_delta_bp.max <= 1000.0):
            raise ValueError("rate_delta_bp: need -1000 <= min <= max <= 1000")
        if not (-120.0 <= self.maturity_shift_months.min <= self.maturity_shift_months.max <= 180.0):
            raise ValueError("maturity_shift_months: need -120 <= min <= max <= 180")


@dataclass(frozen=True)
class _NewDeal:
    """Random part of an originated deal, drawn before its template is read."""

    template: int  # position among the continuing deals (or the source, when none continue)
    start_day: int
    term: float
    amount: float
    rate_shift: float


def _new_deal_from_template(template: DealRecord, new_id: int, t1: date, t2: date, draw: _NewDeal) -> DealRecord:
    """Builds a valid newly originated deal on `t2` styled after an existing portfolio deal."""
    d = dict(template)
    start = t1 + timedelta(days=draw.start_day)
    if (d.get("rate_type_cd") or "").upper() == "FLOAT" and start < EARLIEST_FLOAT:
        start = max(EARLIEST_FLOAT, t1)
        start = min(start, t2)

    orig_start = date.fromisoformat((template.get("deal_dttm") or template["report_dttm"])[:10])
    orig_mat = date.fromisoformat(template["maturity_dttm"][:10])
    orig_term_days = max(180, (orig_mat - orig_start).days)
    new_term_days = max(90, round(orig_term_days * draw.term))
    maturity = start + timedelta(days=new_term_days)
    if maturity <= t2 + timedelta(days=30):
        maturity = t2 + timedelta(days=max(90, new_term_days))

    base_principal = float(template.get("start_principal_amt") or template.get("current_principal_amt") or 1_000_000)
    principal = max(10_000.0, round(base_principal * draw.amount, 2))
    day = start.day if start.day <= 28 else -1

    d["deal_id"] = str(new_id)
    d["report_dttm"] = t2.isoformat()
    if (d.get("deal_report_dttm") or "").strip():
        d["deal_report_dttm"] = t2.isoformat()
    d["deal_dttm"] = start.isoformat()
    d["maturity_dttm"] = maturity.isoformat()
    d["start_principal_amt"] = _money(principal)
    d["current_principal_amt"] = _money(principal)

    if (d.get("interest_payment_rule_start_dttm") or "").strip():
        d["interest_payment_rule_start_dttm"] = start.isoformat()
    if (d.get("interest_payment_rule_day_num") or "").strip():
        d["interest_payment_rule_day_num"] = str(day)
    if (d.get("regular_payment_rule_start_dttm") or "").strip():
        d["regular_payment_rule_start_dttm"] = start.isoformat()
    if (d.get("regular_payment_rule_day_num") or "").strip():
        d["regular_payment_rule_day_num"] = str(day)
    if (d.get("repricing_rule_start_dttm") or "").strip():
        d["repricing_rule_start_dttm"] = start.isoformat()
    if (d.get("sub_payment_rule_start_dttm") or "").strip():
        d["sub_payment_rule_start_dttm"] = start.isoformat()
    if (d.get("sub_repricing_rule_start_dttm") or "").strip():
        d["sub_repricing_rule_start_dttm"] = start.isoformat()

    rate = float(template.get("interest_rate") or 0.1) + draw.rate_shift
    if (d.get("rate_type_cd") or "").upper() == "FLOAT":
        rate = max(-0.02, min(0.25, rate))
    else:
        rate = max(0.005, min(0.50, rate))
    d["interest_rate"] = _rate(rate)

    # Clear explicit point schedules & accrued interest so cfcalc generates clean schedules.
    for col in (
        "accrued_interest",
        "interest_payment",
        "principal_payment",
        "repricing_dttm_schedule",
        "repricing_dttm_rate_schedule",
        "repricing_dttm_rate_schedule_fixed",
    ):
        d.pop(col, None)
    return d


class Evolution:
    """Plan of the changes from P1 to P2; `deals()` then streams P2.

    The source is read twice (once to plan, once to write), so the portfolio is never held in
    memory: the plan keeps a few numbers per deal and the changes themselves.
    """

    def __init__(self, source: Callable[[], Iterable[DealRecord]], params: EvolutionParams):
        params.validate()
        self._source = source
        rng = random.Random(params.seed)

        # Roll every deal along its contractual schedule; naturally matured deals drop out.
        balance, rate, maturity = array("d"), array("d"), array("l")
        floating, scheduled = bytearray(), bytearray()
        n_base = max_id = 0
        t1_str = ""
        for deal in source():
            n_base += 1
            report = (deal.get("report_dttm") or "")[:10]
            if not t1_str and report:
                t1_str = report
                self._t1 = date.fromisoformat(t1_str)
                self._t2 = (date.fromisoformat(params.target_date) if params.target_date
                            else add_months(self._t1, params.months))
                if self._t2 <= self._t1:
                    raise ValueError(
                        f"target_date {self._t2.isoformat()} must be after source report_date {t1_str}")
            if not report or report != t1_str:
                raise ValueError("source portfolio must have a single report_dttm")
            raw_id = deal.get("deal_id", "")
            if raw_id.isdigit():
                max_id = max(max_id, int(raw_id))
            rolled = roll_deal_scheduled(deal, self._t2.isoformat())
            if rolled is None:
                continue
            balance.append(float(rolled.get("current_principal_amt") or 0.0))
            rate.append(float(rolled.get("interest_rate") or 0.0))
            maturity.append(date.fromisoformat(rolled["maturity_dttm"][:10]).toordinal())
            floating.append((rolled.get("rate_type_cd") or "").upper() == "FLOAT")
            scheduled.append(bool((rolled.get("principal_payment") or "").strip()))
        if n_base == 0:
            raise ValueError("source portfolio has no deals")
        t2 = self._t2

        # Early full closures (composition churn out).
        n_alive = len(balance)
        n_close = min(n_alive, int(math.floor(n_base * params.close_share + 1e-12)))
        if params.close_share > 0 and n_close == 0 and n_alive >= 2 and n_base * params.close_share >= 0.5:
            n_close = 1
        self._closed = set(rng.sample(range(n_alive), n_close)) if n_close > 0 else set()
        # position among the continuing deals -> position among the rolled ones
        position = np.delete(np.arange(n_alive), list(self._closed)) if self._closed else np.arange(n_alive)
        n_cont = len(position)

        def pick(share: float) -> set[int]:
            n = min(n_cont, round(n_cont * share))
            return set(rng.sample(range(n_cont), n)) if n > 0 else set()

        self._changes: dict[int, dict[str, str]] = {}

        def change(i: int, field_name: str, value: str) -> None:
            self._changes.setdefault(i, {})[field_name] = value

        # Partial unscheduled prepayment. Explicit principal schedules stay as they are.
        prepaid_count = 0
        prepaid_total = 0.0
        for i in pick(params.prepay_share):
            at = position[i]
            expected = balance[at]
            if scheduled[at] or expected <= 100.0:
                continue
            frac = rng.uniform(params.prepay_fraction.min, params.prepay_fraction.max)
            if frac <= 0:
                continue
            new_bal = max(100.0, round(expected * (1.0 - frac), 2))
            if new_bal < expected - 0.01:
                change(i, "current_principal_amt", _money(new_bal))
                prepaid_count += 1
                prepaid_total += expected - new_bal

        # Contractual rate changes.
        rate_changed_count = 0
        for i in pick(params.rate_change_share):
            at = position[i]
            old_rate = rate[at]
            delta_bp = rng.uniform(params.rate_delta_bp.min, params.rate_delta_bp.max)
            if abs(delta_bp) < 5.0:
                delta_bp = math.copysign(25.0, delta_bp or 1.0)
            new_rate = old_rate + delta_bp / 10_000.0
            new_rate = max(-0.02, min(0.25, new_rate)) if floating[at] else max(0.005, min(0.50, new_rate))
            if abs(new_rate - old_rate) >= 1e-5:
                change(i, "interest_rate", _rate(new_rate))
                rate_changed_count += 1

        # Maturity restructuring (extension or shortening).
        maturity_changed_count = 0
        min_allowed_mat = t2 + timedelta(days=60)
        for i in pick(params.maturity_change_share):
            at = position[i]
            if scheduled[at]:
                continue
            old_mat = date.fromordinal(maturity[at])
            shift_m = round(rng.uniform(params.maturity_shift_months.min, params.maturity_shift_months.max))
            if shift_m == 0:
                shift_m = 6
            new_mat = add_months(old_mat, shift_m)
            if new_mat < min_allowed_mat:
                new_mat = add_months(old_mat, abs(shift_m) or 6)
            if new_mat != old_mat and new_mat >= min_allowed_mat:
                change(i, "maturity_dttm", new_mat.isoformat())
                maturity_changed_count += 1

        # New deal originations (composition churn in).
        n_new = int(math.floor(n_base * params.new_share + 1e-12))
        if params.new_share > 0 and n_new == 0 and n_base * params.new_share >= 0.5:
            n_new = 1
        self._from_source = n_cont == 0
        templates = range(n_cont or n_base)
        span_days = max(1, (t2 - self._t1).days)
        self._new = [
            _NewDeal(rng.choice(templates), rng.randint(1, span_days), rng.uniform(0.75, 1.25),
                     rng.uniform(0.7, 1.3), rng.uniform(-0.005, 0.005))
            for _ in range(n_new)
        ]
        self._max_id = max_id

        self.summary: dict[str, Any] = {
            "report_date_from": t1_str,
            "report_date_to": t2.isoformat(),
            "months": params.months,
            "base_deals": n_base,
            "matured_deals": n_base - n_alive,
            "closed_deals": n_close,
            "continuing_deals": n_cont,
            "new_deals": n_new,
            "final_deals": n_cont + n_new,
            "prepaid_deals": prepaid_count,
            "prepaid_principal": round(prepaid_total, 2),
            "rate_changed_deals": rate_changed_count,
            "maturity_changed_deals": maturity_changed_count,
            "turnover_share": round((n_close + n_new) / max(n_base, 1), 6),
        }

    def deals(self) -> Iterator[DealRecord]:
        """P2: the continuing deals in source order, then the new ones."""
        wanted = {n.template for n in self._new}
        templates: dict[int, DealRecord] = {}
        t2_str = self._t2.isoformat()
        alive = continuing = 0
        for at, deal in enumerate(self._source()):
            if self._from_source and at in wanted:
                templates[at] = deal
            rolled = roll_deal_scheduled(deal, t2_str)
            if rolled is None:
                continue
            alive += 1
            if alive - 1 in self._closed:
                continue
            rolled.update(self._changes.get(continuing, {}))
            if not self._from_source and continuing in wanted:
                templates[continuing] = dict(rolled)
            continuing += 1
            yield rolled
        for k, new in enumerate(self._new, start=1):
            yield _new_deal_from_template(templates[new.template], self._max_id + k, self._t1, self._t2, new)


def evolve_deals(
    source_deals: Iterable[DealRecord],
    params: EvolutionParams,
) -> tuple[list[DealRecord], dict[str, Any]]:
    """Evolved portfolio as a list, for small portfolios already in memory."""
    base = list(source_deals)
    evolution = Evolution(lambda: base, params)
    return list(evolution.deals()), evolution.summary


def evolve_to_csv(
    source: Callable[[], Iterable[DealRecord]],
    params: EvolutionParams,
    out: Path,
    progress: Callable[[int], None] | None = None,
) -> tuple[int, dict[str, Any]]:
    """Writes evolved portfolio deals to `out` in `deals.csv` format and returns (bytes, summary).

    `source` starts a new pass over the deals each time it is called.
    """
    evolution = Evolution(source, params)
    total = evolution.summary["final_deals"]
    tmp = out.with_suffix(out.suffix + ".part")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tmp.open("w", encoding="utf-8", newline="") as f:
        f.write(";".join(COLUMNS) + "\n")
        for idx, deal in enumerate(evolution.deals(), start=1):
            f.write(";".join([deal.get(col, "") for col in COLUMNS]) + "\n")
            if progress and (idx % 5000 == 0 or idx == total):
                progress(idx)
    tmp.replace(out)
    return out.stat().st_size, evolution.summary

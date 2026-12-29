"""Cash flows of a portfolio without a run."""

import time

import pytest

from factor_lab.application.portfolio_cashflows import PortfolioCashflows


def deal(i, currency="RUB", day="2022-08-31"):
    return {"deal_id": str(i), "currency_id": currency, "report_dttm": day}


class Source:
    def __init__(self, deals):
        self.deals, self.v = deals, 1

    def batches(self, size):
        for i in range(0, len(self.deals), 2):
            yield self.deals[i:i + 2]

    def summary(self):
        return {"count": len(self.deals)}

    def version(self):
        return self.v

    def describe(self):
        return "test"


class Calculator:
    """One session at a time is enough here: it is its own session."""

    def __init__(self, stored="abc"):
        self.stored, self.opened, self.closed = stored, [], 0
        self.uploaded, self.sealed = [], []

    def open_portfolio(self, prepayment=None, keep_cashflows=True):
        self.opened.append(prepayment)
        return self

    def upload(self, deals, currency, group=None):
        self.uploaded += [d["deal_id"] for d in deals]
        return {"accepted": len(deals), "rejected_total": 1, "rejected": []}

    def seal(self, dates):
        self.sealed.append(dates)
        return {"cashflows": self.stored, "failed_total": 2}

    def close(self):
        self.closed += 1


def finished(service, job):
    for _ in range(400):
        state = service.get(job["job"])
        if state["status"] != "running":
            return state
        time.sleep(0.005)
    raise AssertionError("the job did not end")


def test_builds_cash_flows_of_the_currency():
    calc = Calculator()
    service = PortfolioCashflows(calc)
    state = finished(service, service.start(Source([deal(1), deal(2, "USD"), deal(3)]), prepayment=False))
    assert (state["status"], state["cashflows"], state["progress"]) == ("done", "abc", 1.0)
    assert state["excluded"] == 4  # one rejected in each of two batches, two without a schedule
    assert sorted(calc.uploaded) == ["1", "3"]
    assert calc.sealed == [["2022-08-31"]]
    assert calc.opened == [{"enabled": False, "rates": {}}]
    assert calc.closed == 1


def test_same_portfolio_is_calculated_once():
    calc, source = Calculator(), Source([deal(1)])
    service = PortfolioCashflows(calc)
    first = finished(service, service.start(source))
    assert service.start(source) == first
    again = [service.start(source, refresh=True), service.start(source, prepayment=False)]
    source.v = 2
    again.append(service.start(source))
    assert len({first["job"], *(finished(service, j)["job"] for j in again if service.get(j["job"]))}) == 4
    assert len(calc.opened) == 4


@pytest.mark.parametrize("deals, stored, message", [
    ([deal(1, "USD")], "abc", "no RUB deals"),
    ([deal(1), deal(2, day="2022-09-30")], "abc", "one report date"),
    ([deal(1)], None, "could not be saved"),
])
def test_failure_is_reported_and_can_be_retried(deals, stored, message):
    calc, source = Calculator(stored), Source(deals)
    service = PortfolioCashflows(calc)
    state = finished(service, service.start(source))
    assert state["status"] == "failed" and message in state["error"]
    assert calc.closed == 1
    assert service.start(source)["job"] != state["job"]

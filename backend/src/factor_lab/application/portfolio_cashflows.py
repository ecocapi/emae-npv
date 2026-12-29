"""Cash flows of a portfolio without a run: deals → calculator, no market curves involved."""

from __future__ import annotations

import logging
import threading
import traceback
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from typing import Any

from ..domain.portfolio import DealRecord
from .ports import Calculator, DealSource, PortfolioSession
from .upload import UPLOAD_BATCH, upload_batches

log = logging.getLogger(__name__)

MAX_JOBS = 50  # finished jobs remembered; the cash flows themselves are kept by the calculator
LOADED = 0.6  # share of the progress bar taken by the upload


@dataclass
class Job:
    job: str
    status: str = "running"  # running | done | failed
    stage: str = "Loading deals"
    progress: float = 0.0
    cashflows: str | None = None  # id of the stored cash flows in the calculator
    excluded: int = 0  # deals of the currency the calculator could not take or schedule
    error: str | None = None


class PortfolioCashflows:
    """Builds the cash flows of a deal source in the background, one portfolio at a time.

    The same source with the same settings is calculated once; a failed job is started anew.
    """

    def __init__(self, calculator: Calculator, currency: str = "RUB"):
        self.calculator = calculator
        self.currency = currency
        self._jobs: dict[tuple, Job] = {}
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cashflows")

    def start(self, source: DealSource, prepayment: bool = True, refresh: bool = False) -> dict[str, Any]:
        """The job of this portfolio; `refresh` recalculates cash flows that are no longer stored."""
        key = (source.describe(), source.version(), prepayment)
        with self._lock:
            job = self._jobs.get(key)
            if job is None or job.status == "failed" or (refresh and job.status == "done"):
                self._jobs.pop(key, None)
                self._forget_old()
                job = self._jobs[key] = Job(uuid.uuid4().hex)
                self._pool.submit(self._run, job, source, prepayment)
            return asdict(job)

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            return next((asdict(j) for j in self._jobs.values() if j.job == job_id), None)

    def _forget_old(self) -> None:
        finished = [k for k, j in self._jobs.items() if j.status != "running"]
        for k in finished[:max(0, len(self._jobs) - MAX_JOBS + 1)]:
            del self._jobs[k]

    def _update(self, job: Job, **changes: Any) -> None:
        with self._lock:
            for name, value in changes.items():
                setattr(job, name, value)

    def _run(self, job: Job, source: DealSource, prepayment: bool) -> None:
        try:
            session = self.calculator.open_portfolio({"enabled": prepayment, "rates": {}})
            try:
                cashflows, excluded = self._calculate(session, job, source)
            finally:
                session.close()
            self._update(job, status="done", progress=1.0, cashflows=cashflows, excluded=excluded)
        except Exception as exc:  # the job must always end in a terminal state
            log.error("cashflows_failed job=%s: %s\n%s", job.job, exc, traceback.format_exc())
            self._update(job, status="failed", error=str(exc))

    def _calculate(self, session: PortfolioSession, job: Job, source: DealSource) -> tuple[str, int]:
        total = max(1, source.summary()["count"])
        report_dates: set[str] = set()

        def batches() -> Iterator[list[DealRecord]]:
            read = 0
            for batch in source.batches(UPLOAD_BATCH):
                read += len(batch)
                mine = [d for d in batch if d.get("currency_id", "").upper() == self.currency]
                report_dates.update(d.get("report_dttm", "")[:10] for d in mine)
                if mine:
                    yield mine
                self._update(job, progress=LOADED * min(1.0, read / total))

        answers = upload_batches(session, batches(), self.currency)
        if not answers:
            raise ValueError(f"no {self.currency} deals in the source")
        if len(report_dates) != 1:
            raise ValueError("source deals must share one report date")
        self._update(job, stage="Calculating payments", progress=LOADED)
        sealed = session.seal(sorted(report_dates))
        if not sealed.get("cashflows"):
            raise RuntimeError("cash flows could not be saved, try later")
        return sealed["cashflows"], sum(r["rejected_total"] for r in answers) + sealed["failed_total"]

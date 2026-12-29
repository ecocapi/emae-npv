"""Deals → calculator in JSON batches, a few requests in flight at once."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from itertools import islice
from typing import Any

from ..domain.portfolio import DealRecord
from .ports import PortfolioSession

UPLOAD_BATCH = 5_000  # deals per JSON request to the calculator (~3 MB); batches in flight set the peak memory
UPLOAD_PARALLEL = 4  # upload requests in flight at once


def in_batches(deals: Iterable[DealRecord]) -> Iterator[list[DealRecord]]:
    deals = iter(deals)
    while batch := list(islice(deals, UPLOAD_BATCH)):
        yield batch


def upload_batches(session: PortfolioSession, batches: Iterable[list[DealRecord]],
                   currency: str, group: str | None = None) -> list[dict[str, Any]]:
    """Uploads the batches and returns the calculator's answers in the order of the batches.

    `batches` is read only in the calling thread and only a few batches ahead of the calculator.
    An error is raised after the requests already running have ended, so the session can be closed.
    """
    batches = iter(batches)
    head = list(islice(batches, 2))
    if len(head) < 2:  # nothing to overlap: no threads
        return [session.upload(batch, currency, group) for batch in head]

    answers: list[dict[str, Any]] = []
    in_flight: deque[Future] = deque()
    pool = ThreadPoolExecutor(UPLOAD_PARALLEL, thread_name_prefix="upload")
    try:
        while batch := head.pop(0) if head else next(batches, None):
            in_flight.append(pool.submit(session.upload, batch, currency, group))
            # one more than there are threads: the next request is ready when a thread frees up
            while len(in_flight) > UPLOAD_PARALLEL:
                answers.append(in_flight.popleft().result())
        answers += [f.result() for f in in_flight]
    finally:
        pool.shutdown(cancel_futures=True)
    return answers

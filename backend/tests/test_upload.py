"""Batched upload of deals to the calculator."""

import threading
import time

import pytest

from factor_lab.application import upload
from factor_lab.application.upload import UPLOAD_PARALLEL, in_batches, upload_batches


class Session:
    """Answers with the batch it got; `delay` and `fail` are keyed by the first deal id."""

    def __init__(self, delay=None, fail=()):
        self.delay, self.fail = delay or {}, fail
        self.lock = threading.Lock()
        self.started, self.threads = [], set()
        self.running = self.peak = 0

    def upload(self, deals, currency, group=None):
        first = deals[0]["deal_id"]
        with self.lock:
            self.started.append(first)
            self.threads.add(threading.get_ident())
            self.running += 1
            self.peak = max(self.peak, self.running)
        try:
            time.sleep(self.delay.get(first, 0.005))
            if first in self.fail:
                raise RuntimeError(f"batch {first}")
            return {"accepted": len(deals), "first": first}
        finally:
            with self.lock:
                self.running -= 1


def batches(n):
    return [[{"deal_id": str(i)}] for i in range(n)]


def test_splits_deals_into_batches(monkeypatch):
    monkeypatch.setattr(upload, "UPLOAD_BATCH", 2)
    assert [len(b) for b in in_batches({"deal_id": str(i)} for i in range(5))] == [2, 2, 1]
    assert list(in_batches([])) == []


def test_answers_come_in_the_order_of_batches():
    session = Session(delay={"0": 0.05, "3": 0.03})
    assert [r["first"] for r in upload_batches(session, batches(12), "RUB")] == [str(i) for i in range(12)]


def test_single_batch_is_sent_from_the_calling_thread():
    session = Session()
    assert upload_batches(session, [], "RUB") == []
    assert len(upload_batches(session, batches(1), "RUB")) == 1
    assert session.threads == {threading.get_ident()}


def test_requests_and_read_ahead_are_bounded():
    session, readers, ahead = Session(), set(), []

    def source():
        for i, batch in enumerate(batches(30)):
            readers.add(threading.get_ident())
            with session.lock:
                ahead.append(i + 1 - (len(session.started) - session.running))
            yield batch

    assert len(upload_batches(session, source(), "RUB")) == 30
    assert 1 < session.peak <= UPLOAD_PARALLEL
    assert max(ahead) <= UPLOAD_PARALLEL + 1  # unsettled ones and the one just read
    assert readers == {threading.get_ident()}


def test_first_failed_batch_is_raised_and_nothing_runs_after():
    # batch 2 fails before batch 1 does, the error of batch 1 is still the one reported
    session = Session(delay={"1": 0.05, "2": 0.0}, fail={"1", "2"})
    with pytest.raises(RuntimeError, match="batch 1"):
        upload_batches(session, batches(50), "RUB")
    sent = len(session.started)
    assert session.running == 0 and sent < 50
    time.sleep(0.03)
    assert len(session.started) == sent


def test_error_of_the_source_waits_for_running_requests():
    session = Session(delay={"0": 0.05})

    def source():
        yield from batches(3)
        raise ValueError("bad row")

    with pytest.raises(ValueError, match="bad row"):
        upload_batches(session, source(), "RUB")
    assert session.running == 0

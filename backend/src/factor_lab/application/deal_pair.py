"""Two portfolio states side by side, on disk instead of in memory.

A comparison of P1 and P2 needs both states of every deal at once, and a deal held as a
Python dict costs kilobytes. The rows go to a private temporary SQLite file (deleted on
close), which joins the states and hands deals out one by one.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable, Iterator

from ..domain.portfolio import DealRecord

SEP = "\x1f"

# What happened to a deal between the states. Continuing deals are 0..7: the bits say what
# changed besides the schedule.
PREPAID, RATE, TERMS = 1, 2, 4
MATURED, CLOSED, NEW = 8, 9, 10


class DealPair:
    BEFORE, AFTER = "p1", "p2"

    def __init__(self) -> None:
        self._db = sqlite3.connect("", isolation_level=None)
        self._columns: dict[str, int] = {}
        self._db.executescript("""
            PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF; PRAGMA cache_size=-65536;
            CREATE TABLE p1 (seq INTEGER PRIMARY KEY, id TEXT UNIQUE, row TEXT);
            CREATE TABLE p2 (seq INTEGER PRIMARY KEY, id TEXT UNIQUE, row TEXT);
            CREATE TABLE pair (seq INTEGER PRIMARY KEY, id TEXT, kind INTEGER, expected REAL, alpha REAL);
            CREATE TABLE sample (id TEXT PRIMARY KEY) WITHOUT ROWID;
        """)

    def close(self) -> None:
        self._db.close()

    def __enter__(self) -> "DealPair":
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def _pack(self, deal: DealRecord) -> str:
        for name in deal:
            if name not in self._columns:
                self._columns[name] = len(self._columns)
        return SEP.join([deal.get(name) or "" for name in self._columns])

    def _unpack(self, row: str | None) -> DealRecord | None:
        if row is None:
            return None
        return {name: value for name, value in zip(self._columns, row.split(SEP)) if value}

    def _write(self, sql: str, rows: Iterable[tuple]) -> None:
        # one transaction for all rows: a commit per row costs more than the row
        self._db.execute("BEGIN")
        self._db.executemany(sql, rows)
        self._db.execute("COMMIT")

    def load(self, state: str, deals: Iterable[DealRecord]) -> int:
        self._write(f"INSERT OR REPLACE INTO {state} (id, row) VALUES (?, ?)",
                    ((d["deal_id"], self._pack(d)) for d in deals))
        return self.count(state)

    def count(self, state: str) -> int:
        return self._db.execute(f"SELECT count(*) FROM {state}").fetchone()[0]

    def deals(self, state: str) -> Iterator[DealRecord]:
        for (row,) in self._db.execute(f"SELECT row FROM {state} ORDER BY seq"):
            yield self._unpack(row)

    def pairs(self) -> Iterator[tuple[DealRecord | None, DealRecord | None]]:
        """Every deal of either state once: P1 in its own order, then the deals only P2 has."""
        for a, b in self._db.execute("SELECT p1.row, p2.row FROM p1 LEFT JOIN p2 USING (id) ORDER BY p1.seq"):
            yield self._unpack(a), self._unpack(b)
        for (b,) in self._db.execute("SELECT row FROM p2 WHERE id NOT IN (SELECT id FROM p1) ORDER BY seq"):
            yield None, self._unpack(b)

    def total(self) -> int:
        """Distinct deals in the two states together."""
        only_after = self._db.execute("SELECT count(*) FROM p2 WHERE id NOT IN (SELECT id FROM p1)").fetchone()[0]
        return self.count(self.BEFORE) + only_after

    def ids(self) -> Iterator[str]:
        """Distinct deal ids of both states in text order."""
        for (deal_id,) in self._db.execute("SELECT id FROM p1 UNION SELECT id FROM p2 ORDER BY 1"):
            yield deal_id

    def classify(self, rows: Iterable[tuple[str, int, float | None, float | None]]) -> None:
        """Stores `(deal id, kind, expected balance, P2 balance to the expected one)`."""
        self._write("INSERT INTO pair (id, kind, expected, alpha) VALUES (?, ?, ?, ?)", rows)
        self._db.execute("CREATE INDEX pair_kind ON pair (kind)")

    def kinds(self) -> dict[int, int]:
        """Number of deals of each kind."""
        return dict(self._db.execute("SELECT kind, count(*) FROM pair GROUP BY kind ORDER BY min(seq)"))

    def kind_ids(self, kind: int, limit: int) -> list[str]:
        return [r[0] for r in self._db.execute("SELECT id FROM pair WHERE kind = ? ORDER BY seq LIMIT ?", (kind, limit))]

    def of_kind(self, kind: int) -> Iterator[tuple[DealRecord | None, DealRecord | None, float, float]]:
        for a, b, expected, alpha in self._db.execute(
            "SELECT p1.row, p2.row, expected, alpha FROM pair LEFT JOIN p1 USING (id) LEFT JOIN p2 USING (id)"
            " WHERE kind = ? ORDER BY pair.seq", (kind,)):
            yield self._unpack(a), self._unpack(b), expected, alpha

    def state_of_kind(self, state: str, kind: int) -> Iterator[DealRecord]:
        """Deals of one kind as they stand in `state`."""
        for (row,) in self._db.execute(
            f"SELECT s.row FROM pair JOIN {state} s USING (id) WHERE kind = ? ORDER BY pair.seq", (kind,)):
            yield self._unpack(row)

    def set_sample(self, ids: Iterable[str]) -> None:
        self._db.execute("DELETE FROM sample")
        self._write("INSERT INTO sample (id) VALUES (?)", ((i,) for i in ids))

    def sampled(self, state: str) -> Iterator[tuple[DealRecord, DealRecord | None]]:
        """Sampled deals of `state`, each with its other state (None where there is none)."""
        other = self.AFTER if state == self.BEFORE else self.BEFORE
        for row, pair in self._db.execute(
            f"SELECT a.row, b.row FROM {state} a JOIN sample USING (id) LEFT JOIN {other} b USING (id) ORDER BY a.seq"):
            yield self._unpack(row), self._unpack(pair)

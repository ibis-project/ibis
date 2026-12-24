from __future__ import annotations

import sqlite3
from datetime import date, datetime

import pytest

import ibis

pytestmark = pytest.mark.skipif(
    sqlite3.sqlite_version_info < (3, 46, 0),
    reason="time shift modifiers require SQLite 3.46",
)


@pytest.fixture(scope="module")
def t():
    return ibis.memtable(
        {"ts": [datetime(2024, 1, 10)], "i": [-3]},
        schema={"ts": "timestamp", "i": "int64"},
    )


@pytest.mark.parametrize(
    ("interval", "added", "subtracted"),
    [
        ({"weeks": 1}, datetime(2024, 1, 17), datetime(2024, 1, 3)),
        (
            {"milliseconds": 5},
            datetime(2024, 1, 10, 0, 0, 0, 5000),
            datetime(2024, 1, 9, 23, 59, 59, 995000),
        ),
        ({"weeks": -1}, datetime(2024, 1, 3), datetime(2024, 1, 17)),
        ({"days": -3}, datetime(2024, 1, 7), datetime(2024, 1, 13)),
        ({"hours": -3}, datetime(2024, 1, 9, 21), datetime(2024, 1, 10, 3)),
    ],
    ids=["weeks", "milliseconds", "negative-weeks", "negative-days", "negative-hours"],
)
def test_timestamp_interval_literal(con, t, interval, added, subtracted):
    interval = ibis.interval(**interval)
    assert con.execute(t.select(x=t.ts + interval)).x[0] == added
    assert con.execute(t.select(x=t.ts - interval)).x[0] == subtracted


def test_date_interval_literal(con, t):
    d = t.ts.date()
    interval = ibis.interval(weeks=2)
    result = con.to_pyarrow(t.select(add=d + interval, sub=d - interval))
    assert result.to_pylist() == [{"add": date(2024, 1, 24), "sub": date(2023, 12, 27)}]


@pytest.mark.parametrize(
    ("unit", "added", "subtracted"),
    [
        ("M", datetime(2023, 10, 10), datetime(2024, 4, 10)),
        ("W", datetime(2023, 12, 20), datetime(2024, 1, 31)),
        ("D", datetime(2024, 1, 7), datetime(2024, 1, 13)),
        ("h", datetime(2024, 1, 9, 21), datetime(2024, 1, 10, 3)),
    ],
)
def test_timestamp_negative_interval_column(con, t, unit, added, subtracted):
    interval = t.i.as_interval(unit)
    assert con.execute(t.select(x=t.ts + interval)).x[0] == added
    assert con.execute(t.select(x=t.ts - interval)).x[0] == subtracted

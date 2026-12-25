from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import date, datetime, time
from decimal import Decimal

import pandas as pd
import pytest
from packaging.version import parse as vparse

import ibis
import ibis.expr.datatypes as dt

# Test with formats 1-7 (with T, Z, and offset modifiers) from:
# https://sqlite.org/lang_datefunc.html#time_values
TIMESTAMPS = [
    "2022-01-02",
    "2022-01-02 03:04",
    "2022-01-02 03:04:05",
    "2022-01-02 03:04:05.678",
    "2022-01-02T03:04",
    "2022-01-02T03:04:05",
    "2022-01-02T03:04:05.678",
    None,
]
TIMESTAMPS_TZ = [
    "2022-01-02 03:04Z",
    "2022-01-02 03:04:05Z",
    "2022-01-02 03:04:05.678Z",
    "2022-01-02 03:04+01:00",
    "2022-01-02 03:04:05+01:00",
    "2022-01-02 03:04:05.678+01:00",
    None,
]


@pytest.fixture(scope="session")
def db(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("databases") / "formats.db")
    with closing(sqlite3.connect(path)) as con:
        con.execute("CREATE TABLE timestamps (ts TIMESTAMP)")
        con.execute("CREATE TABLE timestamps_tz (ts TIMESTAMPTZ)")
        con.execute("CREATE TABLE weird (str_col STRING, date_col ITSADATE)")
        con.execute("CREATE TABLE basic (a INTEGER, b REAL, c BOOLEAN, d BLOB)")
        con.executemany("INSERT INTO timestamps VALUES (?)", [(t,) for t in TIMESTAMPS])
        con.executemany(
            "INSERT INTO timestamps_tz VALUES (?)", [(t,) for t in TIMESTAMPS_TZ]
        )
        con.executemany(
            "INSERT INTO weird VALUES (?, ?)",
            [
                ("a", "2022-01-01"),
                ("b", "2022-01-02"),
                ("c", "2022-01-03"),
                ("d", "2022-01-04"),
            ],
        )
        con.commit()
    return path


@pytest.mark.parametrize(
    "table, data",
    [("timestamps", TIMESTAMPS), ("timestamps_tz", TIMESTAMPS_TZ)],
)
def test_timestamps(db, table, data):
    con = ibis.sqlite.connect(db)
    t = con.table(table)
    assert t.ts.type().is_timestamp()
    res = t.ts.execute()
    # the "mixed" format was added in pandas 2.0.0
    format = "mixed" if vparse(pd.__version__) >= vparse("2.0.0") else None
    stamps = pd.to_datetime(data, format=format, utc=True)
    if t.ts.type().timezone is None:
        # we're casting to timestamp without a timezone, so remove it in the
        # expected output
        stamps = stamps.tz_localize(None)
    sol = pd.Series(stamps)
    assert res.equals(sol)
    assert t.ts.to_pyarrow().to_pylist() == [
        None if pd.isna(stamp) else stamp.to_pydatetime() for stamp in stamps
    ]


def test_type_map(db):
    con = ibis.sqlite.connect(db, type_map={"STRING": dt.string, "ITSADATE": "date"})
    t = con.table("weird")
    expected_schema = ibis.schema({"str_col": "string", "date_col": "date"})
    assert t.schema() == expected_schema
    res = t.filter(t.str_col == "a").execute()
    sol = pd.DataFrame(
        {"str_col": ["a"], "date_col": pd.Series([date(2022, 1, 1)], dtype="object")}
    )
    sol["date_col"] = sol["date_col"].astype(res["date_col"].dtype)

    assert res.equals(sol)


def test_read_basic_types(db):
    con = ibis.sqlite.connect(db)
    t = con.table("basic")
    assert t.schema() == ibis.schema(
        {"a": "int64", "b": "float64", "c": "bool", "d": "binary"}
    )


@pytest.mark.parametrize(
    ("column_type", "value", "expected"),
    [
        # a float can't hold this integer
        ("DECIMAL(20, 0)", 2**53 + 1, Decimal(2**53 + 1)),
        ("TIMESTAMP", "2022-01-02 03:04:05 +01:00", datetime(2022, 1, 2, 2, 4, 5)),
        ("DATE", "2022-01-02 03:04", date(2022, 1, 2)),
        ("DATE", "", None),
        ("TIME", "03:04:05.678", time(3, 4, 5, 678000)),
        ("JSON", 1.5, "1.5"),
    ],
)
def test_to_pyarrow_value_next_to_null(column_type, value, expected):
    con = ibis.sqlite.connect()
    with con.begin() as cur:
        cur.execute(f"CREATE TABLE t (x {column_type})")
        cur.execute("INSERT INTO t VALUES (?), (NULL)", (value,))

    assert con.table("t").x.to_pyarrow().to_pylist() == [expected, None]


def test_to_pyarrow_batches_leaves_no_open_cursor():
    con = ibis.sqlite.connect()
    with con.begin() as cur:
        cur.execute("CREATE TABLE t AS SELECT 1 AS x UNION ALL SELECT 2")

    reader = con.table("t").to_pyarrow_batches(chunk_size=1)
    # sqlite can't drop a table while there is a cursor on it
    con.drop_table("t")
    assert reader.read_all()["x"].to_pylist() == [1, 2]


def test_execute_decimal_with_large_integer():
    con = ibis.sqlite.connect()
    with con.begin() as cur:
        cur.execute("CREATE TABLE t (x DECIMAL(20, 2))")
        # sqlite stores the first number as an integer and the second as a float
        cur.execute("INSERT INTO t VALUES (9007199254740993), (0.25)")

    assert con.table("t").x.execute().tolist() == [
        Decimal("9007199254740993.00"),
        Decimal("0.25"),
    ]

"""Type round-trips through the chDB backend (memtable in, Arrow out)."""

from __future__ import annotations

import datetime
from decimal import Decimal

import pandas as pd
import pyarrow as pa
import pytest

import ibis
import ibis.common.exceptions as com


@pytest.mark.parametrize(
    ("sql", "expected_type", "value"),
    [
        ("toInt8(-8)", "!int8", -8),
        ("toInt32(-320000)", "!int32", -320000),
        ("toInt64(-6400000000)", "!int64", -6400000000),
        ("toUInt64(18446744073709551615)", "!uint64", 18446744073709551615),
        ("toFloat32(0.5)", "!float32", 0.5),
        ("toFloat64(2.25)", "!float64", 2.25),
        ("true", "!boolean", True),
        ("'héllo宝'", "!string", "héllo宝"),
        ("toDate('2026-07-22')", "!date", pd.Timestamp("2026-07-22")),
        ("toDecimal64(123.4567, 4)", "!decimal(18, 4)", Decimal("123.4567")),
        ("[1, 2, 3]", "!array<!uint8>", [1, 2, 3]),
    ],
)
def test_scalar_type_roundtrip(mem, sql, expected_type, value):
    expr = mem.sql(f"SELECT {sql} AS c")
    assert expr.schema()["c"] == ibis.dtype(expected_type)
    assert mem.execute(expr)["c"].tolist() == [value]


def test_datetime_no_scale_becomes_timestamp(mem):
    # chDB emits scale-less DateTime as Arrow uint32 seconds; the converter
    # restores it to a proper timestamp.
    expr = mem.sql("SELECT toDateTime('2026-07-22 01:02:03') AS dt")
    assert expr.schema()["dt"].is_timestamp()
    assert mem.execute(expr)["dt"].tolist() == [datetime.datetime(2026, 7, 22, 1, 2, 3)]


def test_datetime64_with_timezone(mem):
    expr = mem.sql("SELECT toDateTime64('2026-07-22 01:02:03.456', 3, 'UTC') AS dt")
    got = mem.execute(expr)["dt"].tolist()[0]
    assert got == datetime.datetime(
        2026, 7, 22, 1, 2, 3, 456000, tzinfo=datetime.timezone.utc
    )


def test_nullable_roundtrip(mem):
    t = ibis.memtable(
        pa.table({"x": pa.array([1, None, 3], pa.int64()), "s": ["a", None, "c"]})
    )
    res = mem.execute(t.order_by("x"))
    assert res["x"].tolist()[0] == 1
    assert res["s"].isna().sum() == 1


def test_array_column_roundtrip(mem):
    t = ibis.memtable(pa.table({"id": [1, 2], "vals": pa.array([[1, 2, 3], [4, 5]])}))
    res = mem.execute(t.mutate(n=t.vals.length()).order_by("id"))
    assert res["n"].tolist() == [3, 2]


def test_map_type(mem):
    expr = mem.sql("SELECT map('a', 1, 'b', 2) AS m")
    assert expr.schema()["m"].is_map()
    assert mem.execute(expr)["m"].tolist()[0] == {"a": 1, "b": 2}


def test_struct_type(mem):
    expr = mem.sql("SELECT tuple(1, 'x') AS t")
    assert expr.schema()["t"] == ibis.dtype("!struct<f0: !uint8, f1: !string>")
    assert mem.to_pyarrow(expr).column("t").to_pylist() == [{"f0": 1, "f1": "x"}]


def test_array_of_structs(mem):
    expr = mem.sql("SELECT [[tuple(1, 'x')]] AS a")
    assert mem.to_pyarrow(expr).column("a").to_pylist() == [[[{"f0": 1, "f1": "x"}]]]


def test_zip_keeps_values(mem):
    t = ibis.memtable({"x": [[1, 2]], "y": [["a", "b"]]})
    result = mem.to_pyarrow(t.x.zip(t.y)).to_pylist()
    assert result == [[{"f1": 1, "f2": "a"}, {"f1": 2, "f2": "b"}]]


def test_empty_array_of_structs_with_uuid(mem):
    # pyarrow can't combine zero chunks of a struct that holds its UUID type
    uuid = "00000000-0000-0000-0000-000000000001"
    expr = mem.sql(f"SELECT [tuple(toUUID('{uuid}'), 1)] AS a WHERE 0")
    assert mem.to_pyarrow(expr).num_rows == 0


TS = ibis.literal(datetime.datetime(2026, 7, 22, 1, 2, 3))


@pytest.mark.parametrize(
    "expr",
    [
        ibis.struct({"ts": TS}),
        ibis.map(ibis.array(["k"]), ibis.array([TS])),
        ibis.struct({"a": ibis.literal(True).ifelse(ibis.array([TS]), ibis.null())}),
    ],
    ids=["struct", "map", "nullable"],
)
def test_nested_timestamp_without_scale_raises(mem, expr):
    # chDB returns these as seconds, which only whole columns are converted from
    with pytest.raises(com.UnsupportedOperationError, match="without a scale"):
        mem.to_pyarrow(expr)


def test_nested_datetime_column(mem):
    # typed timestamp(0), so the seconds are read as seconds
    expr = mem.sql("SELECT tuple(toDateTime('2026-07-22 01:02:03')) AS s")
    result = mem.to_pyarrow(expr).column("s").to_pylist()
    assert result == [{"f0": datetime.datetime(2026, 7, 22, 1, 2, 3)}]


def test_datetime_where_a_scale_is_expected(mem):
    # typed timestamp(6), but chDB returns the first argument's seconds
    t = mem.sql(
        "SELECT toDateTime('2026-07-22 01:02:03') AS s, "
        "toDateTime64('2026-07-22 01:02:03', 6) AS us"
    )
    expr = ibis.coalesce(t.s, t.us)
    expected = datetime.datetime(2026, 7, 22, 1, 2, 3)
    assert mem.to_pyarrow(expr).to_pylist() == [expected]
    assert mem.to_pyarrow(ibis.array([expr])).to_pylist() == [[expected]]


@pytest.mark.parametrize("column", ["v4", "v6", "uuid"])
def test_nested_inet_or_uuid_raises(mem, column):
    # this UUID's bytes are valid text, so they would come back as a string
    t = mem.sql(
        "SELECT toIPv4('127.0.0.1') AS v4, toIPv6('::1') AS v6, "
        "toUUID('00000000-0000-0000-0000-000000000001') AS uuid"
    )
    with pytest.raises(com.UnsupportedOperationError, match="IP addresses"):
        mem.to_pyarrow(t[column].collect())


def test_null_struct_row_preserved(mem):
    # a null struct row must come back as None, not the underlying tuple values
    t = ibis.memtable({"i": [1, 2, 3]})
    expr = t.select(
        x=ibis.struct({"a": t.i, "b": t.i.cast("string")}).nullif(
            ibis.struct({"a": 2, "b": "2"})
        )
    )
    result = mem.to_pyarrow(expr).column("x").to_pylist()
    assert result == [{"a": 1, "b": "1"}, None, {"a": 3, "b": "3"}]


def test_decimal_arithmetic(mem):
    t = ibis.memtable({"p": [Decimal("1.50"), Decimal("2.25")]})
    res = mem.execute(t.p.sum())
    assert res == Decimal("3.75")

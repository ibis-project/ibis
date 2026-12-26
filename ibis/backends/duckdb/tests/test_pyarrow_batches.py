"""Check that `to_pyarrow_batches` returns the same data as `to_pyarrow`."""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal

import pytest
from pytest import param

import ibis
import ibis.expr.datatypes as dt

pa = pytest.importorskip("pyarrow")
pd = pytest.importorskip("pandas")
tm = pytest.importorskip("pandas.testing")


@pytest.fixture
def con():
    # a new connection, because some tests create tables or change settings
    return ibis.duckdb.connect()


@pytest.fixture(scope="module")
def t():
    return ibis.memtable(
        {
            "k": [1, 2, 3],
            "s": ["x", "yy", "zzz"],
            "day": [date(2020, 1, 15), date(2021, 2, 15), date(2022, 3, 15)],
            "ts": [datetime(2020, 1, 1, hour) for hour in (1, 2, 3)],
            "dec": [Decimal("1.25"), Decimal("2.50"), Decimal("3.75")],
        },
        schema={
            "k": "int64",
            "s": "string",
            "day": "date",
            "ts": "timestamp",
            "dec": "decimal(10, 2)",
        },
    )


def assert_batches_match_table(con, expr):
    expected = con.to_pyarrow(expr.as_table())

    with con.to_pyarrow_batches(expr) as reader:
        schema = reader.schema
        batches = list(reader)

    # The reader doesn't check its batches, and consumers of the Arrow C stream
    # interface read their buffers according to its schema
    for batch in batches:
        assert batch.schema.equals(schema)

    assert pa.Table.from_batches(batches, schema=schema).equals(expected)


@pytest.mark.parametrize(
    "build",
    [
        # integer and boolean sums are HUGEINT in DuckDB
        param(lambda t: t.group_by("k").agg(r=t.k.sum()).order_by("k"), id="sum"),
        param(lambda t: t.select(r=t.k.cumsum(order_by=t.k)), id="cumsum"),
        param(lambda t: t.select(r=(t.k > 1).sum().over()), id="bool-sum"),
        param(
            lambda t: (
                t.group_by("k")
                .agg(x=t.k.sum())
                .agg(r=lambda u: u.x.collect(order_by=u.x))
            ),
            id="array-of-sum",
        ),
        param(
            lambda t: (
                t.group_by("k")
                .agg(x=t.k.sum())
                .order_by("k")
                .select(r=lambda u: ibis.struct({"x": u.x}))
            ),
            id="struct-of-sum",
        ),
        param(lambda t: t.select(r=t.s.length()), id="string-length"),
        param(lambda t: t.select(r=t.day.year()), id="year"),
        param(lambda t: t.select(r=t.ts.epoch_seconds()), id="epoch-seconds"),
        param(lambda t: t.select(r=ibis.literal(7)), id="int-literal"),
        param(lambda t: t.select(r=ibis.literal(1.5)), id="float-literal"),
        param(lambda t: t.select(r=ibis.literal(Decimal("1.1"))), id="decimal-literal"),
        param(lambda t: t.select(r=ibis.null()), id="null-literal"),
        param(lambda t: t.select(r=ibis.cases((t.k > 1, 1), else_=2)), id="cases"),
        param(lambda t: t.group_by("k").agg(r=t.dec.mean()).order_by("k"), id="mean"),
        param(lambda t: t.select(r=t.dec + t.dec), id="decimal-add"),
        param(lambda t: t.k.sum(), id="scalar"),
        param(
            lambda t: t.select(r=t.dec * t.dec),
            id="decimal-multiply",
            marks=pytest.mark.xfail(
                raises=pa.ArrowInvalid,
                reason="ibis infers too small a scale, so `to_pyarrow` also fails",
            ),
        ),
        param(
            lambda t: t.select(r=t.ts - t.ts),
            id="interval",
            marks=pytest.mark.xfail(
                raises=pa.ArrowNotImplementedError,
                reason="pyarrow can't cast intervals, so `to_pyarrow` also fails",
            ),
        ),
    ],
)
def test_batches_match_table(con, t, build):
    assert_batches_match_table(con, build(t))


@pytest.mark.parametrize(
    "statements",
    [
        param(
            ["CREATE TABLE u (r ENUM('aa', 'bb'))", "INSERT INTO u VALUES ('bb')"],
            id="enum",
        ),
        param(
            ["CREATE TABLE u (r TIME)", "INSERT INTO u VALUES ('01:00:00')"],
            id="time",
        ),
        param(
            [
                "SET TimeZone = 'Europe/London'",
                "CREATE TABLE u (r TIMESTAMPTZ)",
                "INSERT INTO u VALUES ('2020-07-01 00:00:00+00')",
            ],
            id="timestamptz",
        ),
        param(
            ["CREATE TABLE u (r BIGINT NOT NULL)", "INSERT INTO u VALUES (1)"],
            id="not-null",
        ),
        param(
            [
                "SET arrow_large_buffer_size = true",
                "CREATE TABLE u (r VARCHAR)",
                "INSERT INTO u VALUES ('a')",
            ],
            id="large-string",
        ),
    ],
)
def test_batches_match_table_for_stored_types(con, statements):
    for statement in statements:
        con.raw_sql(statement)

    assert_batches_match_table(con, con.table("u"))


def test_batches_match_table_for_geometry(con):
    pytest.importorskip("geoarrow.types")
    con.load_extension("spatial")
    expr = ibis.literal((1.0, 2.0), type=dt.point).name("r")

    assert_batches_match_table(con, ibis.memtable({"x": [1]}).select(r=expr))


def test_every_batch_is_cast(con):
    t = ibis.memtable({"x": range(10_000)})
    expr = t.select(n=t.x.cast("string").length())

    with con.to_pyarrow_batches(expr, chunk_size=4096) as reader:
        batches = list(reader)

    assert len(batches) > 1
    assert {batch.schema.field("n").type for batch in batches} == {pa.int32()}
    assert pa.Table.from_batches(batches).equals(con.to_pyarrow(expr))


def test_arrow_c_stream_values(con, t):
    pytest.importorskip("pyarrow", minversion="15.0.0")
    expr = t.select(n=t.s.length())

    with con.to_pyarrow_batches(expr) as reader:
        result = pa.RecordBatchReader.from_stream(reader).read_all()

    # reading int64 buffers as int32 used to give [1, 0, 2]
    assert result["n"].to_pylist() == [1, 2, 3]


@pytest.mark.parametrize(
    "build",
    [
        param(lambda t: t.select(r=t.dec * t.dec), id="decimal-multiply"),
        param(lambda t: t.select(r=t.ts - t.ts), id="interval"),
    ],
)
def test_to_pandas_batches_without_arrow_cast(con, t, build):
    # pandas can hold these values even though pyarrow can't cast them
    expr = build(t)

    result = pd.concat(con.to_pandas_batches(expr))

    tm.assert_frame_equal(result, con.execute(expr))

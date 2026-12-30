"""Check the types and data returned by `to_pyarrow_batches`."""

from __future__ import annotations

import gc
from datetime import date, datetime
from decimal import Decimal

import duckdb
import pytest
from packaging.version import parse as vparse
from pytest import param

import ibis
import ibis.expr.datatypes as dt

pa = pytest.importorskip("pyarrow")
pd = pytest.importorskip("pandas")
tm = pytest.importorskip("pandas.testing")

# from 2.0, DuckDB raises when a query is run while a result is open
DUCKDB_2 = vparse(duckdb.__version__) >= vparse("2")
# pyarrow can't cast a reader before 16, and 16 can't cast every column
PYARROW_17 = vparse(pa.__version__) >= vparse("17")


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
        param(lambda t: t.select(r=t.s.length()), id="string-length"),
        param(lambda t: t.select(r=t.day.year()), id="year"),
        param(lambda t: t.select(r=t.ts.epoch_seconds()), id="epoch-seconds"),
        param(lambda t: t.select(r=ibis.literal(7)), id="int-literal"),
        param(lambda t: t.select(r=ibis.null()), id="null-literal"),
        param(lambda t: t.select(r=ibis.cases((t.k > 1, 1), else_=2)), id="cases"),
        # a decimal to ibis, but a double to DuckDB
        param(lambda t: t.group_by("k").agg(r=t.dec.mean()).order_by("k"), id="mean"),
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
        param(lambda t: t.k.sum(), id="scalar"),
        # decimals that DuckDB gives another precision or scale
        param(lambda t: t.select(r=ibis.literal(Decimal("1.1"))), id="decimal-literal"),
        param(lambda t: t.select(r=ibis.literal(1.5)), id="float-literal"),
        param(lambda t: t.select(r=t.dec + t.dec), id="decimal-add"),
        param(lambda t: t.select(r=t.dec * t.k), id="decimal-times-int"),
    ],
)
def test_batches_match_table(con, t, build):
    assert_batches_match_table(con, build(t))


@pytest.mark.parametrize(
    "build",
    [
        # ibis infers two decimal places for these, where DuckDB has four
        param(lambda t: t.select(r=t.dec * t.dec), id="decimal-multiply"),
        param(lambda t: t.agg(r=(t.dec * t.dec).sum()), id="sum-of-products"),
        param(lambda t: t.agg(r=(t.dec * t.dec).collect()), id="array-of-products"),
        param(
            lambda t: t.select(r=ibis.struct({"x": t.dec * t.dec})),
            id="struct-of-product",
        ),
        param(
            lambda t: t.select(
                r=ibis.map(ibis.array([t.s]), ibis.array([t.dec * t.dec]))
            ),
            id="map-of-product",
        ),
        param(lambda t: t.select(r=t.ts - t.ts), id="interval"),
    ],
)
def test_products_and_intervals_keep_duckdb_types(con, t, build):
    expr = build(t)

    with con.to_pyarrow_batches(expr) as reader:
        schema = reader.schema
        batches = list(reader)

    con._run_pre_execute_hooks(expr)
    native = con.con.sql(con.compile(expr.as_table())).to_arrow_table()

    assert schema.names == native.schema.names
    assert schema.types == native.schema.types
    for batch in batches:
        assert batch.schema.equals(schema)
    assert pa.Table.from_batches(batches, schema=schema).equals(native.cast(schema))
    # pandas can hold these values even where pyarrow can't cast them
    tm.assert_frame_equal(
        pd.concat(con.to_pandas_batches(expr.as_table()), ignore_index=True),
        con.execute(expr.as_table()),
    )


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


def test_batches_match_table_for_names_differing_by_case(con):
    assert_batches_match_table(con, con.sql('SELECT 1 AS a, 2 AS "A"'))


def test_batches_match_table_for_geometry(con):
    pytest.importorskip("geoarrow.types")
    con.load_extension("spatial")
    expr = ibis.literal((1.0, 2.0), type=dt.point).name("r")

    assert_batches_match_table(con, ibis.memtable({"x": [1]}).select(r=expr))


def test_pandas_batches_with_null_geometry(con):
    pytest.importorskip("geopandas")
    con.load_extension("spatial")
    t = con.sql("SELECT st_point(1, 2) AS g UNION ALL SELECT NULL")

    g = pd.concat(con.to_pandas_batches(t), ignore_index=True).g

    assert g.isna().sum() == 1
    assert g.dropna().iloc[0].wkt == "POINT (1 2)"


def test_every_batch_is_cast(con):
    t = ibis.memtable({"x": range(10_000)})
    expr = t.select(n=t.x.cast("string").length())

    with con.to_pyarrow_batches(expr, chunk_size=4096) as reader:
        batches = list(reader)

    assert len(batches) > 1
    assert {batch.schema.field("n").type for batch in batches} == {pa.int32()}
    assert pa.Table.from_batches(batches).equals(con.to_pyarrow(expr))


@pytest.mark.parametrize(
    "query",
    [
        param("SELECT union_value(k := 1) AS r", id="union"),
        param("SELECT [INTERVAL 1 DAY] AS r", id="array-of-intervals"),
    ],
)
def test_uncastable_types_keep_duckdb_type(con, query):
    # pyarrow can't cast these, so `to_pyarrow` fails on them
    with pytest.raises(pa.ArrowNotImplementedError):
        con.to_pyarrow(con.sql(query))
    native = con.con.sql(query).to_arrow_table()

    with con.to_pyarrow_batches(con.sql(query)) as reader:
        schema = reader.schema
        batches = list(reader)

    assert schema.types == native.schema.types
    for batch in batches:
        assert batch.schema.equals(schema)


def test_integer_sum_too_big_for_int64_raises(con):
    expr = ibis.memtable({"x": [2**62, 2**62]}).x.sum().as_table()

    with pytest.raises(pa.ArrowInvalid):
        con.to_pyarrow(expr)
    with pytest.raises(pa.ArrowInvalid):
        list(con.to_pyarrow_batches(expr))


@pytest.mark.parametrize(
    ("build", "expected"),
    [
        # reading int64 buffers as int32 used to give [1, 0, 2]
        param(lambda t: t.s.length(), [1, 2, 3], id="string-length"),
        # reading decimal128 buffers as int64 used to do the same
        param(lambda t: t.k.cumsum(order_by=t.k), [1, 3, 6], id="sum"),
    ],
)
def test_arrow_c_stream_values(con, t, build, expected):
    pytest.importorskip("pyarrow", minversion="15.0.0")
    expr = t.select(n=build(t))

    with con.to_pyarrow_batches(expr) as reader:
        result = pa.RecordBatchReader.from_stream(reader).read_all()

    assert result["n"].to_pylist() == expected


@pytest.fixture
def numbers(con):
    return con.sql("SELECT range AS x FROM range(10000)")


@pytest.mark.parametrize(
    "build",
    [
        # DuckDB's own reader is returned
        param(lambda t: t, id="no-cast"),
        # a running sum is a HUGEINT in DuckDB, so the reader is cast
        param(
            lambda t: t.select(x=t.x.cumsum(order_by=t.x)),
            id="cast",
            marks=pytest.mark.skipif(
                not PYARROW_17, reason="older pyarrow can't cast a reader"
            ),
        ),
    ],
)
def test_with_block_closes_reader(con, numbers, build):
    with con.to_pyarrow_batches(build(numbers), chunk_size=1000) as reader:
        reader.read_next_batch()

    # before 2.0, closing doesn't stop the reader, which blocks nothing
    if DUCKDB_2:
        # pyarrow 10 raises OSError
        with pytest.raises((pa.ArrowInvalid, OSError)):
            reader.read_next_batch()
    # DuckDB's result is closed too, or from 2.0 this would raise
    assert con.execute(numbers.x.max()) == 9999


def test_query_while_reading(con, numbers):
    with con.to_pyarrow_batches(numbers, chunk_size=1000) as reader:
        rows = reader.read_next_batch().num_rows

        if DUCKDB_2:
            with pytest.raises(duckdb.ResourceInUseException):
                con.raw_sql("SELECT 1")
        else:
            con.raw_sql("SELECT 1")

        rows += sum(batch.num_rows for batch in reader)

    # a `with` block doesn't protect the result: before 2.0 it is cut short
    assert rows == 10_000 if DUCKDB_2 else rows < 10_000


@pytest.mark.parametrize(
    "build",
    [
        param(lambda t: t, id="no-cast"),
        param(lambda t: t.select(x=t.x.cumsum(order_by=t.x)), id="cast"),
    ],
)
def test_query_before_first_read(con, numbers, build):
    reader = con.to_pyarrow_batches(build(numbers), chunk_size=1000)

    if DUCKDB_2:
        with pytest.raises(duckdb.ResourceInUseException):
            con.raw_sql("SELECT 1")
    else:
        con.raw_sql("SELECT 1")

    assert reader.read_all().num_rows == 10_000


def test_reader_outlives_connection_object():
    def make_reader():
        con = ibis.duckdb.connect()
        return con.to_pyarrow_batches(con.sql("SELECT range AS x FROM range(10000)"))

    reader = make_reader()
    gc.collect()

    assert reader.read_all().num_rows == 10_000


def test_write_with_cursor_while_reading(con):
    con.raw_sql("CREATE TABLE numbers AS SELECT range AS x FROM range(10000)")

    with con.to_pyarrow_batches(con.table("numbers"), chunk_size=1000) as reader:
        rows = reader.read_next_batch().num_rows
        writer = ibis.duckdb.from_connection(con.con.cursor())
        writer.insert("numbers", ibis.memtable({"x": [-1]}))
        rows += sum(batch.num_rows for batch in reader)

    assert rows == 10_000
    assert writer.table("numbers").count().execute() == 10_001

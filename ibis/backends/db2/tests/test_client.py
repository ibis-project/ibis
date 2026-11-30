from __future__ import annotations

import datetime
import decimal
import uuid

import pytest
import sqlglot as sg

import ibis
import ibis.common.exceptions as com
import ibis.expr.datatypes as dt
from ibis.backends.db2.tests.conftest import (
    DB2_DATABASE,
    DB2_HOST,
    DB2_PASS,
    DB2_PORT,
    DB2_USER,
)
from ibis.util import gen_name


def test_current_database_is_not_padded(con):
    schema = f"S{uuid.uuid4().hex.upper()}"[:7]

    with con._safe_raw_sql(f'CREATE SCHEMA "{schema}"'):
        pass
    try:
        other = ibis.db2.connect(
            host=DB2_HOST,
            port=DB2_PORT,
            database=DB2_DATABASE,
            user=DB2_USER,
            password=DB2_PASS,
            schema=schema,
        )
        try:
            assert other.current_database == schema
            assert schema in other.list_databases()
        finally:
            other.disconnect()
    finally:
        with con._safe_raw_sql(f'DROP SCHEMA "{schema}" RESTRICT'):
            pass


@pytest.mark.parametrize(
    ("server_type", "expected_type"),
    [
        ("SMALLINT", dt.int16),
        ("INTEGER", dt.int32),
        ("BIGINT", dt.int64),
        ("REAL", dt.float32),
        ("DOUBLE", dt.float64),
        ("DATE", dt.date),
        ("TIME", dt.time),
        ("TIMESTAMP", dt.timestamp),
        ("VARCHAR(100)", dt.string),
        ("CHAR(10)", dt.string),
        ("CLOB", dt.string),
    ],
)
def test_get_schema_types(con, server_type, expected_type, temp_table):
    with con._safe_raw_sql(f'CREATE TABLE "{temp_table}" (x {server_type})'):
        pass
    con.con.commit()

    try:
        schema = con.get_schema(temp_table)
        # DB2 uppercases unquoted column names in SYSCAT.COLUMNS ("x" -> "X")
        key = "x" if "x" in schema else "X"
        assert isinstance(schema[key], type(expected_type))
    finally:
        con.drop_table(temp_table, force=True)


def test_execute_keeps_decimal_exact(con):
    import pandas as pd

    values = [
        decimal.Decimal("123456789012345678.99"),
        decimal.Decimal("-0.01"),
        None,
    ]
    name = gen_name("db2_test")
    con.create_table(name, schema={"d": "decimal(20, 2)"})
    try:
        con.insert(name, pd.DataFrame({"d": values}))
        result = con.table(name).execute()["d"]
        assert sorted(result.dropna()) == sorted(v for v in values if v is not None)
        assert result.isna().sum() == 1
    finally:
        con.drop_table(name, force=True)


@pytest.mark.parametrize(
    ("key", "override"),
    [
        ("PWD", {"password": "secret;junk"}),
        ("UID", {"user": "someone;else"}),
        ("HOSTNAME", {"host": "localhost;x"}),
        ("DATABASE", {"database": "db;x"}),
        ("CURRENTSCHEMA", {"schema": "s;x"}),
        ("CONNECTTIMEOUT", {"connecttimeout": "5;x"}),
    ],
)
def test_connect_rejects_semicolon(key, override):
    # Without the check the driver ends the value at `;`, so `secret;junk`
    # would be accepted as `secret`.
    kwargs = {
        "database": DB2_DATABASE,
        "host": DB2_HOST,
        "port": DB2_PORT,
        "user": DB2_USER,
        "password": DB2_PASS,
        **override,
    }
    with pytest.raises(ValueError, match=key):
        ibis.db2.connect(**kwargs)


@pytest.fixture
def connect_dsn(monkeypatch):
    """Record the connection string instead of connecting."""
    import ibm_db_dbi

    seen = []

    def connect(dsn, **_):
        seen.append(dsn)
        raise RuntimeError("no connection attempted")

    monkeypatch.setattr(ibm_db_dbi, "connect", connect)
    return seen


@pytest.mark.parametrize("key", ["hostname", "HostName", "HOSTNAME"])
def test_connect_rejects_hostname(connect_dsn, key):
    # `hostname` used to be silently dropped, so the connection went to
    # `localhost` whatever the caller wrote.
    with pytest.raises(ValueError, match="use `host` instead"):
        ibis.db2.connect(database="d", host="h1", **{key: "h2"})
    assert not connect_dsn


def test_connect_host_and_driver_options_are_passed_on(connect_dsn):
    with pytest.raises(RuntimeError, match="no connection attempted"):
        ibis.db2.connect(database="d", host="h1", connecttimeout=5)
    (dsn,) = connect_dsn
    assert "HOSTNAME=h1" in dsn
    assert "CONNECTTIMEOUT=5" in dsn


@pytest.mark.parametrize("key", ["hostname", "HostName", "HOSTNAME"])
def test_connect_url_rejects_hostname(connect_dsn, key):
    # The URL already names a host (h1), so a `hostname` query parameter must
    # not be dropped silently either.
    with pytest.raises(ValueError, match="use `host` instead"):
        ibis.connect(f"db2://u:p@h1:50000/d?{key}=h2")
    assert not connect_dsn


def test_connect_url_host_and_driver_options_are_passed_on(connect_dsn):
    with pytest.raises(RuntimeError, match="no connection attempted"):
        ibis.connect("db2://u:p@h1:50000/d?connecttimeout=5")
    (dsn,) = connect_dsn
    assert "HOSTNAME=h1" in dsn
    assert "CONNECTTIMEOUT=5" in dsn


@pytest.mark.parametrize(
    ("make_expr", "expected"),
    [
        pytest.param(
            lambda t: t.x / t.x.sum(), [0.1, 0.2, 0.3, 0.4], id="divide_by_sum"
        ),
        pytest.param(lambda t: t.x / t.y, [0.5] * 4, id="divide_columns"),
        pytest.param(lambda t: t.x**-1, [1.0, 0.5, 1 / 3, 0.25], id="negative_power"),
    ],
)
def test_integer_arithmetic_is_floating_point(con, make_expr, expected):
    t = ibis.memtable({"x": [1, 2, 3, 4], "y": [2, 4, 6, 8]})
    expr = t.mutate(r=make_expr(t)).order_by("x")
    assert con.execute(expr)["r"].tolist() == pytest.approx(expected)


@pytest.fixture
def arrow_table():
    return ibis.memtable(
        {"k": [1, 2, 3, 4], "i": [1, 2, 3, None], "b": [True, False, None, True]},
        schema={"k": "int32", "i": "int32", "b": "boolean"},
    )


@pytest.mark.parametrize(
    ("make_expr", "expected"),
    [
        pytest.param(
            lambda t: t.mutate(v=t.i * 1.5).order_by("k").select("v"),
            [1.5, 3.0, 4.5, None],
            id="decimal_column",
        ),
        pytest.param(lambda t: t.aggregate(v=t.b.any()), [True], id="boolean_scalar"),
    ],
)
def test_to_pyarrow_converts_driver_values(con, arrow_table, make_expr, expected):
    expr = make_expr(arrow_table)
    result = con.to_pyarrow(expr)
    assert result.schema.equals(expr.schema().to_pyarrow())
    assert result["v"].to_pylist() == expected


def test_to_pyarrow_batches_are_normalized_in_every_chunk(con, arrow_table):
    expr = arrow_table.mutate(v=arrow_table.i * 1.5).order_by("k")
    batches = list(con.to_pyarrow_batches(expr, chunk_size=3))
    assert [len(b) for b in batches] == [3, 1]
    values = [v for b in batches for v in b.column("v").to_pylist()]
    assert values == [1.5, 3.0, 4.5, None]


def test_cast_float_to_boolean(con):
    # Used to fail with SQL0440N: Db2 cannot CAST a DOUBLE to BOOLEAN.
    t = ibis.memtable({"f": [0.0, 2.5, -1.0, None]}, schema={"f": "float64"})
    result = con.execute(t.f.cast("boolean"))
    assert result.tolist() == [False, True, True, None]


def test_sql_accepts_current_date_special_register(con):
    # Used to parse as `CURRENT AS DATE` or raise ParseError.
    t = con.sql(
        "SELECT CURRENT DATE AS d, CURRENT TIMESTAMP AS ts FROM SYSIBM.SYSDUMMY1"
    )
    assert t.schema() == ibis.schema({"D": "!date", "TS": "!timestamp(6)"})
    assert len(t.execute()) == 1


def test_cast_timestamp_to_string(con):
    # Used to return 2020-01-31-10.11.12.345678, with dashes and dots.
    t = ibis.memtable(
        {
            "ts": [
                datetime.datetime(2020, 1, 31, 10, 11, 12, 345678),
                datetime.datetime(2020, 1, 31, 10, 11, 12),
                None,
            ]
        },
        schema={"ts": "timestamp(6)"},
    )
    result = con.execute(t.ts.cast("string"))
    assert result.tolist() == [
        "2020-01-31 10:11:12.345678",
        "2020-01-31 10:11:12.000000",
        None,
    ]


_RANDOM_T = ibis.table({"x": "int", "y": "int"}, name="t")
_RANDOM_U = ibis.table({"z": "int"}, name="u")
_RANDOM_SUBQUERY = _RANDOM_U.filter(ibis.random() < 0.5).z.count().as_scalar()


@pytest.mark.parametrize(
    "window",
    [
        pytest.param({"order_by": ibis.random() + 1}, id="order_by_nested"),
        pytest.param(
            {"group_by": ibis.random(), "order_by": _RANDOM_T.y}, id="group_by"
        ),
    ],
)
def test_window_keyed_by_random_is_not_defined(window):
    # Db2 rejects RAND() and RANDOM() in a window's ORDER BY or PARTITION BY (SQL0583N).
    expr = _RANDOM_T.select(c=ibis.ntile(2).over(**window))
    with pytest.raises(com.OperationNotDefinedError, match="by a random value"):
        ibis.to_sql(expr, dialect="db2")


@pytest.mark.parametrize(
    "expr",
    [
        pytest.param(
            _RANDOM_T.select(
                c=(_RANDOM_T.x + ibis.random()).sum().over(order_by=_RANDOM_T.y)
            ),
            id="window_argument",
        ),
        pytest.param(
            _RANDOM_T.select(
                c=ibis.ntile(2).over(order_by=_RANDOM_SUBQUERY),
            ),
            id="scalar_subquery_in_window_order_by",
        ),
        pytest.param(
            _RANDOM_T.select(
                c=ibis.ntile(2).over(group_by=_RANDOM_SUBQUERY, order_by=_RANDOM_T.y),
            ),
            id="scalar_subquery_in_window_group_by",
        ),
    ],
)
def test_random_outside_a_window_key_still_compiles(expr):
    assert "RANDOM()" in ibis.to_sql(expr, dialect="db2")


@pytest.mark.parametrize(
    ("name", "date", "expected"),
    [
        pytest.param("DAYOFWEEK", "2024-01-07", 1, id="dayofweek"),
        pytest.param("DAYOFYEAR", "2024-03-01", 61, id="dayofyear"),
        pytest.param("DAYOFMONTH", "2024-02-29", 29, id="dayofmonth"),
    ],
)
def test_sql_accepts_day_functions(con, name, date, expected):
    t = con.sql(f"SELECT {name}(DATE('{date}')) AS \"v\" FROM SYSIBM.SYSDUMMY1")
    assert t.execute()["v"].tolist() == [expected]


def test_cast_format_is_rejected():
    tree = sg.parse_one("SELECT CAST(a AS INTEGER FORMAT 'X') FROM t", read="db2")
    with pytest.raises(sg.errors.UnsupportedError, match="CAST format"):
        tree.sql(dialect="db2", unsupported_level=sg.ErrorLevel.RAISE)


@pytest.mark.parametrize(
    ("sep", "expected"),
    [
        pytest.param(", ", ["x, y, z", "q", "", "p, r"], id="multi_char_sep"),
        pytest.param(None, [None] * 4, id="null_sep"),
    ],
)
def test_string_join_null_semantics(con, sep, expected):
    # Db2 has no CONCAT_WS; the compiler reproduces its NULL handling.
    t = ibis.memtable(
        {
            "k": [1, 2, 3, 4],
            "a": ["x", None, None, "p"],
            "b": ["y", "q", None, None],
            "c": ["z", None, None, "r"],
        },
        schema={"k": "int64", "a": "string", "b": "string", "c": "string"},
    )
    sep = ibis.literal(sep, type="string")
    expr = t.select("k", v=sep.join([t.a, t.b, t.c])).order_by("k")
    assert con.to_pyarrow(expr)["v"].to_pylist() == expected


def test_float_cast_to_timestamp(con):
    floats = ibis.memtable(
        {"k": [1, 2, 3, 4], "v": [1.5, -0.5, 0.0, None]},
        schema={"k": "int64", "v": "float64"},
    )
    result = con.to_pyarrow(
        floats.select("k", v=floats.v.cast("timestamp")).order_by("k")
    )
    assert result["v"].to_pylist() == [
        datetime.datetime(1970, 1, 1, 0, 0, 1, 500000),
        datetime.datetime(1969, 12, 31, 23, 59, 59, 500000),
        datetime.datetime(1970, 1, 1),
        None,
    ]


def test_timestamp_literal_with_offset_raises(con):
    tz = datetime.timezone(datetime.timedelta(hours=5.5))
    expr = ibis.literal(datetime.datetime(2020, 1, 2, 3, 4, 5, tzinfo=tz))
    with pytest.raises(com.UnsupportedOperationError, match="non-zero UTC offset"):
        con.compile(expr)


@pytest.mark.parametrize(
    "schema",
    [
        pytest.param(ibis.schema({"a": "string", "b": "string(10)"}), id="string"),
        pytest.param(ibis.schema({"ts": "timestamp(3)"}), id="timestamp_scale"),
    ],
)
def test_schema_round_trip(con, temp_table, schema):
    con.create_table(temp_table, schema=schema)
    try:
        assert con.table(temp_table).schema() == schema
        assert con.get_schema(temp_table) == schema
        assert con.sql(f'SELECT * FROM "{temp_table}"').schema() == schema
    finally:
        con.drop_table(temp_table, force=True)


def test_sql_schema_keeps_bit_data_length(con, temp_table):
    # FOR BIT DATA is not ordinary character data, so it must not be normalised
    # to an unbounded string like VARCHAR(32672). The `string(32672)` asserted
    # here only preserves the current bounded-string reconstruction through
    # `con.sql()`. It does not claim that string is the right type for a binary
    # column: `get_schema()` maps it to binary, and that mismatch is a separate
    # issue.
    with con._safe_raw_sql(
        f'CREATE TABLE "{temp_table}" ("a" VARCHAR(32672),'
        ' "b" VARCHAR(32672) FOR BIT DATA)'
    ):
        pass
    try:
        schema = con.sql(f'SELECT * FROM "{temp_table}"').schema()
        assert schema["a"] == dt.string
        assert schema["b"] == dt.String(length=32672)
    finally:
        con.drop_table(temp_table, force=True)


@pytest.fixture
def join_tables(con, temp_table):
    other = gen_name("db2_test_other")
    for name in (temp_table, other):
        with con._safe_raw_sql(f'CREATE TABLE "{name}" ("id" INTEGER, "y" INTEGER)'):
            pass
        with con._safe_raw_sql(f'INSERT INTO "{name}" VALUES (1, 10), (2, 20)'):
            pass
    try:
        yield temp_table, other
    finally:
        con.drop_table(other, force=True)


def test_sql_duplicate_labels_raise(con):
    with pytest.raises(com.IntegrityError, match=r"\['A'\].*alias"):
        con.sql("SELECT 1 AS a, 2 AS a FROM SYSIBM.SYSDUMMY1").schema()


@pytest.mark.parametrize(
    ("query", "columns", "expected"),
    [
        pytest.param(
            "SELECT 1, 1 FROM SYSIBM.SYSDUMMY1",
            ("1", "2"),
            [[1, 1]],
            id="unnamed_expressions",
        ),
        pytest.param(
            'SELECT 1 AS a, 2 AS "a" FROM SYSIBM.SYSDUMMY1',
            ("A", "a"),
            [[1, 2]],
            id="labels_differing_by_case",
        ),
    ],
)
def test_sql_labels_that_are_not_duplicates(con, query, columns, expected):
    expr = con.sql(query)
    assert expr.columns == columns
    assert expr.execute().values.tolist() == expected


def test_create_table_dataframe_uses_explicit_schema(con, temp_table):
    import pandas as pd

    schema = ibis.schema({"id": "int64", "name": "string"})
    df = pd.DataFrame({"id": [0, 1], "name": [None, None]})
    con.create_table(temp_table, df, schema=schema)
    try:
        assert con.table(temp_table).schema() == schema
        result = con.table(temp_table).execute()
        assert len(result) == 2
        assert result["name"].isna().all()
    finally:
        con.drop_table(temp_table, force=True)


def test_create_table_overwrite_view_leaves_no_staging_table(
    con, temp_table, monkeypatch
):
    # A fixed staging name makes a leftover table detectable.
    staging = gen_name("ibis_db2_table")
    monkeypatch.setattr(ibis.util, "gen_name", lambda _: staging)

    base = gen_name("db2_test_base")
    con.create_table(base, schema={"a": "int32"})
    con.create_view(temp_table, con.table(base))
    try:
        with pytest.raises(com.IbisInputError, match="is a view"):
            con.create_table(temp_table, schema={"a": "int32"}, overwrite=True)
        with pytest.raises(com.IbisInputError, match="is a view"):
            con.create_table(temp_table, con.table(base), overwrite=True, database=None)

        assert staging not in con.list_tables()
        # The view is still a view over the base table.
        assert temp_table in con.list_tables()
        assert con.table(temp_table).columns == ("a",)
        con.drop_view(temp_table)
        assert temp_table not in con.list_tables()
    finally:
        con.drop_view(temp_table, force=True)
        con.drop_table(staging, force=True)
        con.drop_table(base, force=True)


@pytest.mark.parametrize(
    ("func", "expected"),
    [
        pytest.param(
            ibis.percent_rank, lambda k, n: (k - 1) / (n - 1), id="percent_rank"
        ),
        pytest.param(ibis.cume_dist, lambda k, n: k / n, id="cume_dist"),
    ],
)
def test_ratio_window_functions_return_every_row(con, func, expected):
    # Long DECFLOAT values (e.g. 1/999) can't be fetched by ibm_db; see the DOUBLE cast.
    n = 999
    t = ibis.memtable({"x": list(range(1, n + 1))})
    result = con.execute(t.mutate(r=func().over(order_by=t.x)).order_by("x"))
    assert len(result) == n
    assert result["r"].tolist() == pytest.approx(
        [expected(k, n) for k in range(1, n + 1)]
    )

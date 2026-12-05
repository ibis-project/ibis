from __future__ import annotations

import datetime
import decimal
import uuid

import pandas as pd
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
    assert isinstance(con.get_schema(temp_table)["X"], type(expected_type))


def test_execute_keeps_decimal_exact(con, temp_table):
    values = [
        decimal.Decimal("123456789012345678.99"),
        decimal.Decimal("-0.01"),
        None,
    ]
    con.create_table(temp_table, schema={"d": "decimal(20, 2)"})
    con.insert(temp_table, pd.DataFrame({"d": values}))
    result = con.table(temp_table).execute()["d"]
    assert sorted(result.dropna()) == sorted(v for v in values if v is not None)
    assert result.isna().sum() == 1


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


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"HostName": "h2"}, "HostName= duplicates"),
        ({"connecttimeout": 5, "ConnectTimeout": 6}, "ConnectTimeout= duplicates"),
        ({"password": "secret;junk"}, "PWD"),
    ],
)
def test_connect_rejects_bad_options(connect_dsn, kwargs, match):
    with pytest.raises(ValueError, match=match):
        ibis.db2.connect(database="d", host="h1", **kwargs)
    assert not connect_dsn


@pytest.mark.parametrize(
    "connect",
    [
        pytest.param(
            lambda: ibis.db2.connect(database="d", host="h1", connecttimeout=5),
            id="kwargs",
        ),
        pytest.param(
            lambda: ibis.connect("db2://u:p@h1:50000/d?connecttimeout=5"), id="url"
        ),
    ],
)
def test_connect_host_and_driver_options_are_passed_on(connect_dsn, connect):
    with pytest.raises(RuntimeError, match="no connection attempted"):
        connect()
    (dsn,) = connect_dsn
    assert "HOSTNAME=h1" in dsn
    assert "CONNECTTIMEOUT=5" in dsn


def test_from_connection_turns_autocommit_on():
    import ibm_db
    import ibm_db_dbi

    raw = ibm_db_dbi.connect(
        f"DATABASE={DB2_DATABASE};HOSTNAME={DB2_HOST};PORT={DB2_PORT};"
        f"PROTOCOL=TCPIP;UID={DB2_USER};PWD={DB2_PASS}"
    )
    try:
        assert not ibm_db.autocommit(raw.conn_handler)
        ibis.db2.from_connection(raw)
        assert ibm_db.autocommit(raw.conn_handler)
    finally:
        raw.close()


@pytest.mark.parametrize(
    ("make_expr", "expected"),
    [
        pytest.param(
            lambda t: t.x / t.x.sum(), [0.1, 0.2, 0.3, 0.4], id="divide_by_sum"
        ),
        pytest.param(lambda t: t.x / t.y, [0.5] * 4, id="divide_columns"),
        pytest.param(
            lambda t: t.x.cast("decimal(31, 6)") / t.x.cast("decimal(31, 6)").sum(),
            [0.1, 0.2, 0.3, 0.4],
            id="decimal_divide_by_sum",
        ),
        pytest.param(
            lambda t: t.x.cast("decimal(31, 2)") / t.y.cast("decimal(10, 4)"),
            [0.5] * 4,
            id="decimal_divide_columns",
        ),
        pytest.param(lambda t: t.x**-1, [1.0, 0.5, 1 / 3, 0.25], id="negative_power"),
    ],
)
def test_arithmetic_is_floating_point(con, make_expr, expected):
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


def test_casts_between_numbers_and_booleans(con):
    t = ibis.memtable(
        {"f": [0.0, 2.5, -1.0, None], "d": [0, 3, -2, None]},
        schema={"f": "float64", "d": "decimal(10, 2)"},
    )
    result = con.execute(t.select(f=t.f.cast("boolean"), d=t.d.cast("boolean")))
    assert result["f"].tolist() == result["d"].tolist() == [False, True, True, None]
    inside = (t.f > -2) & (t.f < 2)
    result = con.execute(inside.cast("string"))
    assert result.tolist() == ["true", "false", "true", None]
    b = ibis.memtable({"b": [True, False, None]}, schema={"b": "boolean"})
    result = con.execute(b.select(f=b.b.cast("float64"), d=b.b.cast("decimal(10, 2)")))
    assert result["f"].tolist()[:2] == [1.0, 0.0]
    assert [x if x is None else float(x) for x in result["d"]] == [1.0, 0.0, None]


def test_sql_accepts_special_registers(con):
    t = con.sql(
        "SELECT CURRENT DATE AS d, CURRENT TIMESTAMP AS ts FROM SYSIBM.SYSDUMMY1"
    )
    assert t.schema() == ibis.schema({"D": "!date", "TS": "!timestamp(6)"})
    assert len(t.execute()) == 1

    registers = ("TIME", "SCHEMA", "USER", "SERVER", "TIMEZONE", "PATH")
    columns = ", ".join(f"CURRENT {r} AS r_{r.lower()}" for r in registers)
    result = con.sql(f"SELECT {columns} FROM SYSIBM.SYSDUMMY1").execute()
    assert len(result) == 1
    assert result["R_SCHEMA"].iloc[0].rstrip() == con.current_database


def test_cast_timestamp_to_string(con):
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
    # Db2 rejects RANDOM() in a window's ORDER BY or PARTITION BY (SQL0583N).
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
    ],
)
def test_random_outside_a_window_key_still_compiles(expr):
    assert "RANDOM()" in ibis.to_sql(expr, dialect="db2")


def test_select_without_from_uses_sysdummy():
    expr = ibis.literal(1).name("x").as_table()
    assert "FROM SYSIBM.SYSDUMMY1" in ibis.to_sql(expr, dialect="db2")


@pytest.mark.parametrize(
    ("sql", "dialect", "expected"),
    [
        pytest.param(
            "SELECT SUBSTR(CAST('abc' AS VARCHAR(10)), 2, 4) AS \"r\" "
            "FROM SYSIBM.SYSDUMMY1",
            None,
            [["bc  "]],
            id="substr_pads_with_blanks",
        ),
        pytest.param(
            "SELECT LOCATE('c', 'äbc', 1, OCTETS) AS \"r\" FROM SYSIBM.SYSDUMMY1",
            None,
            [[4]],
            id="locate_keeps_string_unit",
        ),
        pytest.param(
            "SELECT INSTR('äbc', 'c') AS \"r\" FROM SYSIBM.SYSDUMMY1",
            None,
            [[4]],
            id="instr_counts_bytes",
        ),
        pytest.param(
            "SELECT CAST('x' AS CLOB) AS \"r\" FROM SYSIBM.SYSDUMMY1",
            None,
            [["x"]],
            id="cast_as_clob",
        ),
        pytest.param(
            "SELECT CAST('äöü' AS NVARCHAR(3)) AS \"r\" FROM SYSIBM.SYSDUMMY1",
            None,
            [["äöü"]],
            id="cast_as_nvarchar",
        ),
        pytest.param(
            "SELECT 'match' AS \"r\" FROM SYSIBM.SYSDUMMY1 "
            "WHERE REGEXP_LIKE('ABC', 'a', 'i')",
            None,
            [["match"]],
            id="regexp_like_keeps_flags",
        ),
        pytest.param(
            "SELECT CASE WHEN STDDEV(v) < 1.2 THEN 'population' ELSE 'sample' END "
            'AS "r" FROM (VALUES (1), (2), (3), (4)) AS t(v)',
            None,
            [["population"]],
            id="stddev_is_population",
        ),
        pytest.param(
            "SELECT CASE WHEN VARIANCE(v) < 1.4 THEN 'population' ELSE 'sample' END "
            'AS "r" FROM (VALUES (1), (2), (3), (4)) AS t(v)',
            None,
            [["population"]],
            id="variance_is_population",
        ),
        pytest.param(
            'SELECT RTRIM(CHAR(123)) AS "r" FROM SYSIBM.SYSDUMMY1',
            None,
            [["123"]],
            id="char_of_number",
        ),
        pytest.param(
            "SELECT INSERT('abcdef', 2, 3, 'X') AS \"r\" FROM SYSIBM.SYSDUMMY1",
            None,
            [["aXef"]],
            id="insert_replaces_text",
        ),
        pytest.param(
            "SELECT LAST_DAY(DATE('2024-02-10')) AS \"r\" FROM SYSIBM.SYSDUMMY1",
            None,
            [[datetime.datetime(2024, 2, 29)]],
            id="last_day_keeps_name",
        ),
        pytest.param(
            "SELECT CASE WHEN TO_NUMBER('0.1') + TO_NUMBER('0.2') = 0.3 "
            "THEN 'exact' ELSE 'float' END AS \"r\" FROM SYSIBM.SYSDUMMY1",
            None,
            [["exact"]],
            id="to_number_is_decimal",
        ),
        pytest.param(
            "SELECT DATE('2024-01-31') + 1 MONTH FROM SYSIBM.SYSDUMMY1",
            None,
            [[datetime.datetime(2024, 2, 29)]],
            id="labeled_duration",
        ),
        pytest.param(
            "SELECT DISTINCT ON (a) a, b "
            "FROM (VALUES (1, 2), (1, 3), (2, 4)) AS t(a, b) ORDER BY a, b",
            "duckdb",
            [[1, 2], [2, 4]],
            id="distinct_on_from_duckdb",
        ),
    ],
)
def test_sql_keeps_meaning(con, sql, dialect, expected):
    rows = con.sql(sql, dialect=dialect).execute().values.tolist()
    assert sorted(rows) == sorted(expected)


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


def test_casts_between_numbers_and_timestamps(con):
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
    ts = [datetime.datetime(2024, 1, 2, 3, 4, 5, 678000), datetime.datetime(2050, 6, 7)]
    ts += [datetime.datetime(1960, 1, 1, 0, 0, 1)]
    t = ibis.memtable({"ts": ts}, schema={"ts": "timestamp(6)"})
    epoch = t.ts.cast("int64")
    result = con.execute(t.select(epoch=epoch, back=epoch.cast("timestamp")))
    assert result["epoch"].tolist() == [1704164645, 2538172800, -315619199]
    assert result["back"].tolist() == [x.replace(microsecond=0) for x in ts]


def test_timestamp_literal_with_offset_raises(con):
    tz = datetime.timezone(datetime.timedelta(hours=5.5))
    expr = ibis.literal(datetime.datetime(2020, 1, 2, 3, 4, 5, tzinfo=tz))
    with pytest.raises(com.UnsupportedOperationError, match="non-zero UTC offset"):
        con.compile(expr)


@pytest.mark.parametrize(
    ("schema", "ddl"),
    [
        pytest.param(
            ibis.schema({"a": "string", "b": "string(10)"}), None, id="string"
        ),
        pytest.param(ibis.schema({"ts": "timestamp(3)"}), None, id="timestamp_scale"),
        pytest.param(
            ibis.schema({"a": "string", "b": "binary"}),
            '("a" VARCHAR(32672), "b" VARCHAR(32672) FOR BIT DATA)',
            id="for_bit_data",
        ),
    ],
)
def test_schema_round_trip(con, temp_table, schema, ddl):
    if ddl is None:
        con.create_table(temp_table, schema=schema)
    else:
        with con._safe_raw_sql(f'CREATE TABLE "{temp_table}" {ddl}'):
            pass
    assert con.table(temp_table).schema() == schema
    assert con.get_schema(temp_table) == schema
    assert con.sql(f'SELECT * FROM "{temp_table}"').schema() == schema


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


def test_list_tables_database_argument(con, temp_table):
    schema = f"S{uuid.uuid4().hex.upper()}"[:20]

    with con._safe_raw_sql(f'CREATE SCHEMA "{schema}"'):
        pass
    try:
        con.create_table(temp_table, schema={"a": "int32"}, database=schema)
        assert temp_table not in con.list_tables()
        for database in (schema, (schema,), (None, schema)):
            assert con.list_tables(database=database) == [temp_table]
        with pytest.raises(com.UnsupportedArgumentError):
            con.list_tables(database=(DB2_DATABASE, schema))
    finally:
        con.drop_table(temp_table, database=schema, force=True)
        with con._safe_raw_sql(f'DROP SCHEMA "{schema}" RESTRICT'):
            pass


def test_get_schema_clamps_timestamp_scale_at_nine(con, temp_table):
    with con._safe_raw_sql(f'CREATE TABLE "{temp_table}" (x TIMESTAMP(12))'):
        pass
    expected = ibis.schema({"X": "timestamp(9)"})
    assert con.get_schema(temp_table) == expected
    assert con.table(temp_table).schema() == expected


def test_create_table_dataframe_uses_explicit_schema(con, temp_table):
    schema = ibis.schema({"id": "int64", "name": "string"})
    df = pd.DataFrame({"id": [0, 1], "name": [None, None]})
    con.create_table(temp_table, df, schema=schema)
    assert con.table(temp_table).schema() == schema
    result = con.table(temp_table).execute()
    assert len(result) == 2
    assert result["name"].isna().all()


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
    # ibm_db can't fetch long DECFLOAT values such as 1/999; the compiler casts them.
    n = 999
    t = ibis.memtable({"x": list(range(1, n + 1))})
    result = con.execute(t.mutate(r=func().over(order_by=t.x)).order_by("x"))
    assert len(result) == n
    assert result["r"].tolist() == pytest.approx(
        [expected(k, n) for k in range(1, n + 1)]
    )


_T = ibis.table({"a": "int64", "b": "int64", "x": "float64", "s": "string"})


@pytest.mark.parametrize(
    "expr",
    [
        pytest.param(_T.a ^ _T.b, id="xor"),
        pytest.param(_T.x.log10(), id="log10"),
        pytest.param(ibis.uuid(), id="uuid"),
        pytest.param(_T.s.strip(), id="strip"),
        pytest.param(_T.s.length(), id="length"),
        pytest.param(_T.s.substr(1), id="substr_start"),
        pytest.param(_T.s.capitalize(), id="capitalize"),
        pytest.param(
            ibis.table({"ts": "timestamp"}).ts + ibis.interval(days=1), id="interval"
        ),
    ],
)
def test_compiled_sql_round_trips(con, expr):
    sql = con.compile(expr.name("v").as_table())
    assert sg.parse_one(sql, read="db2").sql(dialect="db2") == sql


def test_insert_overwrite_keeps_values(con, temp_table, temp_table2):
    ts = datetime.datetime(2024, 1, 2, 3, 4, 5)
    t = con.create_table(
        temp_table,
        pd.DataFrame({"a": [5], "b": [3], "x": [100.0], "s": [" äbc"], "ts": [ts]}),
    )
    expr = t.select(
        xor=t.a ^ t.b,
        log10=t.x.log10(),
        strip=t.s.strip(),
        substr=t.s.substr(2),
        next_day=t.ts + ibis.interval(days=1),
    )
    con.create_table(temp_table2, expr.limit(0))
    con.insert(temp_table2, expr, overwrite=True)
    result = con.table(temp_table2).execute().iloc[0].tolist()
    assert result == [6, 2.0, "äbc", "bc", pd.Timestamp(2024, 1, 3, 3, 4, 5)]


def test_boolean_reductions(con):
    t = con.table("functional_alltypes")
    b = t.bool_col.cast("boolean")
    both = (t.int_col >= 0) & (t.int_col < 5)
    expr = t.aggregate(
        mn=b.min(),
        mx=b.max(),
        mn_where=b.min(where=b),
        mx_where=b.max(where=~b),
        all_both=both.all(),
    )
    assert expr.execute().iloc[0].tolist() == [False, True, True, False, False]

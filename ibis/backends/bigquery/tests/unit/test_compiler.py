from __future__ import annotations

import datetime
import time
from operator import floordiv, methodcaller, truediv

import pandas as pd
import pytest
from pytest import param

import ibis
import ibis.common.exceptions as com
import ibis.expr.datatypes as dt
import ibis.expr.operations as ops
from ibis import _
from ibis.backends.sql.compilers import BigQueryCompiler
from ibis.common.annotations import ValidationError

to_sql = ibis.bigquery.compile


@pytest.fixture(scope="module")
def alltypes():
    return ibis.table(
        ibis.schema(
            dict(
                id="int32",
                bool_col="boolean",
                tinyint_col="int8",
                smallint_col="int16",
                int_col="int32",
                bigint_col="int64",
                float_col="float32",
                double_col="float64",
                date_string_col="string",
                string_col="string",
                timestamp_col=dt.Timestamp(timezone="UTC"),
                year="int32",
                month="int32",
            )
        ),
        name="functional_alltypes",
    )


@pytest.mark.parametrize(
    ("case", "dtype"),
    [
        param(datetime.date(2017, 1, 1), dt.date, id="date"),
        param(pd.Timestamp("2017-01-01"), dt.date, id="timestamp_date"),
        param("2017-01-01", dt.date, id="string_date"),
        param(datetime.datetime(2017, 1, 1, 4, 55, 59), dt.timestamp, id="datetime"),
        param("2017-01-01 04:55:59", dt.timestamp, id="string_timestamp"),
        param(pd.Timestamp("2017-01-01 04:55:59"), dt.timestamp, id="timestamp"),
    ],
)
def test_literal_year(case, dtype, snapshot):
    expr = ibis.literal(case, type=dtype).year()
    snapshot.assert_match(to_sql(expr), "out.sql")


@pytest.mark.parametrize(
    ("case", "dtype"),
    [
        param(datetime.date(2017, 1, 1), dt.date, id="date"),
        param(pd.Timestamp("2017-01-01"), dt.date, id="timestamp_date"),
        param("2017-01-01", dt.date, id="string_date"),
        param(datetime.datetime(2017, 1, 1, 4, 55, 59), dt.timestamp, id="datetime"),
        param("2017-01-01 04:55:59", dt.timestamp, id="string_timestamp"),
        param(pd.Timestamp("2017-01-01 04:55:59"), dt.timestamp, id="timestamp"),
    ],
)
def test_day_of_week(case, dtype, snapshot):
    date_var = ibis.literal(case, type=dtype)

    expr = date_var.day_of_week.index()
    snapshot.assert_match(to_sql(expr), "index.sql")

    expr = date_var.day_of_week.full_name()
    snapshot.assert_match(to_sql(expr), "name.sql")


@pytest.mark.parametrize(
    ("case", "dtype"),
    [
        param("test of hash", dt.string, id="string"),
        param(b"test of hash", dt.binary, id="binary"),
    ],
)
def test_hash(case, dtype, snapshot):
    var = ibis.literal(case, type=dtype)
    expr = var.hash()
    snapshot.assert_match(to_sql(expr), "out.sql")


@pytest.mark.parametrize(("case", "dtype"), [("test", "string"), (b"test", "binary")])
@pytest.mark.parametrize("how", ["md5", "sha1", "sha256", "sha512"])
def test_hashbytes(case, how, dtype, snapshot):
    var = ibis.literal(case, type=dtype)
    expr = var.hashbytes(how).name("tmp")
    snapshot.assert_match(to_sql(expr), "out.sql")


@pytest.mark.parametrize(
    ("case", "unit"),
    (
        param(123456789, "s", id="s"),
        param(-123456789, "ms", id="ms"),
        param(123456789, "us", id="us"),
        param(1234567891011, "ns", id="ns"),
    ),
)
def test_integer_to_timestamp(case, unit, snapshot):
    expr = ibis.literal(case, type=dt.int64).as_timestamp(unit).name("tmp")
    snapshot.assert_match(to_sql(expr), "out.sql")


@pytest.mark.parametrize(
    ("case",),
    [
        param("a\\b\\c", id="escape_backslash"),
        param("a\ab\bc\fd\ne\rf\tg\vh", id="escape_ascii_sequences"),
        param("a'b\"c", id="escape_quote"),
        param("`~!@#$%^&*()_=+-|[]{};:/?<>", id="not_escape_special_characters"),
    ],
)
def test_literal_string(case, snapshot):
    expr = ibis.literal(case)
    snapshot.assert_match(to_sql(expr), "out.sql")


@pytest.mark.parametrize(
    ("case", "dtype"),
    [
        param(datetime.datetime(2017, 1, 1, 4, 55, 59), dt.timestamp, id="datetime"),
        param("2017-01-01 04:55:59", dt.timestamp, id="string_timestamp"),
        param(pd.Timestamp("2017-01-01 04:55:59"), dt.timestamp, id="timestamp"),
        param(datetime.time(4, 55, 59), dt.time, id="time"),
        param("04:55:59", dt.time, id="string_time"),
    ],
)
def test_literal_timestamp_or_time(case, dtype, snapshot):
    expr = ibis.literal(case, type=dtype).hour().name("tmp")
    snapshot.assert_match(to_sql(expr), "out.sql")


def test_projection_fusion_only_peeks_at_immediate_parent(snapshot):
    schema = [
        ("file_date", "timestamp"),
        ("PARTITIONTIME", "date"),
        ("val", "int64"),
    ]
    table = ibis.table(schema, name="unbound_table")
    table = table.filter(table.PARTITIONTIME < ibis.date("2017-01-01"))
    table = table.mutate(file_date=table.file_date.cast("date"))
    table = table.filter(table.file_date < ibis.date("2017-01-01"))
    table = table.mutate(XYZ=table.val * 2)
    expr = table.join(table.view()).select(table)
    snapshot.assert_match(to_sql(expr), "out.sql")


unit_full_names = {
    "Y": "year",
    "Q": "quarter",
    "M": "month",
    "W": "week",
    "D": "day",
    "h": "hour",
    "m": "minute",
    "s": "second",
    "ms": "millis",
    "us": "micros",
}


@pytest.mark.parametrize(
    ("unit", "func"),
    [
        ("Y", "timestamp"),
        ("Q", "timestamp"),
        ("M", "timestamp"),
        ("W", "timestamp"),
        ("D", "timestamp"),
        ("h", "timestamp"),
        ("m", "timestamp"),
        ("s", "timestamp"),
        ("ms", "timestamp"),
        ("us", "timestamp"),
        ("Y", "date"),
        ("Q", "date"),
        ("M", "date"),
        ("W", "date"),
        ("D", "date"),
        ("h", "time"),
        ("m", "time"),
        ("s", "time"),
        ("ms", "time"),
        ("us", "time"),
    ],
    ids=lambda p: unit_full_names.get(p, p),
)
def test_temporal_truncate(unit, func, snapshot):
    dtype = getattr(dt, func)
    t = ibis.table([("a", dtype)], name="t")
    expr = t.a.truncate(unit).name("tmp")
    snapshot.assert_match(to_sql(expr), "out.sql")


@pytest.mark.parametrize("kind", ["date", "time"])
def test_extract_temporal_from_timestamp(kind, snapshot):
    t = ibis.table([("ts", dt.timestamp)], name="t")
    expr = getattr(t.ts, kind)().name("tmp")
    snapshot.assert_match(to_sql(expr), "out.sql")


def test_now(snapshot):
    expr = ibis.now()
    snapshot.assert_match(to_sql(expr), "out.sql")


def test_binary(snapshot):
    t = ibis.table([("value", "double")], name="t")
    expr = t["value"].cast(dt.binary)
    snapshot.assert_match(to_sql(expr), "out.sql")


def test_substring(snapshot):
    t = ibis.table([("value", "string")], name="t")
    expr = t["value"].substr(3, 1).name("tmp")
    snapshot.assert_match(to_sql(expr), "out.sql")


def test_substring_neg_length():
    t = ibis.table([("value", "string")], name="t")
    expr = t["value"].substr(3, -1).name("tmp")
    with pytest.raises(
        Exception, match=r"Length parameter must be a non-negative value; got -1"
    ):
        to_sql(expr)


def test_bucket(snapshot):
    t = ibis.table([("value", "double")], name="t")
    buckets = [0, 1, 3]
    expr = t.value.bucket(buckets).name("tmp")
    snapshot.assert_match(to_sql(expr), "out.sql")


@pytest.mark.parametrize(
    ("kind", "begin", "end"),
    [
        param("preceding", None, 1, id="preceding"),
        param("following", 1, None, id="following"),
    ],
)
def test_window_unbounded(kind, begin, end, snapshot):
    t = ibis.table([("a", "int64")], name="t")
    kwargs = {kind: (begin, end)}
    expr = t.a.sum().over(ibis.window(**kwargs)).name("tmp")
    snapshot.assert_match(to_sql(expr), "out.sql")


def test_large_compile():
    """Tests that compiling a large expression tree finishes within a
    reasonable amount of time."""
    num_columns = 20
    num_joins = 7

    class MockBackend(ibis.backends.bigquery.Backend):
        pass

    names = [f"col_{i}" for i in range(num_columns)]
    schema = ibis.Schema(dict.fromkeys(names, "string"))
    ibis_client = MockBackend()
    table = ops.SQLQueryResult("select * from t", schema, ibis_client).to_expr()
    for _ in range(num_joins):  # noqa: F402
        table = table.mutate(dummy=ibis.literal(""))
        table_ = table.view()
        table = table.left_join(table_, ["dummy"]).select(table_)

    start = time.time()
    table.compile()
    delta = time.time() - start
    assert delta < 10


@pytest.mark.parametrize(
    ("operation", "keywords"),
    [
        param("union", {"distinct": False}, id="union_all"),
        param("union", {"distinct": True}, id="union_distinct"),
        param("intersect", {}, id="intersect"),
        param("difference", {}, id="difference"),
    ],
)
def test_set_operation(operation, keywords, snapshot):
    t0 = ibis.table([("a", "int64")], name="t0")
    t1 = ibis.table([("a", "int64")], name="t1")
    expr = getattr(t0, operation)(t1, **keywords)
    snapshot.assert_match(to_sql(expr), "out.sql")


def test_geospatial_point(snapshot):
    t = ibis.table([("lon", "float64"), ("lat", "float64")], name="t")
    expr = t.lon.point(t.lat).name("tmp")
    snapshot.assert_match(to_sql(expr), "out.sql")


def test_geospatial_azimuth(snapshot):
    t = ibis.table([("p0", "point"), ("p1", "point")], name="t")
    expr = t.p0.azimuth(t.p1).name("tmp")
    snapshot.assert_match(to_sql(expr), "out.sql")


def test_geospatial_unary_union(snapshot):
    t = ibis.table([("geog", "geography")], name="t")
    expr = t.geog.unary_union().name("tmp")
    snapshot.assert_match(to_sql(expr), "out.sql")


@pytest.mark.parametrize(
    "operation",
    [
        "area",
        "as_binary",
        "as_text",
        "centroid",
        "end_point",
        "geometry_type",
        "length",
        "n_points",
        "perimeter",
        "start_point",
    ],
)
def test_geospatial_unary(operation, snapshot):
    t = ibis.table([("geog", "geography")], name="t")
    method = methodcaller(operation)
    expr = method(t.geog).name("tmp")
    snapshot.assert_match(to_sql(expr), "out.sql")


@pytest.mark.parametrize(
    ("operation", "arg"), [("buffer", 5.2), ("point_n", 3)], ids=["buffer", "point_n"]
)
def test_geospatial_unary_positional_only(operation, arg, snapshot):
    t = ibis.table([("geog", "geography")], name="t")
    method = methodcaller(operation, arg)
    expr = method(t.geog).name("tmp")
    snapshot.assert_match(to_sql(expr), "out.sql")


@pytest.mark.parametrize(
    ("operation", "keywords"),
    [
        param("contains", {}, id="contains"),
        param("covers", {}, id="covers"),
        param("covered_by", {}, id="covered_by"),
        param("d_within", {"distance": 5.2}, id="d_within"),
        param("difference", {}, id="difference"),
        param("disjoint", {}, id="disjoint"),
        param("distance", {}, id="distance"),
        param("geo_equals", {}, id="geo_equals"),
        param("intersection", {}, id="intersection"),
        param("intersects", {}, id="intersects"),
        param("max_distance", {}, id="max_distance"),
        param("touches", {}, id="touches"),
        param("union", {}, id="union"),
        param("within", {}, id="within"),
    ],
)
def test_geospatial_binary(operation, keywords, snapshot):
    t = ibis.table([("geog0", "geography"), ("geog1", "geography")], name="t")
    expr = getattr(t.geog0, operation)(t.geog1, **keywords).name("tmp")
    snapshot.assert_match(to_sql(expr), "out.sql")


@pytest.mark.parametrize("operation", ["x_max", "x_min", "y_max", "y_min"])
def test_geospatial_minmax(operation, snapshot):
    t = ibis.table([("geog", "geography")], name="t")
    expr = getattr(t.geog, operation)().name("tmp")
    snapshot.assert_match(to_sql(expr), "out.sql")


@pytest.mark.parametrize("dimension_name", ["x", "y"])
def test_geospatial_xy(dimension_name, snapshot):
    t = ibis.table([("pt", "point")], name="t")
    expr = getattr(t.pt, dimension_name)().name("tmp")
    snapshot.assert_match(to_sql(expr), "out.sql")


def test_geospatial_simplify(snapshot):
    t = ibis.table([("geog", "geography")], name="t")
    expr = t.geog.simplify(tolerance=5.2, preserve_collapsed=False).name("tmp")
    snapshot.assert_match(to_sql(expr), "out.sql")


def test_geospatial_simplify_error():
    t = ibis.table([("geog", "geography")], name="t")
    expr = t.geog.simplify(tolerance=5.2, preserve_collapsed=True).name("tmp")
    with pytest.raises(
        Exception, match="simplify does not support preserving collapsed geometries"
    ):
        to_sql(expr)


def test_timestamp_accepts_date_literals(alltypes):
    date_string = "2009-03-01"
    p = ibis.param(dt.timestamp).name("param_0")
    expr = alltypes.mutate(param=p)
    params = {p: date_string}
    result = to_sql(expr, params=params)
    assert "2009-03-01T00:00:00" in result


@pytest.mark.parametrize("distinct", [True, False])
def test_union(alltypes, distinct, snapshot):
    expr = alltypes.union(alltypes, distinct=distinct)
    snapshot.assert_match(to_sql(expr), "out.sql")


@pytest.mark.parametrize("op", [truediv, floordiv])
def test_divide_by_zero(alltypes, op, snapshot):
    expr = op(alltypes.double_col, 0)
    snapshot.assert_match(to_sql(expr), "out.sql")


def test_identical_to(alltypes, snapshot):
    expr = alltypes.filter(
        _.string_col.identical_to("a") & _.date_string_col.identical_to("b")
    )
    snapshot.assert_match(to_sql(expr), "out.sql")


def test_to_timestamp_no_timezone(alltypes, snapshot):
    expr = alltypes.date_string_col.as_timestamp("%F")
    snapshot.assert_match(to_sql(expr), "out.sql")


def test_to_timestamp_timezone(alltypes, snapshot):
    expr = (alltypes.date_string_col + " America/New_York").as_timestamp("%F %Z")
    snapshot.assert_match(to_sql(expr), "out.sql")


@pytest.mark.parametrize(
    "window",
    [
        param(
            ibis.window(
                preceding=1, following=0, group_by="year", order_by="timestamp_col"
            ),
            id="prec_current",
        ),
        param(
            ibis.window(
                preceding=0, following=2, group_by="year", order_by="timestamp_col"
            ),
            id="current_foll",
        ),
        param(
            ibis.window(preceding=(4, 2), group_by="year", order_by="timestamp_col"),
            id="prec_prec",
        ),
    ],
)
def test_window_function(alltypes, window, snapshot):
    expr = alltypes.mutate(win_avg=_.float_col.mean().over(window))
    snapshot.assert_match(to_sql(expr), "out.sql")


@pytest.mark.parametrize(
    "window",
    [
        param(
            ibis.range_window(
                preceding=1, following=0, group_by="year", order_by="month"
            ),
            id="prec_foll",
        ),
        param(
            ibis.range_window(
                preceding=(4, 2), group_by="year", order_by="timestamp_col"
            ),
            id="prec_prec",
        ),
    ],
)
def test_range_window_function(alltypes, window, snapshot):
    expr = alltypes.mutate(two_month_avg=_.float_col.mean().over(window))
    snapshot.assert_match(to_sql(expr), "out.sql")


@pytest.mark.parametrize(
    "preceding",
    [
        param(5, id="five"),
        param(
            ibis.interval(nanoseconds=1),
            id="nanos",
            marks=pytest.mark.xfail(raises=com.UnsupportedOperationError),
        ),
        param(ibis.interval(microseconds=1), id="micros"),
        param(ibis.interval(seconds=1), id="seconds"),
        param(ibis.interval(minutes=1), id="minutes"),
        param(ibis.interval(hours=1), id="hours"),
        param(ibis.interval(days=1), id="days"),
        param(2 * ibis.interval(days=1), id="two_days"),
        param(ibis.interval(weeks=1), id="week"),
    ],
)
def test_trailing_range_window(alltypes, preceding, snapshot):
    w = ibis.trailing_range_window(preceding=preceding, order_by="timestamp_col")
    expr = alltypes.mutate(win_avg=_.float_col.mean().over(w))
    snapshot.assert_match(to_sql(expr), "out.sql")


@pytest.mark.parametrize("distinct1", [True, False])
@pytest.mark.parametrize("distinct2", [True, False])
def test_union_cte(alltypes, distinct1, distinct2, snapshot):
    t = alltypes
    expr1 = t.group_by(t.string_col).agg(metric=t.double_col.sum())
    expr2 = expr1.view()
    expr3 = expr1.view()
    expr = expr1.union(expr2, distinct=distinct1).union(expr3, distinct=distinct2)
    snapshot.assert_match(to_sql(expr), "out.sql")


@pytest.mark.parametrize("funcname", ["sum", "mean"])
def test_bool_reducers(alltypes, funcname, snapshot):
    method = methodcaller(funcname)
    expr = method(alltypes.bool_col)
    snapshot.assert_match(to_sql(expr), "out.sql")


def test_bool_reducers_where_simple(alltypes, snapshot):
    b = alltypes.bool_col
    m = alltypes.month
    expr = b.mean(where=m > 6)
    snapshot.assert_match(to_sql(expr), "out.sql")


def test_bool_reducers_where_conj(alltypes, snapshot):
    b = alltypes.bool_col
    m = alltypes.month
    expr2 = b.sum(where=((m > 6) & (m < 10)))
    snapshot.assert_match(to_sql(expr2), "out.sql")


@pytest.mark.parametrize("agg", ["approx_median", "approx_nunique"])
@pytest.mark.parametrize(
    "where",
    [param(lambda _: None, id="no_filter"), param(lambda t: t.month > 0, id="filter")],
)
def test_approx(alltypes, agg, where, snapshot):
    d = alltypes.double_col
    method = methodcaller(agg, where=where(alltypes))
    expr = method(d)
    snapshot.assert_match(to_sql(expr), "out.sql")


@pytest.mark.parametrize("funcname", ["bit_and", "bit_or", "bit_xor"])
@pytest.mark.parametrize(
    "where",
    [
        param(lambda _: None, id="no_filter"),
        param(lambda t: t.bigint_col > 0, id="filter"),
    ],
)
def test_bit(alltypes, funcname, where, snapshot):
    method = methodcaller(funcname, where=where(alltypes))
    expr = method(alltypes.int_col)
    snapshot.assert_match(to_sql(expr), "out.sql")


@pytest.mark.parametrize("how", ["pop", "sample"])
def test_cov(alltypes, how, snapshot):
    d = alltypes.double_col
    expr = d.cov(d, how=how)
    snapshot.assert_match(to_sql(expr), "out.sql")


def test_cov_invalid_how(alltypes):
    d = alltypes.double_col

    with pytest.raises(ValidationError):
        d.cov(d, how="error")


def test_compile_toplevel(snapshot):
    t = ibis.table([("foo", "double")], name="t0")

    # it works!
    expr = t.foo.sum()
    result = to_sql(expr)
    snapshot.assert_match(result, "out.sql")


def test_scalar_param_scope(alltypes):
    t = alltypes
    param = ibis.param("timestamp")
    result = to_sql(t.mutate(param=param), params={param: "2017-01-01"})
    assert "2017-01-01T00:00:00" in result


def test_cast_float_to_int(alltypes, snapshot):
    expr = alltypes.double_col.cast("int64")
    result = to_sql(expr)
    snapshot.assert_match(result, "out.sql")


def test_unnest(snapshot):
    table = ibis.table(
        dict(
            rowindex="int",
            repeated_struct_col=dt.Array(
                dt.Struct(
                    dict(
                        nested_struct_col=dt.Array(
                            dt.Struct(
                                dict(
                                    doubly_nested_array="array<int>",
                                    doubly_nested_field="string",
                                )
                            )
                        )
                    )
                )
            ),
        ),
        name="array_test",
    )
    repeated_struct_col = table.repeated_struct_col

    # Works as expected :-)
    result = ibis.bigquery.compile(
        table.select("rowindex", repeated_struct_col.unnest())
    )
    snapshot.assert_match(result, "out_one_unnest.sql")

    result = ibis.bigquery.compile(
        table.select(
            "rowindex", level_one=repeated_struct_col.unnest().nested_struct_col
        ).select(level_two=lambda t: t.level_one.unnest())
    )
    snapshot.assert_match(result, "out_two_unnests.sql")


@pytest.mark.parametrize(
    "fieldname, expected",
    [
        ("TryCast(b, Float64)", "TryCast_b_Float64"),
        ("Cast(b, Int64)", "Cast_b_Int64"),
        ("that, is, a, lot, of, spaces", "that_is_a_lot_of_spaces"),
    ],
)
def test_field_names_strip_whitespace(fieldname, expected):
    assert BigQueryCompiler._gen_valid_name(fieldname) == expected


def test_subquery_scalar_params(snapshot):
    t = ibis.table(
        schema={
            "float_col": "float64",
            "timestamp_col": "timestamp",
            "string_col": "string",
        },
        name="alltypes",
    )
    p = ibis.param("timestamp").name("my_param")
    expr = (
        t.filter(lambda t: t.timestamp_col < p)
        .group_by("string_col")
        .aggregate(foo=lambda t: t.float_col.sum())
        .foo.count()
        .name("count")
    )
    result = ibis.to_sql(expr, params={p: "20140101"}, dialect="bigquery")
    snapshot.assert_match(result, "out.sql")


def test_time_from_hms_with_micros(snapshot):
    literal = ibis.literal(datetime.time(12, 34, 56, 789101))
    result = ibis.to_sql(literal, dialect="bigquery")
    snapshot.assert_match(result, "micros.sql")

    literal = ibis.literal(datetime.time(12, 34, 56))
    result = ibis.to_sql(literal, dialect="bigquery")
    snapshot.assert_match(result, "no_micros.sql")


@pytest.mark.parametrize(
    "quantiles",
    [
        param(0.5, id="scalar"),
        param(1 / 3, id="tricky-scalar"),
        param([0.25, 0.5, 0.75], id="array"),
        param([0.5, 0.25, 0.75], id="shuffled-array"),
        param([0, 0.25, 0.5, 0.75, 1], id="complete-array"),
    ],
)
def test_approx_quantiles(alltypes, quantiles, snapshot):
    query = alltypes.double_col.approx_quantile(quantiles).name("qs")
    result = ibis.to_sql(query, dialect="bigquery")
    snapshot.assert_match(result, "out.sql")


def test_unreasonably_long_name():
    expr = ibis.literal("hello, world!").name("a" * 301)
    with pytest.raises(
        com.IbisError,
        match="BigQuery does not allow column names longer than 300 characters",
    ):
        ibis.to_sql(expr, dialect="bigquery")


def test_pivot_longer_uses_native_unpivot(snapshot):
    t = ibis.table(dict(artist="string", wk1="int64", wk2="int64"), name="t")
    expr = t.pivot_longer(["wk1", "wk2"], names_to="week", values_to="rank")
    result = to_sql(expr)
    assert "UNPIVOT" in result
    # default (values_drop_na=False) keeps NULLs, matching pivot_longer's
    # behavior on every other backend, unlike UNPIVOT's own EXCLUDE NULLS
    # default -- must be stated explicitly, not left to BigQuery's default.
    assert "INCLUDE NULLS" in result
    assert "EXCLUDE NULLS" not in result
    snapshot.assert_match(result, "out.sql")


def test_pivot_longer_values_drop_na_uses_exclude_nulls(snapshot):
    t = ibis.table(dict(artist="string", wk1="int64", wk2="int64"), name="t")
    expr = t.pivot_longer(
        ["wk1", "wk2"], names_to="week", values_to="rank", values_drop_na=True
    )
    result = to_sql(expr)
    assert "EXCLUDE NULLS" in result
    assert "INCLUDE NULLS" not in result
    snapshot.assert_match(result, "out.sql")


def test_pivot_longer_multi_names_to_falls_back(snapshot):
    # UNPIVOT only ever produces a single name column, so a call needing
    # more than one `names_to` column can't be expressed natively.
    t = ibis.table(dict(id="int64", x_a="int64", x_b="int64"), name="t")
    expr = t.pivot_longer(
        ["x_a", "x_b"],
        names_to=["metric", "grp"],
        names_pattern=r"(x)_(a|b)",
        values_to="val",
    )
    result = to_sql(expr)
    assert "UNPIVOT" not in result
    snapshot.assert_match(result, "out.sql")


def test_pivot_longer_casts_mismatched_types(snapshot):
    # BigQuery's UNPIVOT IN-list requires every column to share the exact
    # same type; ibis's schema unifies int64/float64 columns to float64, so
    # each column must be cast before entering the IN-list to match.
    t = ibis.table(dict(artist="string", wk1="int64", wk2="float64"), name="t")
    expr = t.pivot_longer(["wk1", "wk2"], names_to="week", values_to="rank")
    result = to_sql(expr)
    assert result.count("CAST(") == 1
    assert "AS FLOAT64" in result
    snapshot.assert_match(result, "out.sql")


@pytest.mark.parametrize(
    ("columns", "kwargs"),
    [
        param(
            ["wk1", "wk2"],
            dict(names_pattern=r"wk(\d)", names_transform=float),
            id="float_names",
        ),
        param(
            ["wk1", "wk2"],
            dict(names_transform=lambda s: datetime.date(2020, 1, int(s[-1]))),
            id="date_names",
        ),
        param(["wk1", "wk2"], dict(names_transform={"wk1": 1}.get), id="null_name"),
        param(
            ["wk1", "wk2"],
            dict(
                names_pattern=r"wk(\d)",
                names_transform=lambda s: ibis.literal(s).cast("int32"),
            ),
            id="expr_names",
        ),
        param(
            ["wk1", "wk2"], dict(names_transform=lambda s: s == "wk1"), id="bool_names"
        ),
        param(["value", "wk2"], {}, id="values_to_collides"),
        param(["wk1", "name"], {}, id="names_to_collides"),
    ],
)
def test_pivot_longer_falls_back(columns, kwargs):
    t = ibis.table(dict(k="string", **dict.fromkeys(columns, "int64")), name="t")
    result = to_sql(t.pivot_longer(columns, **kwargs))
    assert "UNPIVOT" not in result

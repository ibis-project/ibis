from __future__ import annotations

import os
import random
import subprocess
import sys
from datetime import datetime

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from pytest import param

import ibis
import ibis.common.exceptions as com
import ibis.expr.datatypes as dt
from ibis.conftest import LINUX, SANDBOXED, not_windows
from ibis.util import gen_name


@pytest.fixture(scope="session")
def ext_directory(tmpdir_factory):
    # A session-scoped temp directory to cache extension downloads per session.
    # Coupled with the xdist_group below, this ensures that the extension
    # loading tests always run in the same process and a common temporary
    # directory isolated from other duckdb tests, avoiding issues with
    # downloading extensions in parallel.
    return str(tmpdir_factory.mktemp("exts"))


@pytest.mark.xfail(
    LINUX and SANDBOXED,
    reason="nix on linux cannot download duckdb extensions or data due to sandboxing",
    raises=duckdb.IOException,
)
@pytest.mark.xdist_group(name="duckdb-extensions")
def test_connect_extensions(ext_directory):
    con = ibis.duckdb.connect(
        extensions=["s3", "sqlite"],
        extension_directory=ext_directory,
    )
    results = con.raw_sql(
        """
        SELECT loaded FROM duckdb_extensions()
        WHERE extension_name = 'httpfs' OR extension_name = 'sqlite'
        """
    ).fetchall()
    assert all(loaded for (loaded,) in results)


@pytest.mark.xfail(
    LINUX and SANDBOXED,
    reason="nix on linux cannot download duckdb extensions or data due to sandboxing",
    raises=duckdb.IOException,
)
@pytest.mark.xdist_group(name="duckdb-extensions")
def test_load_extension(ext_directory):
    con = ibis.duckdb.connect(extension_directory=ext_directory)
    con.load_extension("s3")
    con.load_extension("sqlite")
    results = con.raw_sql(
        """
        SELECT loaded FROM duckdb_extensions()
        WHERE extension_name = 'httpfs' OR extension_name = 'sqlite'
        """
    ).fetchall()
    assert all(loaded for (loaded,) in results)


def test_cross_db(tmpdir):
    path1 = str(tmpdir.join("test1.ddb"))
    with duckdb.connect(path1) as con1:
        con1.execute("CREATE SCHEMA foo")
        con1.execute("CREATE TABLE t1 (x BIGINT)")
        con1.execute("CREATE TABLE foo.t1 (x BIGINT)")

    path2 = str(tmpdir.join("test2.ddb"))
    con2 = ibis.duckdb.connect(path2)
    t2 = con2.create_table("t2", schema=ibis.schema(dict(x="int")))

    con2.attach(path1, name="test1", read_only=True)

    t1_from_con2 = con2.table("t1", database="test1.main")
    assert t1_from_con2.schema() == t2.schema()
    assert t1_from_con2.execute().equals(t2.execute())

    foo_t1_from_con2 = con2.table("t1", database="test1.foo")

    assert foo_t1_from_con2.schema() == t2.schema()
    assert foo_t1_from_con2.execute().equals(t2.execute())


def test_attach_detach(tmpdir):
    path1 = str(tmpdir.join("test1.ddb"))
    with duckdb.connect(path1):
        pass

    path2 = str(tmpdir.join("test2.ddb"))
    con2 = ibis.duckdb.connect(path2)

    # default name
    name = "test1"
    assert name not in con2.list_catalogs()

    con2.attach(path1)
    assert name in con2.list_catalogs()

    con2.detach(name)
    assert name not in con2.list_catalogs()

    # passed-in name
    name = "test_foo"
    assert name not in con2.list_catalogs()

    con2.attach(path1, name=name)
    assert name in con2.list_catalogs()

    con2.detach(name)
    assert name not in con2.list_catalogs()

    with pytest.raises(duckdb.BinderException):
        con2.detach(name)


@pytest.mark.parametrize(
    ("scale", "expected_scale"),
    [
        param(None, 6, id="default"),
        param(0, 0, id="seconds"),
        param(3, 3, id="millis"),
        param(6, 6, id="micros"),
        param(9, 9, id="nanos"),
    ],
)
def test_create_table_with_timestamp_scales(con, scale, expected_scale):
    schema = ibis.schema(dict(ts=dt.Timestamp(scale=scale)))
    expected = ibis.schema(dict(ts=dt.Timestamp(scale=expected_scale)))
    name = gen_name("duckdb_timestamp_scale")
    t = con.create_table(name, schema=schema, temp=True)
    assert t.schema() == expected


def test_config_options(con):
    a_first = {"a": [None, 1]}
    a_last = {"a": [1, None]}
    nulls_first = pa.Table.from_pydict(a_first, schema=pa.schema([("a", pa.float64())]))
    nulls_last = pa.Table.from_pydict(a_last, schema=pa.schema([("a", pa.float64())]))

    t = ibis.memtable(a_last)

    expr = t.order_by("a")

    assert con.to_pyarrow(expr) == nulls_last

    con.settings["null_order"] = "nulls_first"

    assert con.to_pyarrow(expr) == nulls_first


def test_config_options_bad_option(con):
    with pytest.raises(duckdb.CatalogException):
        con.settings["not_a_valid_option"] = "oopsie"

    with pytest.raises(KeyError):
        con.settings["i_didnt_set_this"]


def test_insert(con):
    name = ibis.util.guid()

    t = con.create_table(name, schema=ibis.schema({"a": "int64"}), temp=True)

    con.insert(name, obj=pd.DataFrame({"a": [1, 2]}))
    assert t.count().execute() == 2

    con.insert(name, obj=pd.DataFrame({"a": [1, 2]}))
    assert t.count().execute() == 4

    con.insert(name, obj=pd.DataFrame({"a": [1, 2]}), overwrite=True)
    assert t.count().execute() == 2

    con.insert(name, t)
    assert t.count().execute() == 4

    con.insert(name, [{"a": 1}, {"a": 2}], overwrite=True)
    assert t.count().execute() == 2

    con.insert(name, [(1,), (2,)])
    assert t.count().execute() == 4

    con.insert(name, {"a": [1, 2]}, overwrite=True)
    assert t.count().execute() == 2


def test_to_other_sql(con, snapshot):
    t = con.table("functional_alltypes")

    sql = ibis.to_sql(t, dialect="snowflake")
    snapshot.assert_match(sql, "out.sql")


def test_insert_preserves_column_case(con):
    name1 = ibis.util.guid()
    name2 = ibis.util.guid()

    df1 = pd.DataFrame([[1], [2], [3], [4]], columns=["FTHG"])
    df2 = pd.DataFrame([[5], [6], [7], [8]], columns=["FTHG"])

    t1 = con.create_table(name1, df1, temp=True)
    assert t1.count().execute() == 4

    t2 = con.create_table(name2, df2, temp=True)
    con.insert(name1, t2)
    assert t1.count().execute() == 8


def test_default_backend():
    # use subprocess to avoid mutating state across tests
    script = """\
import pandas as pd

import ibis

df = pd.DataFrame({"a": [1, 2, 3]})

t = ibis.memtable(df)

expr = t.a.sum()

# run twice to ensure that we hit the optimizations in
# `_default_backend`
for _ in range(2):
    assert expr.execute() == df.a.sum()"""

    assert ibis.options.default_backend is None
    subprocess.run([sys.executable, "-c", script], check=True)
    assert ibis.options.default_backend is None


@pytest.mark.parametrize(
    "url",
    [
        param(lambda p: p, id="no-scheme-duckdb-ext"),
        param(lambda p: f"duckdb://{p}", id="absolute-path"),
        param(
            lambda p: f"duckdb://{os.path.relpath(p)}",
            # hard to test in CI since tmpdir & cwd are on different drives
            marks=[not_windows],
            id="relative-path",
        ),
        param(lambda _: "duckdb://", id="in-memory-empty"),
        param(lambda _: "duckdb://:memory:", id="in-memory-explicit"),
        param(lambda p: f"duckdb://{p}?read_only=1", id="duckdb_read_write_int"),
        param(lambda p: f"duckdb://{p}?read_only=False", id="duckdb_read_write_upper"),
        param(lambda p: f"duckdb://{p}?read_only=false", id="duckdb_read_write_lower"),
    ],
)
def test_connect_duckdb(url, tmp_path):
    path = os.path.abspath(tmp_path / "test.duckdb")
    with duckdb.connect(path):
        pass
    con = ibis.connect(url(path))
    one = ibis.literal(1)
    assert con.execute(one) == 1


@pytest.mark.parametrize(
    "out_method, extension", [("to_csv", "csv"), ("to_parquet", "parquet")]
)
def test_connect_local_file(out_method, extension, tmp_path):
    df = pd.DataFrame({"a": [1, 2, 3]})
    path = tmp_path / f"out.{extension}"
    getattr(df, out_method)(path)
    con = ibis.connect(path)
    t = next(iter(con.tables.values()))
    assert not t.head().execute().empty


@not_windows
def test_invalid_connect(tmp_path):
    url = f"duckdb://{tmp_path}?read_only=invalid_value"
    with pytest.raises(ValueError):
        ibis.connect(url)


def test_list_tables(con):
    assert {
        "astronauts",
        "awards_players",
        "batting",
        "diamonds",
        "functional_alltypes",
        "win",
    }.issubset(con.list_tables())

    icecream_table = ["ice_cream"]

    assert con.list_tables(database="shops") == icecream_table
    assert con.list_tables(database=("shops",)) == icecream_table


def test_settings_repr():
    con = ibis.duckdb.connect()
    view = repr(con.settings)
    assert "name" in view
    assert "value" in view


def test_connect_named_in_memory_db():
    con_named_db = ibis.duckdb.connect(":memory:mydb")

    con_named_db.create_table("ork", schema=ibis.schema(dict(bork="int32")))
    assert "ork" in con_named_db.list_tables()

    con_named_db_2 = ibis.duckdb.connect(":memory:mydb")
    assert "ork" in con_named_db_2.list_tables()

    unnamed_memory_db = ibis.duckdb.connect(":memory:")
    assert "ork" not in unnamed_memory_db.list_tables()

    default_memory_db = ibis.duckdb.connect()
    assert "ork" not in default_memory_db.list_tables()


@pytest.mark.parametrize(
    "database_file",
    [
        "with spaces.ddb",
        "space catalog.duckdb.db",
    ],
)
def test_create_table_quoting(database_file, tmp_path):
    conn = ibis.duckdb.connect(tmp_path / database_file)
    t = conn.create_table("t", {"a": [0, 1, 2]})
    result = set(conn.execute(t.a))
    assert result == {0, 1, 2}


@pytest.mark.parametrize(
    ("url", "method_name"),
    [
        ("hf://datasets/datasets-examples/doc-formats-csv-1/data.csv", "read_csv"),
        ("hf://datasets/datasets-examples/doc-formats-jsonl-1/data.jsonl", "read_json"),
        (
            "hf://datasets/datasets-examples/doc-formats-parquet-1/data/train-00000-of-00001.parquet",
            "read_parquet",
        ),
    ],
    ids=["csv", "jsonl", "parquet"],
)
@pytest.mark.xfail(
    LINUX and SANDBOXED,
    reason="nix on linux is not allowed to access the network and cannot download the httpfs extension",
    raises=duckdb.Error,
)
def test_hugging_face(con, url, method_name):
    method = getattr(con, method_name)
    t = method(url)
    assert t.count().execute() > 0


def test_multiple_tables_with_the_same_name(tmp_path):
    # check within the same database
    path = tmp_path / "test1.ddb"
    with duckdb.connect(str(path)) as con:
        con.execute("CREATE TABLE t (x INT)")
        con.execute("CREATE SCHEMA s")
        con.execute("CREATE TABLE s.t (y STRING)")

    con = ibis.duckdb.connect(path)
    t1 = con.table("t")
    t2 = con.table("t", database="s")
    assert t1.schema() == ibis.schema({"x": "int32"})
    assert t2.schema() == ibis.schema({"y": "string"})

    path = tmp_path / "test2.ddb"
    with duckdb.connect(str(path)) as c:
        c.execute("CREATE TABLE t (y DOUBLE[])")

    # attach another catalog and check that too
    con.attach(path, name="w")
    t1 = con.table("t")
    t2 = con.table("t", database="s")
    assert t1.schema() == ibis.schema({"x": "int32"})
    assert t2.schema() == ibis.schema({"y": "string"})

    t3 = con.table("t", database="w.main")

    assert t3.schema() == ibis.schema({"y": "array<float64>"})


@pytest.mark.parametrize(
    "input",
    [
        {"columns": {"lat": "double", "lon": "float", "geom": "geometry"}},
        {"types": {"geom": "geometry", "lon": "float"}},
    ],
    ids=["columns", "types"],
)
@pytest.mark.parametrize("all_varchar", [True, False], ids=["varchar", "not_varchar"])
@pytest.mark.xfail(
    LINUX and SANDBOXED,
    reason="nix on linux cannot download duckdb extensions or data due to sandboxing",
    raises=duckdb.IOException,
)
@pytest.mark.xdist_group(name="duckdb-extensions")
def test_read_csv_with_types(tmp_path, input, all_varchar):
    con = ibis.duckdb.connect()
    data = b"""\
lat,lon,geom
1.0,2.0,POINT (1 2)
2.0,3.0,POINT (2 3)"""
    path = tmp_path / "data.csv"
    path.write_bytes(data)
    t = con.read_csv(path, all_varchar=all_varchar, **input)
    assert t.schema()["geom"].is_geospatial()


def test_pyarrow_batches_chunk_size(con):  # 10443
    t = ibis.memtable(
        {
            "id": np.arange(10_000),
            "name": random.choices(["Alice", "Bob", "Carol", "Dave"], k=10_000),  # noqa: S311
            "age": random.choices(range(20, 71), k=10_000),  # noqa: S311
        }
    )
    batches = con.to_pyarrow_batches(t, chunk_size=4096)
    assert len(next(batches)) == 4096
    assert len(next(batches)) == 4096

    batches = con.to_pyarrow_batches(t, chunk_size=800)
    assert len(next(batches)) == 800
    assert len(next(batches)) == 800

    batches = con.to_pyarrow_batches(t, chunk_size=-1)
    with pytest.raises(TypeError):
        next(batches)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(obj=ibis.memtable({"a": [None]})),
        dict(obj=ibis.memtable({"a": [None]}), schema=ibis.schema({"a": "null"})),
        dict(schema=ibis.schema({"a": "null"})),
    ],
    ids=["obj", "obj-schema", "schema"],
)
def test_create_table_with_nulls(con, kwargs):
    t = ibis.memtable({"a": [None]})
    schema = t.schema()

    assert schema == ibis.schema({"a": "null"})
    assert schema.null_fields == ("a",)

    name = gen_name("duckdb_all_nulls")

    with pytest.raises(com.IbisTypeError, match="NULL typed columns"):
        con.create_table(name, **kwargs)


def test_create_temp_table_in_nondefault_schema():
    con = ibis.duckdb.connect()
    database = gen_name("nondefault_schema")
    con.create_database(database)
    con.con.execute(f"USE {database}")
    con.create_table("foo", {"id": [1, 2, 3]}, temp=True)

    assert not con.list_tables(database=database) and not con.list_tables()
    assert con.list_tables(database="main") == ["foo"]


@pytest.mark.parametrize("temp", [False, True])
def test_create_table_from_in_memory_data(temp):
    con = ibis.duckdb.connect()
    con.create_table("foo", pd.DataFrame({"id": [1, 2, 3]}), temp=temp)

    assert con.list_tables() == ["foo"]
    assert con.con.execute("SHOW TABLES").fetchall() == [("foo",)]


def test_create_table_with_quoted_columns():
    con = ibis.duckdb.connect()
    name = gen_name("quoted_columns_table")
    df = pd.DataFrame(
        {"group": ["G1"], "value": ["E1"], "id": [1], "date": [datetime(2025, 5, 13)]}
    )
    con.create_table(name, df, temp=True)
    assert con.list_tables() == [name]


def test_create_table_with_out_of_order_columns(con):
    name = gen_name("out_of_order_columns_table")
    df = pd.DataFrame({"value": ["E1"], "id": [1], "date": [datetime(2025, 5, 13)]})
    schema = ibis.schema({"id": "int", "value": "str", "date": "timestamp"})
    assert list(df.columns) == ["value", "id", "date"]
    assert list(schema.names) == ["id", "value", "date"]
    con.create_table(name, df, schema=schema, temp=True)


@pytest.mark.parametrize(
    "converter",
    [
        lambda expr: expr.to_pyarrow().to_pylist(),
        lambda expr: expr.to_pandas().tolist(),
    ],
    ids=["pyarrow", "pandas"],
)
def test_basic_enum_schema_inference(con, converter):
    name = gen_name("basic_enum_schema_inference")
    con.con.execute(
        f"CREATE TEMP TABLE {name} AS "
        "SELECT CAST('a' AS ENUM('a', 'b')) e UNION ALL "
        "SELECT CAST('b' AS ENUM('a', 'b')) e"
    )
    t = con.table(name)
    assert t.e.type() == dt.string
    assert set(converter(t.e)) == {"a", "b"}


def test_insert_map_from_records():
    con = ibis.duckdb.connect()
    schema = ibis.schema(
        [
            ("id", "string"),
            ("filter", "map<string, array<string>>"),
        ]
    )
    rows = [
        {"id": "1", "filter": {"field": ["a", "b"]}},
        {"id": "2", "filter": {"other": ["c"]}},
        {"id": "3", "filter": {}},
        {"id": "4", "filter": None},
    ]

    con.create_table("tmp", schema=schema, overwrite=True)
    con.insert("tmp", rows)
    assert con.table("tmp").order_by("id").execute().to_dict("records") == rows

    t2 = con.create_table("tmp2", rows, schema=schema, overwrite=True)
    assert t2.order_by("id").execute().to_dict("records") == rows

    con.upsert(
        "tmp",
        [
            {"id": "2", "filter": {"updated": ["d"]}},
            {"id": "5", "filter": {"e": ["f"]}},
        ],
        on="id",
    )
    assert con.table("tmp").order_by("id").execute().to_dict("records") == [
        {"id": "1", "filter": {"field": ["a", "b"]}},
        {"id": "2", "filter": {"updated": ["d"]}},
        {"id": "3", "filter": {}},
        {"id": "4", "filter": None},
        {"id": "5", "filter": {"e": ["f"]}},
    ]


@pytest.mark.parametrize(
    ("schema", "data", "expected"),
    [
        param(
            ibis.schema([("id", "string"), ("filter", "map<int64, array<string>>")]),
            [{"id": "1", "filter": {1: ["a", "b"]}}],
            [{"id": "1", "filter": {1: ["a", "b"]}}],
            id="int_keys",
        ),
        param(
            ibis.schema([("id", "string"), ("filter", "map<string, array<string>>")]),
            [("1", {"field": ["a", "b"]}), ("2", {"other": ["c"]})],
            [
                {"id": "1", "filter": {"field": ["a", "b"]}},
                {"id": "2", "filter": {"other": ["c"]}},
            ],
            id="positional_tuples",
        ),
        param(
            ibis.schema([("id", "string"), ("filter", "map<string, array<string>>")]),
            {"id": ["1", "2"], "filter": [{"field": ["a", "b"]}, {"other": ["c"]}]},
            [
                {"id": "1", "filter": {"field": ["a", "b"]}},
                {"id": "2", "filter": {"other": ["c"]}},
            ],
            id="dict_of_lists",
        ),
        param(
            ibis.schema(
                [("id", "string"), ("filters", "array<map<string, array<int64>>>")]
            ),
            [{"id": "1", "filters": [{"a": [1, 2]}, {"b": [3]}]}],
            [{"id": "1", "filters": [{"a": [1, 2]}, {"b": [3]}]}],
            id="nested_array_of_map",
        ),
        param(
            ibis.schema(
                [("id", "string"), ("nested", "struct<m: map<string, string>>")]
            ),
            [
                {"id": "1", "nested": {"m": {"a": "b"}}},
                {"id": "2", "nested": {"m": {"c": "d"}}},
            ],
            [
                {"id": "1", "nested": {"m": {"a": "b"}}},
                {"id": "2", "nested": {"m": {"c": "d"}}},
            ],
            id="nested_struct_of_map",
        ),
        param(
            ibis.schema(
                [("id", "string"), ("nested", "map<string, map<string, int64>>")]
            ),
            [
                {"id": "1", "nested": {"a": {"x": 1}}},
                {"id": "2", "nested": {"b": {"y": 2}}},
            ],
            [
                {"id": "1", "nested": {"a": {"x": 1}}},
                {"id": "2", "nested": {"b": {"y": 2}}},
            ],
            id="nested_map_of_map",
        ),
        param(
            ibis.schema([("id", "string"), ("filter", "map<string, string>")]),
            [{"id": "1", "filter": {"k": 1}}],
            [{"id": "1", "filter": {"k": "1"}}],
            id="castable_value_type",
        ),
    ],
)
def test_insert_map_variants(schema, data, expected):
    con = ibis.duckdb.connect()
    con.create_table("tmp", schema=schema, overwrite=True)
    con.insert("tmp", data)
    assert con.table("tmp").order_by("id").execute().to_dict("records") == expected


def test_insert_map_subset_columns():
    con = ibis.duckdb.connect()
    con.raw_sql(
        'CREATE TABLE tmp ("id" INT DEFAULT 1, "filter" MAP(VARCHAR, VARCHAR[]))'
    )
    con.insert("tmp", [{"filter": {"field": ["a", "b"]}}])
    assert con.table("tmp").execute().to_dict("records") == [
        {"id": 1, "filter": {"field": ["a", "b"]}}
    ]

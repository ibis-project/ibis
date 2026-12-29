from __future__ import annotations

import polars as pl
import polars.testing
import pytest

import ibis
from ibis.backends.tests.errors import PolarsSQLInterfaceError
from ibis.util import gen_name

pd = pytest.importorskip("pandas")
tm = pytest.importorskip("pandas.testing")


@pytest.mark.parametrize("encoding", ["iso-8859-1", "utf8"])
def test_read_csv_encoding(tmp_path, encoding):
    path = tmp_path / "names.csv"
    path.write_text("name\ncafé\n", encoding=encoding)
    t = ibis.polars.connect().read_csv(path, encoding=encoding)
    assert t.filter(t.name == "café").to_polars()["name"].to_list() == ["café"]


def test_read_csv_encoding_multiple_files(tmp_path):
    paths = [tmp_path / f"{i}.csv" for i in range(2)]
    for path in paths:
        path.write_text("name\ncafé\nthé\n", encoding="latin1")
    t = ibis.polars.connect().read_csv(
        paths, encoding="latin1", n_rows=3, row_index_name="i", row_index_offset=5
    )
    assert t.to_polars().to_dict(as_series=False) == {
        "i": [5, 6, 7],
        "name": ["café", "thé", "café"],
    }


def test_cannot_run_sql_after_drop(con):
    t = con.table("functional_alltypes")
    n = t.count().execute()

    name = gen_name("polars_dot_sql")
    con.create_table(name, t)

    sql = f"SELECT COUNT(*) FROM {name}"

    expr = con.sql(sql)
    result = expr.execute()
    assert result.iat[0, 0] == n

    con.drop_table(name)
    with pytest.raises(PolarsSQLInterfaceError):
        con.sql(sql)


def test_array_flatten(con):
    data = {"id": range(3), "happy": [[["abc"]], [["bcd"]], [["def"]]]}
    t = ibis.memtable(data)
    expr = t.select("id", flat=t.happy.flatten()).order_by("id")
    result = con.to_pyarrow(expr)
    expected = pd.DataFrame(
        {"id": data["id"], "flat": [row[0] for row in data["happy"]]}
    )
    tm.assert_frame_equal(result.to_pandas(), expected)


def test_memtable_polars_types(con):
    # Check that we can create a memtable with some polars-specific types,
    # and that those columns then work in downstream operations
    df = pl.DataFrame(
        {
            "x": ["a", "b", "a"],
            "y": ["c", "d", "c"],
            "z": ["e", "f", "e"],
        },
        schema={
            "x": pl.String,
            "y": pl.Categorical,
            "z": pl.Enum(["e", "f"]),
        },
    )
    t = ibis.memtable(df)
    res = con.to_polars((t.x + t.y + t.z).name("test"))
    sol = (df["x"] + df["y"] + df["z"]).rename("test")
    pl.testing.assert_series_equal(res, sol)


@pytest.mark.parametrize("to_method", ["to_pyarrow", "to_polars"])
def test_streaming(con, mocker, to_method):
    t = con.table("functional_alltypes")
    mocked_collect = mocker.patch("polars.LazyFrame.collect")
    getattr(con, to_method)(t, engine="streaming")
    mocked_collect.assert_called_once_with(engine="streaming")


@pytest.mark.parametrize("to_method", ["to_pyarrow", "to_polars"])
def test_engine(con, mocker, to_method):
    t = con.table("functional_alltypes")
    mocked_collect = mocker.patch("polars.LazyFrame.collect")
    getattr(con, to_method)(t, engine="gpu")
    mocked_collect.assert_called_once_with(engine="gpu")


def test_compile_with_memtable(con):
    t = ibis.memtable({"a": [1, 2, 3], "b": [4, 5, 6]})
    result = con.compile(t)
    assert isinstance(result, pl.LazyFrame)

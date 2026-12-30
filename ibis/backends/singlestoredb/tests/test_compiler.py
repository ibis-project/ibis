"""Tests for SingleStoreDB SQL compiler type casting and operations."""

from __future__ import annotations

import pytest
import sqlglot.expressions as sge
from pytest import param

import ibis
import ibis.common.exceptions as com
import ibis.expr.datatypes as dt
import ibis.expr.operations as ops
from ibis.backends.sql.compilers.singlestoredb import SingleStoreDBCompiler


@pytest.fixture
def compiler():
    """Create a SingleStoreDB compiler instance."""
    return SingleStoreDBCompiler()


class TestSingleStoreDBCompiler:
    """Test SingleStoreDB SQL compiler functionality."""

    def test_compiler_uses_singlestoredb_type_mapper(self, compiler):
        """Test that the compiler uses SingleStoreDB type mapper."""
        from ibis.backends.sql.datatypes import SingleStoreDBType

        assert compiler.type_mapper == SingleStoreDBType

    def test_cast_json_to_json(self, compiler):
        """Test casting JSON to JSON returns the argument unchanged."""
        # Create a mock cast operation
        arg = sge.Column(this="json_col")
        json_type = dt.JSON()

        # Mock the cast operation
        class MockCastOp:
            def __init__(self):
                self.arg = type("MockArg", (), {"dtype": dt.JSON()})()
                self.to = json_type

        op = MockCastOp()
        result = compiler.visit_Cast(op, arg=arg, to=json_type)

        # Should return the original argument for JSON to JSON cast
        assert result == arg

    def test_cast_string_to_json(self, compiler):
        """Test casting string to JSON creates proper CAST expression."""
        arg = sge.Column(this="string_col")
        json_type = dt.JSON()

        class MockCastOp:
            def __init__(self):
                self.arg = type("MockArg", (), {"dtype": dt.String()})()
                self.to = json_type

        op = MockCastOp()
        result = compiler.visit_Cast(op, arg=arg, to=json_type)

        # Should create a CAST expression to JSON
        assert isinstance(result, sge.Cast)
        assert result.to.this == sge.DataType.Type.JSON

    def test_visit_date_operation(self, compiler):
        """Test that Date operation generates correct DATE() function call."""
        import sqlglot.expressions as sge

        # Create a mock column expression
        timestamp_col = sge.Column(this="timestamp_col")

        # Test our visit_Date method directly
        result = compiler.visit_Date(None, arg=timestamp_col)

        # Should generate DATE() function, not TO_DATE or cast
        expected_sql = "DATE(timestamp_col)"  # No backticks in raw SQLGlot expressions
        actual_sql = result.sql("singlestore")

        assert actual_sql == expected_sql, f"Expected {expected_sql}, got {actual_sql}"

        # Verify it's an Anonymous function (not a cast)
        assert result.this == "DATE"
        assert len(result.expressions) == 1

    def test_cast_numeric_to_timestamp(self, compiler):
        """Test casting numeric to timestamp handles zero values."""
        arg = sge.Column(this="unix_time")
        timestamp_type = dt.Timestamp()

        class MockCastOp:
            def __init__(self):
                self.arg = type("MockArg", (), {"dtype": dt.Int64()})()
                self.to = timestamp_type

        op = MockCastOp()
        result = compiler.visit_Cast(op, arg=arg, to=timestamp_type)

        # Should use IF statement to handle zero values
        assert isinstance(result, sge.If)

    def test_cast_string_to_binary(self, compiler):
        """Test casting string to binary uses UNHEX function."""
        arg = sge.Column(this="hex_string")
        binary_type = dt.Binary()

        class MockCastOp:
            def __init__(self):
                self.arg = type("MockArg", (), {"dtype": dt.String()})()
                self.to = binary_type

        op = MockCastOp()
        result = compiler.visit_Cast(op, arg=arg, to=binary_type)

        # Should use UNHEX function for string to binary
        assert isinstance(result, sge.Anonymous)
        assert result.this.lower() == "unhex"

    def test_cast_binary_to_string(self, compiler):
        """Test casting binary to string uses HEX function."""
        arg = sge.Column(this="binary_col")
        string_type = dt.String()

        class MockCastOp:
            def __init__(self):
                self.arg = type("MockArg", (), {"dtype": dt.Binary()})()
                self.to = string_type

        op = MockCastOp()
        result = compiler.visit_Cast(op, arg=arg, to=string_type)

        # Should use HEX function for binary to string
        assert isinstance(result, sge.Anonymous)
        assert result.this.lower() == "hex"

    def test_cast_to_geometry(self, compiler):
        """Test casting to geometry type uses ST_GEOMFROMTEXT."""
        arg = sge.Column(this="wkt_string")
        geometry_type = dt.Geometry()

        class MockCastOp:
            def __init__(self):
                self.arg = type("MockArg", (), {"dtype": dt.String()})()
                self.to = geometry_type

        op = MockCastOp()
        result = compiler.visit_Cast(op, arg=arg, to=geometry_type)

        # Should use ST_GEOMFROMTEXT function
        assert isinstance(result, sge.Anonymous)
        assert result.this.lower() == "st_geomfromtext"

    def test_cast_geometry_to_string(self, compiler):
        """Test casting geometry to string uses ST_ASTEXT."""
        arg = sge.Column(this="geom_col")
        string_type = dt.String()

        class MockCastOp:
            def __init__(self):
                self.arg = type("MockArg", (), {"dtype": dt.Geometry()})()
                self.to = string_type

        op = MockCastOp()
        result = compiler.visit_Cast(op, arg=arg, to=string_type)

        # Should use ST_ASTEXT function
        assert isinstance(result, sge.Anonymous)
        assert result.this.lower() == "st_astext"

    def test_nan_not_supported(self, compiler):
        """Test that NaN is not supported in SingleStoreDB."""
        with pytest.raises(NotImplementedError, match="does not support NaN"):
            _ = compiler.NAN

    def test_infinity_not_supported(self, compiler):
        """Test that Infinity is not supported in SingleStoreDB."""
        with pytest.raises(NotImplementedError, match="does not support Infinity"):
            _ = compiler.POS_INF

        with pytest.raises(NotImplementedError, match="does not support Infinity"):
            _ = compiler.NEG_INF

    def test_visit_nonull_literal_decimal_nan_fails(self, compiler):
        """Test that non-finite decimal literals are rejected."""
        import decimal

        class MockOp:
            pass

        op = MockOp()
        nan_decimal = decimal.Decimal("nan")
        decimal_dtype = dt.Decimal(precision=10, scale=2)

        with pytest.raises(com.UnsupportedOperationError):
            compiler.visit_NonNullLiteral(op, value=nan_decimal, dtype=decimal_dtype)

    def test_visit_nonull_literal_binary(self, compiler):
        """Test binary literal handling."""

        class MockOp:
            pass

        op = MockOp()
        binary_value = b"test_data"
        binary_dtype = dt.Binary()

        result = compiler.visit_NonNullLiteral(
            op, value=binary_value, dtype=binary_dtype
        )

        # Should use UNHEX function with hex representation
        assert isinstance(result, sge.Unhex)
        # Verify the hex data is correct
        hex_expected = binary_value.hex()
        assert result.this.this == hex_expected

    def test_visit_nonull_literal_date(self, compiler):
        """Test date literal handling."""
        import datetime

        class MockOp:
            pass

        op = MockOp()
        date_value = datetime.date(2023, 12, 25)
        date_dtype = dt.Date()

        result = compiler.visit_NonNullLiteral(op, value=date_value, dtype=date_dtype)

        # Should use DATE function
        assert isinstance(result, sge.Anonymous)
        assert result.this.lower() == "date"

    def test_visit_nonull_literal_timestamp(self, compiler):
        """Test timestamp literal handling."""
        import datetime

        class MockOp:
            pass

        op = MockOp()
        timestamp_value = datetime.datetime(2023, 12, 25, 10, 30, 45)
        timestamp_dtype = dt.Timestamp()

        result = compiler.visit_NonNullLiteral(
            op, value=timestamp_value, dtype=timestamp_dtype
        )

        # Should use TIMESTAMP function
        assert isinstance(result, sge.Anonymous)
        assert result.this.lower() == "timestamp"

    def test_visit_nonull_literal_time(self, compiler):
        """Test time literal handling."""
        import datetime

        class MockOp:
            pass

        op = MockOp()
        time_value = datetime.time(14, 30, 45, 123456)  # With microseconds
        time_dtype = dt.Time()

        result = compiler.visit_NonNullLiteral(op, value=time_value, dtype=time_dtype)

        # Should use TIME function (not MAKETIME since it's not supported in SingleStoreDB)
        assert isinstance(result, sge.Anonymous)
        assert result.this.lower() == "time"
        # Should format as TIME('14:30:45.123456')
        assert len(result.expressions) == 1
        time_str = result.expressions[0].this
        assert time_str == "14:30:45.123456"

    def test_visit_nonull_literal_unsupported_types(self, compiler):
        """Test that arrays, structs, and maps are unsupported."""

        class MockOp:
            pass

        op = MockOp()

        # Test array type
        array_dtype = dt.Array(dt.int32)
        with pytest.raises(com.UnsupportedBackendType):
            compiler.visit_NonNullLiteral(op, value=[], dtype=array_dtype)

        # Test struct type
        struct_dtype = dt.Struct({"field": dt.string})
        with pytest.raises(com.UnsupportedBackendType):
            compiler.visit_NonNullLiteral(op, value={}, dtype=struct_dtype)

        # Test map type
        map_dtype = dt.Map(dt.string, dt.int32)
        with pytest.raises(com.UnsupportedBackendType):
            compiler.visit_NonNullLiteral(op, value={}, dtype=map_dtype)

    def test_json_get_item_integer_index(self, compiler):
        """Test JSON path extraction with integer index."""

        class MockOp:
            def __init__(self):
                self.index = type("MockIndex", (), {"dtype": dt.Int32()})()

        op = MockOp()
        arg = sge.Column(this="json_col")
        index = sge.Literal.number("0")

        result = compiler.visit_JSONGetItem(op, arg=arg, index=index)

        # Should use JSON_EXTRACT_JSON with just the index number (SingleStoreDB-specific)
        assert isinstance(result, sge.Anonymous)
        assert result.this.lower() == "json_extract_json"
        assert len(result.expressions) == 2
        assert result.expressions[0] == arg
        assert result.expressions[1] == index

    def test_json_get_item_string_index(self, compiler):
        """Test JSON path extraction with string key."""

        class MockOp:
            def __init__(self):
                self.index = type("MockIndex", (), {"dtype": dt.String()})()

        op = MockOp()
        arg = sge.Column(this="json_col")
        index = sge.Literal.string("key")

        result = compiler.visit_JSONGetItem(op, arg=arg, index=index)

        # Should use JSON_EXTRACT_JSON with just the key name (SingleStoreDB-specific)
        assert isinstance(result, sge.Anonymous)
        assert result.this.lower() == "json_extract_json"
        assert len(result.expressions) == 2
        assert result.expressions[0] == arg
        assert result.expressions[1] == index

    def test_string_find_operation(self, compiler):
        """Test string find operation."""

        class MockOp:
            pass

        op = MockOp()
        arg = sge.Column(this="text_col")
        substr = sge.Literal.string("pattern")
        start = sge.Literal.number("5")

        result = compiler.visit_StringFind(
            op, arg=arg, substr=substr, start=start, end=None
        )

        # Should use CASE expression wrapping LOCATE function
        assert isinstance(result, sge.Case)
        # Check that the case condition uses LOCATE
        ifs = result.args["ifs"]
        assert len(ifs) == 1
        condition = ifs[0].this
        assert hasattr(condition, "this") and hasattr(condition, "expression")
        # The condition should be LOCATE(...) = 0
        locate_call = condition.this
        assert isinstance(locate_call, sge.Anonymous)
        assert locate_call.this.lower() == "locate"

    def test_string_find_with_end_not_supported(self, compiler):
        """Test that string find with end parameter is not supported."""

        class MockOp:
            pass

        op = MockOp()
        arg = sge.Column(this="text_col")
        substr = sge.Literal.string("pattern")
        start = sge.Literal.number("5")
        end = sge.Literal.number("10")

        with pytest.raises(
            NotImplementedError, match="`end` argument is not implemented"
        ):
            compiler.visit_StringFind(op, arg=arg, substr=substr, start=start, end=end)

    def test_minimize_spec_for_rank_operations(self, compiler):
        """Test window spec minimization for rank operations."""

        # Test with rank operation
        class RankOp:
            func = ops.MinRank()  # Use MinRank which inherits from RankBase

        rank_op = RankOp()
        spec = sge.Window()
        result = compiler._minimize_spec(rank_op, spec)
        assert result is None

        # Test with non-rank operation
        class MockSumFunc:
            pass  # Simple mock that's not a RankBase

        class NonRankOp:
            func = MockSumFunc()  # Not a rank operation

        non_rank_op = NonRankOp()
        result = compiler._minimize_spec(non_rank_op, spec)
        assert result == spec

    def test_visit_sum_boolean_uses_if(self, compiler):
        """Test that SUM with boolean argument uses IF instead of CAST."""
        import sqlglot.expressions as sge

        import ibis.expr.datatypes as dt

        class MockSumOp:
            def __init__(self):
                self.arg = type("MockArg", (), {"dtype": dt.Boolean()})()
                self.dtype = dt.Int64()

        op = MockSumOp()
        arg = sge.Column(this="bool_col")
        where = None

        result = compiler.visit_Sum(op, arg=arg, where=where)

        # Should generate SUM(IF(bool_col, 1, 0))
        assert isinstance(result, sge.Sum)
        # The argument to SUM should be an IF expression
        sum_arg = result.this
        assert isinstance(sum_arg, sge.If)

    def test_visit_mean_boolean_uses_if(self, compiler):
        """Test that MEAN with boolean argument uses IF instead of CAST."""
        import sqlglot.expressions as sge

        import ibis.expr.datatypes as dt

        class MockMeanOp:
            def __init__(self):
                self.arg = type("MockArg", (), {"dtype": dt.Boolean()})()
                self.dtype = dt.Float64()

        op = MockMeanOp()
        arg = sge.Column(this="bool_col")
        where = None

        result = compiler.visit_Mean(op, arg=arg, where=where)

        # Should generate AVG(IF(bool_col, 1, 0))
        assert isinstance(result, sge.Avg)
        # The argument to AVG should be an IF expression
        avg_arg = result.this
        assert isinstance(avg_arg, sge.If)

    def test_visit_count_star_with_where_uses_if(self, compiler):
        """Test that COUNT(*) with where clause uses IF instead of CAST."""
        import sqlglot.expressions as sge

        import ibis.expr.datatypes as dt

        class MockCountStarOp:
            def __init__(self):
                self.dtype = dt.Int64()

        op = MockCountStarOp()
        arg = None  # COUNT(*) doesn't use arg
        where = sge.Column(this="bool_col")

        result = compiler.visit_CountStar(op, arg=arg, where=where)

        # Should generate SUM(IF(where, 1, 0))
        assert isinstance(result, sge.Sum)
        # The argument to SUM should be an IF expression
        sum_arg = result.this
        assert isinstance(sum_arg, sge.If)


class TestSingleStoreDBCompilerIntegration:
    """Integration tests for the SingleStoreDB compiler."""

    def test_unsupported_operations_inherited_from_mysql(self, compiler):
        """Test that unsupported operations include MySQL unsupported ops except RowID."""
        import ibis.expr.operations as ops
        from ibis.backends.sql.compilers.mysql import MySQLCompiler

        # SingleStoreDB should inherit MySQL unsupported operations except RowID
        mysql_unsupported = MySQLCompiler.UNSUPPORTED_OPS
        singlestore_unsupported = compiler.UNSUPPORTED_OPS

        # All MySQL unsupported ops except RowID should be in SingleStoreDB unsupported ops
        for op in mysql_unsupported:
            if op == ops.RowID:
                # RowID is supported in SingleStoreDB via ROW_NUMBER() window function
                assert op not in singlestore_unsupported
            else:
                assert op in singlestore_unsupported

    def test_simple_ops_inherit_from_mysql(self, compiler):
        """Test that simple operations inherit from MySQL compiler."""
        from ibis.backends.sql.compilers.mysql import MySQLCompiler

        # Should include all MySQL simple operations
        mysql_simple_ops = MySQLCompiler.SIMPLE_OPS
        singlestore_simple_ops = compiler.SIMPLE_OPS

        for op, func_name in mysql_simple_ops.items():
            assert op in singlestore_simple_ops
            assert singlestore_simple_ops[op] == func_name

    def test_rewrites_include_mysql_rewrites(self, compiler):
        """Test that compiler rewrites include MySQL rewrites."""
        from ibis.backends.sql.compilers.mysql import MySQLCompiler

        mysql_rewrites = MySQLCompiler.rewrites
        singlestore_rewrites = compiler.rewrites

        # SingleStoreDB rewrites should include MySQL rewrites
        for rewrite in mysql_rewrites:
            assert rewrite in singlestore_rewrites

    def test_placeholder_distributed_query_methods(self, compiler):
        """Test distributed query optimization methods."""
        query = sge.Select()

        # Test shard key hint method (placeholder)
        result = compiler._add_shard_key_hint(query)
        assert result == query  # Should return unchanged for now

        # Test columnstore optimization method
        result = compiler._optimize_for_columnstore(query)
        # Should add columnstore hint for SELECT queries
        expected = "SELECT /*+ USE_COLUMNSTORE_STRATEGY */"
        assert result == expected


def test_builtin_udf_name_unquoted():
    """Quoted builtin names break server-side parametrization (error 2986)."""

    @ibis.udf.scalar.builtin(name="JSON_EXTRACT_STRING")
    def extract(doc: dt.JSON, key: str) -> str: ...

    t = ibis.table({"doc": "json"}, name="t")
    sql = ibis.to_sql(t.select(r=extract(t.doc, "k")), dialect="singlestoredb")
    assert "JSON_EXTRACT_STRING(`t0`.`doc`, 'k')" in sql


def test_builtin_udf_with_database_keeps_case():
    """SingleStoreDB database names are case-sensitive."""

    @ibis.udf.scalar.builtin(name="my_func", database="My_Db")
    def my_func(x: int) -> int: ...

    @ibis.udf.agg.builtin(name="my_agg", database="My_Db")
    def my_agg(x: int) -> int: ...

    t = ibis.table({"x": "int"}, name="t")
    sql = ibis.to_sql(t.select(r=my_func(t.x)), dialect="singlestoredb")
    assert "`My_Db`.my_func(`t0`.`x`)" in sql
    sql = ibis.to_sql(t.aggregate(r=my_agg(t.x)), dialect="singlestoredb")
    assert "`My_Db`.my_agg(`t0`.`x`)" in sql


@pytest.mark.parametrize(
    ("make_expr", "expected"),
    [
        param(lambda a: a.length(), ["JSON_LENGTH(`t0`.`{col}`)"], id="length"),
        param(
            lambda a: a[-1],
            # sqlglot renders the negative-index conditional as either
            # CASE WHEN ... END or IF(...) depending on version
            ["JSON_EXTRACT_JSON(`t0`.`{col}`, ", "JSON_LENGTH(`t0`.`{col}`) + -1"],
            id="index",
        ),
        param(
            lambda a: a.contains(1.0),
            ["JSON_ARRAY_CONTAINS_DOUBLE(`t0`.`{col}`, 1.0)"],
            id="contains",
        ),
    ],
)
@pytest.mark.parametrize("col", ["a", "v"])
def test_array_ops_use_json_functions(make_expr, expected, col):
    """Arrays are JSON arrays, including fixed-length arrays read from VECTOR."""
    t = ibis.table({"a": "array<float64>", "v": "array<float32, 3>"}, name="t")
    sql = ibis.to_sql(make_expr(t[col]), dialect="singlestoredb")
    for fragment in expected:
        assert fragment.format(col=col) in sql


@pytest.mark.parametrize(
    "make_expr",
    [
        param(lambda a: a.sums(), id="sums"),
        param(lambda a: a.sort(), id="sort"),
    ],
)
@pytest.mark.parametrize("dtype", ["array<int64>", "array<float32, 3>"])
def test_array_ops_not_defined(make_expr, dtype):
    t = ibis.table({"a": dtype}, name="t")
    with pytest.raises(com.OperationNotDefinedError):
        ibis.to_sql(make_expr(t.a), dialect="singlestoredb")


def test_array_contains_unsupported_type():
    t = ibis.table({"doc": "json"}, name="t")
    with pytest.raises(com.UnsupportedOperationError):
        ibis.to_sql(t.doc.array.contains(True), dialect="singlestoredb")


if __name__ == "__main__":
    pytest.main([__file__])

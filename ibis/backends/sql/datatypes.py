from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, NoReturn

import sqlglot as sg
import sqlglot.expressions as sge

import ibis.common.exceptions as com
import ibis.expr.datatypes as dt
from ibis.common.collections import FrozenDict
from ibis.formats import TypeMapper
from ibis.util import get_subclasses

if TYPE_CHECKING:
    import pyarrow as pa

typecode = sge.DataType.Type

_from_sqlglot_types = {
    typecode.BIGDECIMAL: partial(dt.Decimal, 76, 38),
    typecode.BIGINT: dt.Int64,
    typecode.BINARY: dt.Binary,
    typecode.BOOLEAN: dt.Boolean,
    typecode.DATE: dt.Date,
    typecode.DATETIME: dt.Timestamp,
    typecode.DATE32: dt.Date,
    typecode.DOUBLE: dt.Float64,
    typecode.ENUM: dt.String,
    typecode.ENUM8: dt.String,
    typecode.ENUM16: dt.String,
    typecode.FLOAT: dt.Float32,
    typecode.HSTORE: partial(dt.Map, dt.string, dt.string),
    typecode.INET: dt.INET,
    typecode.INT128: partial(dt.Decimal, 38, 0),
    typecode.INT256: partial(dt.Decimal, 76, 0),
    typecode.INT: dt.Int32,
    typecode.IPADDRESS: dt.INET,
    typecode.JSON: dt.JSON,
    typecode.JSONB: partial(dt.JSON, binary=True),
    typecode.LONGBLOB: dt.Binary,
    typecode.LONGTEXT: dt.String,
    typecode.MEDIUMBLOB: dt.Binary,
    typecode.MEDIUMINT: dt.Int32,
    typecode.MEDIUMTEXT: dt.String,
    typecode.MONEY: dt.Decimal(19, 4),
    typecode.UUID: dt.UUID,
    typecode.NAME: dt.String,
    typecode.NULL: dt.Null,
    typecode.OBJECT: partial(dt.Map, dt.string, dt.json),
    typecode.ROWVERSION: partial(dt.Binary, nullable=False),
    typecode.SMALLINT: dt.Int16,
    typecode.SMALLMONEY: dt.Decimal(10, 4),
    typecode.TEXT: dt.String,
    typecode.TIME: dt.Time,
    typecode.TIMETZ: dt.Time,
    typecode.TINYBLOB: dt.Binary,
    typecode.TINYINT: dt.Int8,
    typecode.TINYTEXT: dt.String,
    typecode.UBIGINT: dt.UInt64,
    typecode.UINT: dt.UInt32,
    typecode.USMALLINT: dt.UInt16,
    typecode.UMEDIUMINT: dt.UInt32,
    typecode.UTINYINT: dt.UInt8,
    typecode.UUID: dt.UUID,
    typecode.VARBINARY: dt.Binary,
    typecode.VARIANT: dt.JSON,
    typecode.SET: partial(dt.Array, dt.string),
}


# these types are not present in all versions of sqlglot that we support, so we
# need to check if they exist before using them
for _attr, _ibis_type in (
    ("UNIQUEIDENTIFIER", dt.UUID),
    ("BLOB", dt.Binary),
    ("DATETIME2", dt.Timestamp),
    ("SMALLDATETIME", dt.Timestamp),
):
    if (_sg_type := getattr(typecode, _attr, None)) is not None:
        _from_sqlglot_types[_sg_type] = _ibis_type

del _attr, _ibis_type, _sg_type


_to_sqlglot_types = {
    dt.Null: typecode.NULL,
    dt.Boolean: typecode.BOOLEAN,
    dt.Int8: typecode.TINYINT,
    dt.Int16: typecode.SMALLINT,
    dt.Int32: typecode.INT,
    dt.Int64: typecode.BIGINT,
    dt.UInt8: typecode.UTINYINT,
    dt.UInt16: typecode.USMALLINT,
    dt.UInt32: typecode.UINT,
    dt.UInt64: typecode.UBIGINT,
    dt.Float16: typecode.FLOAT,
    dt.Float32: typecode.FLOAT,
    dt.Float64: typecode.DOUBLE,
    dt.Binary: typecode.VARBINARY,
    dt.INET: typecode.INET,
    dt.UUID: typecode.UUID,
    dt.MACADDR: typecode.VARCHAR,
    dt.Date: typecode.DATE,
    dt.Time: typecode.TIME,
}

_geotypes = {
    "POINT": dt.Point,
    "LINESTRING": dt.LineString,
    "POLYGON": dt.Polygon,
    "MULTIPOINT": dt.MultiPoint,
    "MULTILINESTRING": dt.MultiLineString,
    "MULTIPOLYGON": dt.MultiPolygon,
}


class SqlglotType(TypeMapper):
    dialect: str | None = None
    """The dialect this parser is for."""

    default_nullable = True
    """Default nullability when not specified."""

    default_decimal_precision: int | None = None
    """Default decimal precision when not specified."""

    default_decimal_scale: int | None = None
    """Default decimal scale when not specified."""

    default_temporal_scale: int | None = None
    """Default temporal scale when not specified."""

    default_interval_precision: str | None = None
    """Default interval precision when not specified."""

    unknown_type_strings: dict[str, dt.DataType] = {}
    """String to ibis datatype mapping to use when converting unknown types."""

    @classmethod
    def to_ibis(cls, typ: sge.DataType, nullable: bool | None = None) -> dt.DataType:
        """Convert a sqlglot type to an ibis type."""
        typecode = typ.this

        # broken sqlglot thing
        if isinstance(typecode, sge.Interval):
            typ = sge.DataType(
                this=sge.DataType.Type.INTERVAL,
                expressions=[typecode.unit],
            )
            typecode = typ.this

        nullable = typ.args.get(
            "nullable", nullable if nullable is not None else cls.default_nullable
        )
        if method := getattr(cls, f"_from_sqlglot_{typecode.name}", None):
            if typecode == sge.DataType.Type.ARRAY:
                dtype = method(
                    *typ.expressions,
                    *(typ.args.get("values", ()) or ()),
                    nullable=nullable,
                )
            else:
                dtype = method(*typ.expressions, nullable=nullable)
        elif (known_typ := _from_sqlglot_types.get(typecode)) is not None:
            dtype = known_typ(nullable=nullable)
        else:
            dtype = dt.Unknown(raw_type=typ)

        if nullable is not None:
            return dtype.copy(nullable=nullable)
        else:
            return dtype

    @classmethod
    def from_ibis(cls, dtype: dt.DataType) -> sge.DataType:
        """Convert an Ibis dtype to an sqlglot dtype."""

        if method := getattr(cls, f"_from_ibis_{dtype.__class__.__name__}", None):
            return method(dtype)
        else:
            return sge.DataType(this=_to_sqlglot_types[type(dtype)])

    @classmethod
    def from_string(cls, text: str, nullable: bool | None = None) -> dt.DataType:
        if dtype := cls.unknown_type_strings.get(text.lower()):
            return dtype

        if nullable is None:
            nullable = cls.default_nullable

        try:
            sgtype = sg.parse_one(text, into=sge.DataType, read=cls.dialect)
        except sg.errors.ParseError:
            # If sqlglot can't parse the type fall back to USERDEFINED,
            # which will then get turned into ibis.dt.Unknown
            sgtype = sge.DataType(this=typecode.USERDEFINED, kind=text)
        return cls.to_ibis(sgtype, nullable=nullable)

    @classmethod
    def to_string(cls, dtype: dt.DataType) -> str:
        return cls.from_ibis(dtype).sql(dialect=cls.dialect)

    @classmethod
    def _from_sqlglot_ARRAY(
        cls,
        value_type: sge.DataType,
        length: sge.Literal | None = None,
        nullable: bool | None = None,
    ) -> dt.Array:
        return dt.Array(
            cls.to_ibis(value_type),
            length=None if length is None else int(length.this),
            nullable=nullable,
        )

    @classmethod
    def _from_sqlglot_VARCHAR(
        cls, length: sge.DataTypeParam | None = None, nullable: bool | None = None
    ) -> dt.String:
        return dt.String(
            length=int(length.this.this) if length is not None else None,
            nullable=nullable,
        )

    @classmethod
    def _from_sqlglot_NVARCHAR(
        cls, length: sge.DataTypeParam | None = None, nullable: bool | None = None
    ) -> dt.String:
        return cls._from_sqlglot_VARCHAR(length, nullable=nullable)

    @classmethod
    def _from_sqlglot_NCHAR(
        cls, length: sge.DataTypeParam | None = None, nullable: bool | None = None
    ) -> dt.String:
        return cls._from_sqlglot_VARCHAR(length, nullable=nullable)

    @classmethod
    def _from_sqlglot_CHAR(
        cls, length: sge.DataTypeParam | None = None, nullable: bool | None = None
    ) -> dt.String:
        return cls._from_sqlglot_VARCHAR(length, nullable=nullable)

    @classmethod
    def _from_sqlglot_FIXEDSTRING(
        cls, length: sge.DataTypeParam | None = None, nullable: bool | None = None
    ) -> dt.String:
        return cls._from_sqlglot_VARCHAR(length, nullable=nullable)

    @classmethod
    def _from_sqlglot_MAP(
        cls,
        key_type: sge.DataType,
        value_type: sge.DataType,
        nullable: bool | None = None,
    ) -> dt.Map:
        return dt.Map(cls.to_ibis(key_type), cls.to_ibis(value_type), nullable=nullable)

    @classmethod
    def _from_sqlglot_STRUCT(
        cls, *fields: sge.ColumnDef, nullable: bool | None = None
    ) -> dt.Struct:
        types = {}
        for i, field in enumerate(fields):
            if isinstance(field, sge.ColumnDef):
                name = field.name
                sgtype = field.args["kind"]
            else:
                # handle unnamed fields (e.g., ClickHouse's Tuple type)
                assert isinstance(field, sge.DataType), type(field)
                name = f"f{i:d}"
                sgtype = field

            types[name] = cls.to_ibis(sgtype)
        return dt.Struct(types, nullable=nullable)

    @classmethod
    def _from_sqlglot_TIMESTAMP(
        cls, scale: int | None = None, nullable: bool | None = None
    ) -> dt.Timestamp:
        return dt.Timestamp(
            scale=cls.default_temporal_scale if scale is None else int(scale.this.this),
            nullable=nullable,
        )

    @classmethod
    def _from_sqlglot_TIMESTAMPNTZ(
        cls, scale=None, nullable: bool | None = None
    ) -> dt.Timestamp:
        return cls._from_sqlglot_TIMESTAMP(scale=scale, nullable=nullable)

    @classmethod
    def _from_sqlglot_TIMESTAMPTZ(
        cls, scale=None, nullable: bool | None = None
    ) -> dt.Timestamp:
        return dt.Timestamp(
            timezone="UTC",
            scale=cls.default_temporal_scale if scale is None else int(scale.this.this),
            nullable=nullable,
        )

    @classmethod
    def _from_sqlglot_TIMESTAMPLTZ(
        cls, scale=None, nullable: bool | None = None
    ) -> dt.Timestamp:
        return dt.Timestamp(
            timezone="UTC",
            scale=cls.default_temporal_scale if scale is None else int(scale.this.this),
            nullable=nullable,
        )

    @classmethod
    def _from_sqlglot_INTERVAL(
        cls,
        precision_or_span: sge.IntervalSpan | None = None,
        nullable: bool | None = None,
    ) -> dt.Interval:
        if precision_or_span is None:
            precision_or_span = cls.default_interval_precision

        if isinstance(precision_or_span, str):
            return dt.Interval(precision_or_span, nullable=nullable)
        elif isinstance(precision_or_span, sge.IntervalSpan):
            if (expression := precision_or_span.expression) is not None:
                unit = expression.this
            else:
                unit = precision_or_span.this.this
            return dt.Interval(unit=unit, nullable=nullable)
        elif isinstance(precision_or_span, sge.Var):
            return dt.Interval(unit=precision_or_span.this, nullable=nullable)
        elif precision_or_span is None:
            raise com.IbisTypeError("Interval precision is None")
        else:
            raise com.IbisTypeError(precision_or_span)

    @classmethod
    def _from_sqlglot_DECIMAL(
        cls,
        precision: sge.DataTypeParam | None = None,
        scale: sge.DataTypeParam | None = None,
        nullable: bool | None = None,
    ) -> dt.Decimal:
        if precision is None:
            precision = cls.default_decimal_precision
        else:
            precision = int(precision.this.this)

        if scale is None:
            scale = cls.default_decimal_scale
        else:
            scale = int(scale.this.this)

        return dt.Decimal(precision, scale, nullable=nullable)

    @classmethod
    def _from_sqlglot_GEOMETRY(
        cls,
        arg: sge.DataTypeParam | None = None,
        srid: sge.DataTypeParam | None = None,
        nullable: bool | None = None,
    ) -> sge.DataType:
        if arg is not None:
            typeclass = _geotypes[arg.this.this]
        else:
            typeclass = dt.GeoSpatial
        if srid is not None:
            srid = int(srid.this.this)
        return typeclass(geotype="geometry", nullable=nullable, srid=srid)

    @classmethod
    def _from_sqlglot_GEOGRAPHY(
        cls,
        arg: sge.DataTypeParam | None = None,
        srid: sge.DataTypeParam | None = None,
        nullable: bool | None = None,
    ) -> sge.DataType:
        if arg is not None:
            typeclass = _geotypes[arg.this.this]
        else:
            typeclass = dt.GeoSpatial
        if srid is not None:
            srid = int(srid.this.this)
        return typeclass(geotype="geography", nullable=nullable, srid=srid)

    @classmethod
    def _from_ibis_String(cls, dtype: dt.String) -> sge.DataType:
        return sge.DataType(
            this=typecode.VARCHAR,
            expressions=(
                None
                if (length := dtype.length) is None
                else [sge.DataTypeParam(this=sge.convert(length))]
            ),
        )

    @classmethod
    def _from_ibis_JSON(cls, dtype: dt.JSON) -> sge.DataType:
        return sge.DataType(this=typecode.JSONB if dtype.binary else typecode.JSON)

    @classmethod
    def _from_ibis_Interval(cls, dtype: dt.Interval) -> sge.DataType:
        assert dtype.unit is not None, "interval unit cannot be None"
        return sge.DataType(
            this=typecode.INTERVAL,
            expressions=[sge.Var(this=dtype.unit.name)],
        )

    @classmethod
    def _from_ibis_Array(cls, dtype: dt.Array) -> sge.DataType:
        value_type = cls.from_ibis(dtype.value_type)
        return sge.DataType(
            this=typecode.ARRAY,
            expressions=[value_type],
            values=None if dtype.length is None else [sge.convert(dtype.length)],
            nested=True,
        )

    @classmethod
    def _from_ibis_Map(cls, dtype: dt.Map) -> sge.DataType:
        key_type = cls.from_ibis(dtype.key_type)
        value_type = cls.from_ibis(dtype.value_type)
        return sge.DataType(
            this=typecode.MAP, expressions=[key_type, value_type], nested=True
        )

    @classmethod
    def _from_ibis_Struct(cls, dtype: dt.Struct) -> sge.DataType:
        fields = [
            sge.ColumnDef(
                # always quote struct fields to allow reserved words as field names
                this=sg.to_identifier(name, quoted=True),
                kind=cls.from_ibis(field),
            )
            for name, field in dtype.items()
        ]
        return sge.DataType(this=typecode.STRUCT, expressions=fields, nested=True)

    @classmethod
    def _from_ibis_Decimal(cls, dtype: dt.Decimal) -> sge.DataType:
        if (precision := dtype.precision) is None:
            precision = cls.default_decimal_precision

        if (scale := dtype.scale) is None:
            scale = cls.default_decimal_scale

        expressions = []

        if precision is not None:
            expressions.append(sge.DataTypeParam(this=sge.Literal.number(precision)))

        if scale is not None:
            if precision is None:
                raise com.IbisTypeError(
                    "Decimal scale cannot be specified without precision"
                )
            expressions.append(sge.DataTypeParam(this=sge.Literal.number(scale)))

        return sge.DataType(this=typecode.DECIMAL, expressions=expressions or None)

    @classmethod
    def _from_ibis_Timestamp(cls, dtype: dt.Timestamp) -> sge.DataType:
        code = typecode.TIMESTAMP if dtype.timezone is None else typecode.TIMESTAMPTZ
        if dtype.scale is not None:
            scale = sge.DataTypeParam(this=sge.Literal.number(dtype.scale))
            return sge.DataType(this=code, expressions=[scale])
        else:
            return sge.DataType(this=code)

    @classmethod
    def _from_ibis_GeoSpatial(cls, dtype: dt.GeoSpatial):
        expressions = [None]

        if (srid := dtype.srid) is not None:
            expressions.append(sge.DataTypeParam(this=sge.convert(srid)))

        this = getattr(typecode, dtype.geotype.upper())

        return sge.DataType(this=this, expressions=expressions)

    @classmethod
    def _from_ibis_SpecificGeometry(cls, dtype: dt.GeoSpatial):
        expressions = [
            sge.DataTypeParam(this=sge.Var(this=dtype.__class__.__name__.upper()))
        ]

        if (srid := dtype.srid) is not None:
            expressions.append(sge.DataTypeParam(this=sge.convert(srid)))

        this = getattr(typecode, dtype.geotype.upper())
        return sge.DataType(this=this, expressions=expressions)

    @classmethod
    def _from_ibis_Unknown(cls, dtype: dt.Unknown) -> sge.DataType:
        if isinstance(dtype.raw_type, sge.DataType):
            return dtype.raw_type
        return sge.DataType(this=typecode.UNKNOWN)

    # warning: this does early binding, so if you call eg `PostgresType._from_ibis_Point`
    # this will resolve to `SqlglotType._from_ibis_SpecificGeometry`, not
    # `PostgresType._from_ibis_SpecificGeometry`.
    # At this point, not a problem, but be careful if you override this in subclasses.
    _from_ibis_Point = _from_ibis_LineString = _from_ibis_Polygon = (
        _from_ibis_MultiLineString
    ) = _from_ibis_MultiPoint = _from_ibis_MultiPolygon = _from_ibis_SpecificGeometry


class PostgresType(SqlglotType):
    dialect = "postgres"
    default_interval_precision = "s"
    default_temporal_scale = 6

    unknown_type_strings = FrozenDict(
        {
            # "vector": dt.Unknown(sge.DataType(this=typecode.VECTOR)),
            # "tsvector": dt.unknown,
            "line": dt.linestring,
            "line[]": dt.Array(dt.linestring),
            "polygon": dt.polygon,
            "polygon[]": dt.Array(dt.polygon),
            "point": dt.point,
            "point[]": dt.Array(dt.point),
            "macaddr": dt.macaddr,
            "macaddr[]": dt.Array(dt.macaddr),
            "macaddr8": dt.macaddr,
            "macaddr8[]": dt.Array(dt.macaddr),
            "name": dt.string,
            # information schema dtypes
            # defined as nonnegative int
            "information_schema.cardinal_number": dt.uint64,
            # character string with no specific max length
            "information_schema.character_data": dt.string,
            # same as above but used for SQL identifiers
            "information_schema.sql_identifier": dt.string,
            # "domain over type `timestamp with time zone`"
            "information_schema.time_stamp": dt.timestamp,
            # the pre-bool version of bool kept for backwards compatibility
            "information_schema.yes_or_no": dt.string,
            # a case-insensitive string that has it's own type for some reason
            "citext": dt.string,
            # "Object ID" is an unsigned 4-byte integer in Postgres, but
            # Postgres doesn't expose unsigned int types otherwise, so just map
            # it to a signed int64 so we capture the range of values.
            "oid": dt.int64,
        }
    )

    @classmethod
    def _from_ibis_Map(cls, dtype: dt.Map) -> sge.DataType:
        if not dtype.key_type.is_string():
            raise com.IbisTypeError("Postgres only supports string keys in maps")
        return sge.DataType(this=typecode.JSONB)

    @classmethod
    def from_string(cls, text: str, nullable: bool | None = None) -> dt.DataType:
        if text.lower().startswith("vector"):
            text = "vector"

        return super().from_string(
            text, nullable=nullable if nullable is not None else cls.default_nullable
        )


class RisingWaveType(PostgresType):
    dialect = "risingwave"

    @classmethod
    def _from_ibis_Timestamp(cls, dtype: dt.Timestamp) -> sge.DataType:
        if dtype.timezone is not None:
            return sge.DataType(this=typecode.TIMESTAMPTZ)
        return sge.DataType(this=typecode.TIMESTAMP)

    @classmethod
    def _from_ibis_Decimal(cls, dtype: dt.Decimal) -> sge.DataType:
        return sge.DataType(this=typecode.DECIMAL)

    @classmethod
    def _from_ibis_UUID(cls, dtype: dt.UUID) -> sge.DataType:
        return sge.DataType(this=typecode.VARCHAR)

    @classmethod
    def _from_ibis_Map(cls, dtype: dt.Map) -> sge.DataType:
        key_type = cls.from_ibis(dtype.key_type)
        value_type = cls.from_ibis(dtype.value_type)
        return sge.DataType(
            this=typecode.MAP, expressions=[key_type, value_type], nested=True
        )


class DataFusionType(PostgresType):
    dialect = "datafusion"
    unknown_type_strings = {
        "utf8": dt.string,
        "float64": dt.float64,
    }

    @classmethod
    def _from_ibis_Map(cls, dtype: dt.Map) -> sge.DataType:
        key_type = cls.from_ibis(dtype.key_type)
        value_type = cls.from_ibis(dtype.value_type)
        return sge.DataType(
            this=typecode.MAP, expressions=[key_type, value_type], nested=True
        )


class MaterializeType(PostgresType):
    """Type mapper for Materialize.

    Materialize supports native unsigned integer types with byte-count-based naming:

    | Materialize Type | Size      | Bit Width | Ibis Type |
    |-----------------|-----------|-----------|-----------|
    | uint2           | 2 bytes   | 16 bits   | UInt16    |
    | uint4           | 4 bytes   | 32 bits   | UInt32    |
    | uint8           | 8 bytes   | 64 bits   | UInt64    |

    IMPORTANT NAMING CLARIFICATION:
    - Materialize's "uint8" means 8 BYTES (64 bits), NOT 8 bits
    - Ibis's "UInt8" means 8 BITS (1 byte)
    - Materialize does NOT support 1-byte (8-bit) unsigned integers

    Ref: https://materialize.com/docs/sql/types/uint/
    """

    dialect = "postgres"  # Materialize uses Postgres wire protocol

    @classmethod
    def from_string(cls, text: str, nullable: bool | None = None) -> dt.DataType:
        """Parse type strings including Materialize-specific uint types."""
        text_lower = text.lower()

        # Use default nullable if not specified
        if nullable is None:
            nullable = cls.default_nullable

        # Handle Materialize unsigned integer types
        if text_lower == "uint2":
            return dt.UInt16(nullable=nullable)
        elif text_lower == "uint4":
            return dt.UInt32(nullable=nullable)
        elif text_lower == "uint8":
            return dt.UInt64(nullable=nullable)

        # Delegate to parent for all other types
        return super().from_string(text, nullable=nullable)

    @classmethod
    def _from_ibis_UInt8(cls, dtype: dt.UInt8) -> sge.DataType:
        # Materialize doesn't have a 1-byte unsigned integer type.
        # Map to uint2 (16-bit/2-byte unsigned integer), the smallest supported unsigned type.
        # Ref: https://materialize.com/docs/sql/types/uint/
        return sge.DataType(this="uint2")

    @classmethod
    def _from_ibis_UInt16(cls, dtype: dt.UInt16) -> sge.DataType:
        # Materialize uses 'uint2' for 16-bit unsigned integers
        return sge.DataType(this="uint2")

    @classmethod
    def _from_ibis_UInt32(cls, dtype: dt.UInt32) -> sge.DataType:
        # Materialize uses 'uint4' for 32-bit unsigned integers
        return sge.DataType(this="uint4")

    @classmethod
    def _from_ibis_UInt64(cls, dtype: dt.UInt64) -> sge.DataType:
        # Materialize uses 'uint8' for 64-bit unsigned integers
        return sge.DataType(this="uint8")


class MySQLType(SqlglotType):
    dialect = "mysql"
    # these are mysql's defaults, see
    # https://dev.mysql.com/doc/refman/8.0/en/fixed-point-types.html
    default_decimal_precision = 10
    default_decimal_scale = 0

    unknown_type_strings = FrozenDict({"year(4)": dt.uint8, "inet6": dt.inet})

    @classmethod
    def _from_ibis_Binary(cls, dtype: dt.Binary) -> sge.DataType:
        # MySQL VARBINARY requires a length; use BLOB for arbitrary binary data
        return sge.DataType(this=typecode.BLOB)

    @classmethod
    def _from_sqlglot_BIT(
        cls, nbits: sge.DataTypeParam, nullable: bool | None = None
    ) -> dt.Integer:
        nbits = int(nbits.this.this)
        if nbits > 32:
            return dt.Int64(nullable=nullable)
        elif nbits > 16:
            return dt.Int32(nullable=nullable)
        elif nbits > 8:
            return dt.Int16(nullable=nullable)
        else:
            return dt.Int8(nullable=nullable)

    @classmethod
    def _from_sqlglot_DATETIME(
        cls, scale=None, nullable: bool | None = None
    ) -> dt.Timestamp:
        if scale is not None:
            scale = int(scale.this.this)
        return dt.Timestamp(
            # scale of zero means "no scale", which differs from the SQL
            # standard
            #
            # see
            # https://dev.mysql.com/doc/refman/8.4/en/fractional-seconds.html
            # for details
            scale=scale or None,
            nullable=nullable,
        )

    @classmethod
    def _from_sqlglot_TIMESTAMP(
        cls, scale: int | None = None, nullable: bool | None = None
    ) -> dt.Timestamp:
        return dt.Timestamp(timezone="UTC", nullable=nullable)

    @classmethod
    def from_adbc_field(cls, field: pa.Field) -> dt.DataType:
        """Convert an Arrow field returned by the ADBC MySQL driver to an ibis type.

        The Arrow type alone loses information (signedness, decimal
        precision/scale, fractional seconds, ...), so prefer the database type
        the driver reports in the field metadata when there is one.
        """
        from ibis.formats.pyarrow import PyArrowType

        meta = {k.decode(): v.decode() for k, v in (field.metadata or {}).items()}
        db_type = meta.get("sql.database_type_name", "")
        nullable = field.nullable

        if db_type.startswith("UNSIGNED"):
            base = db_type.removeprefix("UNSIGNED ").lower()
            return cls.from_string(f"{base} unsigned", nullable=nullable)
        elif db_type == "DECIMAL":
            return dt.Decimal(
                int(meta["sql.precision"]), int(meta["sql.scale"]), nullable=nullable
            )
        elif db_type in ("DATETIME", "TIMESTAMP"):
            scale = int(meta.get("sql.fractional_seconds_precision", 0))
            return dt.Timestamp(
                timezone="UTC" if db_type == "TIMESTAMP" else None,
                scale=scale or None,
                nullable=nullable,
            )
        elif db_type == "YEAR":
            return dt.UInt8(nullable=nullable)
        elif db_type == "SET":
            return dt.Array(dt.string, nullable=nullable)
        return PyArrowType.to_ibis(field.type, nullable)

    @classmethod
    def _from_ibis_Array(cls, dtype: dt.Array) -> sge.DataType:
        raise com.UnsupportedBackendType("Array types aren't supported in MySQL")

    @classmethod
    def _from_ibis_String(cls, dtype: dt.String) -> sge.DataType:
        return sge.DataType(this=typecode.TEXT)


class DuckDBType(SqlglotType):
    dialect = "duckdb"
    default_decimal_precision = 18
    default_decimal_scale = 3
    default_interval_precision = "us"

    unknown_type_strings = FrozenDict({"wkb_blob": dt.binary})

    @classmethod
    def _from_sqlglot_TIMESTAMP(
        cls, scale: int | None = None, nullable: bool | None = None
    ) -> dt.Timestamp:
        return dt.Timestamp(scale=6, nullable=nullable)

    @classmethod
    def _from_sqlglot_TIMESTAMPTZ(cls, nullable: bool | None = None) -> dt.Timestamp:
        return dt.Timestamp(scale=6, timezone="UTC", nullable=nullable)

    @classmethod
    def _from_sqlglot_TIMESTAMP_S(cls, nullable: bool | None = None) -> dt.Timestamp:
        return dt.Timestamp(scale=0, nullable=nullable)

    @classmethod
    def _from_sqlglot_TIMESTAMP_MS(cls, nullable: bool | None = None) -> dt.Timestamp:
        return dt.Timestamp(scale=3, nullable=nullable)

    @classmethod
    def _from_sqlglot_TIMESTAMP_NS(cls, nullable: bool | None = None) -> dt.Timestamp:
        return dt.Timestamp(scale=9, nullable=nullable)

    @classmethod
    def _from_ibis_GeoSpatial(cls, dtype: dt.GeoSpatial):
        assert dtype.geotype == "geometry", (
            "DuckDB only supports geometry types; geography types are not supported"
        )
        return sge.DataType(this=typecode.GEOMETRY)

    _from_ibis_Point = _from_ibis_LineString = _from_ibis_Polygon = (
        _from_ibis_MultiLineString
    ) = _from_ibis_MultiPoint = _from_ibis_MultiPolygon = _from_ibis_GeoSpatial

    @classmethod
    def _from_ibis_String(cls, dtype: dt.String) -> sge.DataType:
        return sge.DataType(this=typecode.VARCHAR)


class TrinoType(SqlglotType):
    dialect = "trino"
    default_decimal_precision = 18
    default_decimal_scale = 3
    default_temporal_scale = 3

    unknown_type_strings = FrozenDict(
        {
            "interval year to month": dt.Interval("M"),
            "interval day to second": dt.Interval("ms"),
        }
    )

    @classmethod
    def _from_ibis_Interval(cls, dtype: dt.Interval) -> sge.DataType:
        assert dtype.unit is not None, "interval unit cannot be None"
        if (short := dtype.unit.short) in ("Y", "Q", "M"):
            return sge.DataType(
                this=typecode.INTERVAL,
                expressions=[
                    sge.IntervalSpan(
                        this=sge.Var(this="YEAR"), expression=sge.Var(this="MONTH")
                    )
                ],
            )
        elif short in ("D", "h", "m", "s", "ms", "us", "ns"):
            return sge.DataType(
                this=typecode.INTERVAL,
                expressions=[
                    sge.IntervalSpan(
                        this=sge.Var(this="DAY"), expression=sge.Var(this="SECOND")
                    )
                ],
            )
        else:
            raise NotImplementedError(
                f"Trino does not support {dtype.unit.name} intervals"
            )

    @classmethod
    def _from_sqlglot_UBIGINT(cls, nullable: bool | None = None):
        return dt.Decimal(precision=19, scale=0, nullable=nullable)

    @classmethod
    def _from_ibis_UInt64(cls, dtype):
        return sge.DataType(
            this=typecode.DECIMAL,
            expressions=[
                sge.DataTypeParam(this=sge.convert(19)),
                sge.DataTypeParam(this=sge.convert(0)),
            ],
        )

    @classmethod
    def _from_sqlglot_UINT(cls, nullable: bool | None = None):
        return dt.Int64(nullable=nullable)

    @classmethod
    def _from_ibis_UInt32(cls, dtype):
        return sge.DataType(this=typecode.BIGINT)

    @classmethod
    def _from_sqlglot_USMALLINT(cls, nullable: bool | None = None):
        return dt.Int32(nullable=nullable)

    @classmethod
    def _from_ibis_UInt16(cls, dtype):
        return sge.DataType(this=typecode.INT)

    @classmethod
    def _from_sqlglot_UTINYINT(cls, nullable: bool | None = None):
        return dt.Int16(nullable=nullable)

    @classmethod
    def _from_ibis_UInt8(cls, dtype):
        return sge.DataType(this=typecode.SMALLINT)


class DruidType(SqlglotType):
    # druid doesn't have a sophisticated type system and hive is close enough
    dialect = "hive"
    unknown_type_strings = FrozenDict({"complex<json>": dt.json})


class OracleType(SqlglotType):
    dialect = "oracle"

    default_decimal_precision = 38
    default_decimal_scale = 9

    default_temporal_scale = 9

    unknown_type_strings = FrozenDict({"raw": dt.binary})

    @classmethod
    def _from_ibis_Array(cls, dtype: dt.Array) -> sge.DataType:
        raise com.UnsupportedBackendType("Array types aren't supported in Oracle")

    @classmethod
    def _from_sqlglot_FLOAT(cls, nullable: bool | None = None) -> dt.Float64:
        return dt.Float64(nullable=nullable)

    @classmethod
    def _from_sqlglot_DECIMAL(
        cls, precision=None, scale=None, nullable: bool | None = None
    ) -> dt.Decimal:
        if scale is None or int(scale.this.this) == 0:
            return dt.Int64(nullable=nullable)
        else:
            return super()._from_sqlglot_DECIMAL(precision, scale)

    @classmethod
    def _from_ibis_String(cls, dtype: dt.String) -> sge.DataType:
        expressions = [
            sge.DataTypeParam(
                this=sge.convert(dtype.length if dtype.length is not None else 4000)
            )
        ]
        return sge.DataType(
            this=typecode.VARCHAR, expressions=expressions, is_nested=False
        )


class SnowflakeType(SqlglotType):
    dialect = "snowflake"

    default_decimal_precision = 38
    default_decimal_scale = 9

    default_temporal_scale = 9

    @classmethod
    def _from_sqlglot_VARCHAR(
        cls, length: sge.DataTypeParam | None = None, nullable: bool | None = None
    ) -> dt.String:
        if length is not None and (bound := length.this.this).isdigit():
            bound = int(bound)
        else:
            bound = None
        # treat max length as no length specified
        return dt.String(length=bound if bound != 1 << 24 else None, nullable=nullable)

    @classmethod
    def _from_sqlglot_FLOAT(cls, nullable: bool | None = None) -> dt.Float64:
        return dt.Float64(nullable=nullable)

    @classmethod
    def _from_sqlglot_DECIMAL(
        cls, precision=None, scale=None, nullable: bool | None = None
    ) -> dt.Decimal:
        if scale is None or int(scale.this.this) == 0:
            return dt.Int64(nullable=nullable)
        else:
            return super()._from_sqlglot_DECIMAL(precision, scale, nullable=nullable)

    @classmethod
    def _from_sqlglot_ARRAY(
        cls,
        value_type: sge.DataType | None = None,
        length: sge.Literal | None = None,
        nullable: bool | None = None,
    ) -> dt.Array:
        return dt.Array(dt.json, nullable=nullable)

    @classmethod
    def _from_ibis_JSON(cls, dtype: dt.JSON) -> sge.DataType:
        return sge.DataType(this=typecode.VARIANT)

    @classmethod
    def _from_ibis_Array(cls, dtype: dt.Array) -> sge.DataType:
        return sge.DataType(this=typecode.ARRAY, nested=True)

    @classmethod
    def _from_ibis_Map(cls, dtype: dt.Map) -> sge.DataType:
        return sge.DataType(this=typecode.OBJECT, nested=True)

    @classmethod
    def _from_ibis_Struct(cls, dtype: dt.Struct) -> sge.DataType:
        return sge.DataType(this=typecode.OBJECT, nested=True)


class SQLiteType(SqlglotType):
    dialect = "sqlite"

    @classmethod
    def _from_sqlglot_INT(cls, nullable: bool | None = None) -> dt.Int64:
        return dt.Int64(nullable=nullable)

    @classmethod
    def _from_sqlglot_FLOAT(cls, nullable: bool | None = None) -> dt.Float64:
        return dt.Float64(nullable=nullable)

    @classmethod
    def _from_ibis_Array(cls, dtype: dt.Array) -> NoReturn:
        raise com.UnsupportedBackendType("Array types aren't supported in SQLite")

    @classmethod
    def _from_ibis_Map(cls, dtype: dt.Map) -> NoReturn:
        raise com.UnsupportedBackendType("Map types aren't supported in SQLite")

    @classmethod
    def _from_ibis_Struct(cls, dtype: dt.Struct) -> sge.DataType:
        raise com.UnsupportedBackendType("Struct types aren't supported in SQLite")


class ImpalaType(SqlglotType):
    dialect = "impala"

    default_decimal_precision = 9
    default_decimal_scale = 0

    @classmethod
    def _from_ibis_Array(cls, dtype: dt.Array) -> NoReturn:
        raise com.UnsupportedBackendType("Array types aren't supported in Impala")

    @classmethod
    def _from_ibis_Map(cls, dtype: dt.Map) -> NoReturn:
        raise com.UnsupportedBackendType("Map types aren't supported in Impala")

    @classmethod
    def _from_ibis_Struct(cls, dtype: dt.Struct) -> sge.DataType:
        raise com.UnsupportedBackendType("Struct types aren't supported in Impala")


class PySparkType(SqlglotType):
    dialect = "spark"

    default_decimal_precision = 38
    default_decimal_scale = 18


class BigQueryType(SqlglotType):
    dialect = "bigquery"

    default_decimal_precision = 38
    default_decimal_scale = 9

    @classmethod
    def _from_sqlglot_NUMERIC(cls, nullable: bool | None = None) -> dt.Decimal:
        return dt.Decimal(
            cls.default_decimal_precision, cls.default_decimal_scale, nullable=nullable
        )

    @classmethod
    def _from_sqlglot_BIGNUMERIC(cls, nullable: bool | None = None) -> dt.Decimal:
        return dt.Decimal(76, 38, nullable=nullable)

    @classmethod
    def _from_sqlglot_DATETIME(cls, nullable: bool | None = None) -> dt.Timestamp:
        return dt.Timestamp(timezone=None, nullable=nullable)

    @classmethod
    def _from_sqlglot_TIMESTAMP(
        cls, scale: int | None = None, nullable: bool | None = None
    ) -> dt.Timestamp:
        return dt.Timestamp(timezone=None, nullable=nullable)

    @classmethod
    def _from_sqlglot_TIMESTAMPTZ(cls, nullable: bool | None = None) -> dt.Timestamp:
        return dt.Timestamp(timezone="UTC", nullable=nullable)

    @classmethod
    def _from_sqlglot_GEOGRAPHY(
        cls,
        arg: sge.DataTypeParam | None = None,
        srid: sge.DataTypeParam | None = None,
        nullable: bool | None = None,
    ) -> dt.GeoSpatial:
        return dt.GeoSpatial(geotype="geography", srid=4326, nullable=nullable)

    @classmethod
    def _from_sqlglot_TINYINT(cls, nullable: bool | None = None) -> dt.Int64:
        return dt.Int64(nullable=nullable)

    _from_sqlglot_UINT = _from_sqlglot_USMALLINT = _from_sqlglot_UTINYINT = (
        _from_sqlglot_INT
    ) = _from_sqlglot_SMALLINT = _from_sqlglot_TINYINT

    @classmethod
    def _from_sqlglot_UBIGINT(cls) -> NoReturn:
        raise com.UnsupportedBackendType(
            "Unsigned BIGINT isn't representable in BigQuery INT64"
        )

    @classmethod
    def _from_sqlglot_FLOAT(cls, nullable: bool | None = None) -> dt.Float64:
        return dt.Float64(nullable=nullable)

    @classmethod
    def _from_sqlglot_MAP(cls) -> NoReturn:
        raise com.UnsupportedBackendType("Maps are not supported in BigQuery")

    @classmethod
    def _from_ibis_Map(cls, dtype: dt.Map) -> NoReturn:
        raise com.UnsupportedBackendType("Maps are not supported in BigQuery")

    @classmethod
    def _from_ibis_Timestamp(cls, dtype: dt.Timestamp) -> sge.DataType:
        if dtype.timezone is None:
            return sge.DataType(this=typecode.DATETIME)
        elif dtype.timezone == "UTC":
            return sge.DataType(this=typecode.TIMESTAMPTZ)
        else:
            raise com.UnsupportedBackendType(
                "BigQuery does not support timestamps with timezones other than 'UTC'"
            )

    @classmethod
    def _from_ibis_Decimal(cls, dtype: dt.Decimal) -> sge.DataType:
        msg = (
            "BigQuery only supports decimal types with precision <= 38 and "
            f"scale <= 9 (NUMERIC) or precision <= 76 and scale <= 38 (BIGNUMERIC). "
            f"Current precision: {dtype.precision}. Current scale: {dtype.scale}"
        )
        precision = dtype.precision
        scale = dtype.scale

        max_precision = precision or 0
        max_scale = scale or 0

        if max_precision <= 38 and max_scale <= 9:
            return sge.DataType(this=typecode.DECIMAL)
        elif max_precision <= 76 and max_scale <= 38:
            return sge.DataType(this=typecode.BIGDECIMAL)
        else:
            raise com.UnsupportedBackendType(msg)

    @classmethod
    def _from_ibis_UInt64(cls, dtype: dt.UInt64) -> NoReturn:
        raise com.UnsupportedBackendType(
            f"Conversion from {dtype} to BigQuery integer type (Int64) is lossy"
        )

    @classmethod
    def _from_ibis_UInt32(cls, dtype: dt.UInt32) -> sge.DataType:
        return sge.DataType(this=typecode.BIGINT)

    _from_ibis_UInt8 = _from_ibis_UInt16 = _from_ibis_UInt32

    @classmethod
    def _from_ibis_GeoSpatial(cls, dtype: dt.GeoSpatial) -> sge.DataType:
        if (dtype.geotype, dtype.srid) == ("geography", 4326):
            return sge.DataType(this=typecode.GEOGRAPHY)
        else:
            raise com.UnsupportedBackendType(
                "BigQuery geography uses points on WGS84 reference ellipsoid."
                f"Current geotype: {dtype.geotype}, Current srid: {dtype.srid}"
            )

    @classmethod
    def _from_ibis_Struct(cls, dtype: dt.Struct) -> sge.DataType:
        fields = [
            sge.ColumnDef(
                # always quote struct fields to allow reserved words as field names
                this=sg.to_identifier(name, quoted=True),
                # Bigquery supports embeddable nulls
                kind=cls.from_ibis(field),
                constraints=(
                    None
                    if field.nullable
                    else [sge.ColumnConstraint(kind=sge.NotNullColumnConstraint())]
                ),
            )
            for name, field in dtype.items()
        ]
        return sge.DataType(this=typecode.STRUCT, expressions=fields, nested=True)


class BigQueryUDFType(BigQueryType):
    @classmethod
    def _from_ibis_Int64(cls, dtype: dt.Int64) -> NoReturn:
        raise com.UnsupportedBackendType(
            "int64 is not a supported input or output type in BigQuery UDFs; use float64 instead"
        )


class ExasolType(SqlglotType):
    dialect = "exasol"

    default_temporal_scale = 3

    default_decimal_precision = 18
    default_decimal_scale = 0

    @classmethod
    def _from_ibis_String(cls, dtype: dt.String) -> sge.DataType:
        length = dtype.length
        return sge.DataType(
            this=typecode.VARCHAR,
            expressions=[
                sge.DataTypeParam(
                    this=sge.convert(length if length is not None else 2_000_000)
                )
            ],
        )

    @classmethod
    def _from_sqlglot_DECIMAL(
        cls,
        precision: sge.DataTypeParam | None = None,
        scale: sge.DataTypeParam | None = None,
        nullable: bool | None = None,
    ) -> dt.Decimal:
        if precision is None:
            precision = cls.default_decimal_precision
        else:
            precision = int(precision.this.this)

        if scale is None:
            scale = cls.default_decimal_scale
        else:
            scale = int(scale.this.this)

        if not scale:
            if 0 < precision <= 3:
                return dt.Int8(nullable=nullable)
            elif 3 < precision <= 9:
                return dt.Int16(nullable=nullable)
            elif 9 < precision <= 18:
                return dt.Int32(nullable=nullable)
            elif 18 < precision <= 36:
                return dt.Int64(nullable=nullable)
            else:
                raise com.UnsupportedBackendType(
                    "Decimal precision is too large; Exasol supports precision up to 36."
                )
        return dt.Decimal(precision, scale, nullable=nullable)

    @classmethod
    def _from_ibis_Array(cls, dtype: dt.Array) -> NoReturn:
        raise com.UnsupportedBackendType("Arrays not supported in Exasol")

    @classmethod
    def _from_ibis_Map(cls, dtype: dt.Map) -> NoReturn:
        raise com.UnsupportedBackendType("Maps not supported in Exasol")

    @classmethod
    def _from_ibis_Struct(cls, dtype: dt.Struct) -> NoReturn:
        raise com.UnsupportedBackendType("Structs not supported in Exasol")

    @classmethod
    def _from_ibis_Timestamp(cls, dtype: dt.Timestamp) -> sge.DataType:
        code = typecode.TIMESTAMP if dtype.timezone is None else typecode.TIMESTAMPTZ
        return sge.DataType(this=code)

    @classmethod
    def _from_sqlglot_ARRAY(
        cls,
        value_type: sge.DataType,
        length: sge.Literal | None = None,
        nullable: bool | None = None,
    ) -> NoReturn:
        raise com.UnsupportedBackendType("Arrays not supported in Exasol")

    @classmethod
    def _from_sqlglot_MAP(cls, key: sge.DataType, value: sge.DataType) -> NoReturn:
        raise com.UnsupportedBackendType("Maps not supported in Exasol")

    @classmethod
    def _from_sqlglot_STRUCT(cls, *cols: sge.ColumnDef) -> NoReturn:
        raise com.UnsupportedBackendType("Structs not supported in Exasol")


class MSSQLType(SqlglotType):
    dialect = "mssql"

    unknown_type_strings = FrozenDict({"hierarchyid": dt.string})

    @classmethod
    def _from_sqlglot_BIT(cls, nullable: bool | None = None):
        return dt.Boolean(nullable=nullable)

    @classmethod
    def _from_sqlglot_IMAGE(cls, nullable: bool | None = None):
        return dt.Binary(nullable=nullable)

    @classmethod
    def _from_sqlglot_DATETIME(cls, n=None, nullable: bool | None = None):
        return dt.Timestamp(
            scale=n if n is None else int(n.this.this), nullable=nullable
        )

    @classmethod
    def _from_sqlglot_TIMESTAMP(
        cls, scale: int | None = None, nullable: bool | None = None
    ):
        return dt.Binary(nullable=False)

    @classmethod
    def _from_ibis_String(cls, dtype: dt.String) -> sge.DataType:
        return sge.DataType(
            this=typecode.VARCHAR,
            expressions=[
                sge.DataTypeParam(
                    this=(
                        sge.Var(this="max")
                        if (length := dtype.length) is None
                        else sge.convert(length)
                    )
                )
            ],
        )

    @classmethod
    def _from_sqlglot_VARCHAR(
        cls, length: sge.DataTypeParam | None = None, nullable: bool | None = None
    ) -> dt.String:
        if length is not None and (bound := length.this.this).isdigit():
            bound = int(bound)
        else:
            bound = None
        return dt.String(length=bound, nullable=nullable)

    @classmethod
    def _from_ibis_Array(cls, dtype: dt.String) -> sge.DataType:
        raise com.UnsupportedBackendType("SQL Server does not support arrays")

    @classmethod
    def _from_ibis_Map(cls, dtype: dt.String) -> sge.DataType:
        raise com.UnsupportedBackendType("SQL Server does not support ")

    @classmethod
    def _from_ibis_Struct(cls, dtype: dt.String) -> sge.DataType:
        raise com.UnsupportedBackendType("SQL Server does not support structs")

    @classmethod
    def _from_sqlglot_ARRAY(
        cls,
        value_type: sge.DataType,
        length: sge.Literal | None = None,
        nullable: bool | None = None,
    ) -> NoReturn:
        raise com.UnsupportedBackendType("SQL Server does not support arrays")

    @classmethod
    def _from_sqlglot_MAP(cls) -> sge.DataType:
        raise com.UnsupportedBackendType("SQL Server does not support map")

    @classmethod
    def _from_sqlglot_STRUCT(cls) -> sge.DataType:
        raise com.UnsupportedBackendType("SQL Server does not support structs")


class ClickHouseType(SqlglotType):
    dialect = "clickhouse"
    default_decimal_precision = None
    default_decimal_scale = None
    default_nullable = False

    unknown_type_strings = FrozenDict(
        {
            "ipv4": dt.INET(nullable=default_nullable),
            "ipv6": dt.INET(nullable=default_nullable),
            "object('json')": dt.JSON(nullable=default_nullable),
            "array(null)": dt.Array(dt.null, nullable=default_nullable),
            "array(nothing)": dt.Array(dt.null, nullable=default_nullable),
        }
    )

    @classmethod
    def from_ibis(cls, dtype: dt.DataType) -> sge.DataType:
        typ = super().from_ibis(dtype)

        if typ.args.get("nullable") is True:
            return typ

        typ.args["nullable"] = dtype.nullable and not (
            # nested types cannot be nullable in clickhouse
            dtype.is_map() or dtype.is_array() or dtype.is_struct()
        )
        return typ

    @classmethod
    def _from_sqlglot_NULLABLE(
        cls,
        inner_type: sge.DataType,
        # nullable is ignored when explicitly wrapped in ClickHouse's Nullable
        # type modifier
        #
        # NULLABLE was removed in sqlglot 25.11, but this remains for backwards
        # compatibility in Ibis
        nullable: bool | None = None,
    ) -> dt.DataType:
        return cls.to_ibis(inner_type, nullable=True)

    @classmethod
    def _from_sqlglot_DATETIME(
        cls, timezone: sge.DataTypeParam | None = None, nullable: bool | None = None
    ) -> dt.Timestamp:
        return dt.Timestamp(
            scale=0,
            timezone=None if timezone is None else timezone.this.this,
            nullable=nullable,
        )

    @classmethod
    def _from_sqlglot_DATETIME64(
        cls,
        scale: sge.DataTypeSize | None = None,
        timezone: sge.Literal | None = None,
        nullable: bool | None = None,
    ) -> dt.Timestamp:
        return dt.Timestamp(
            timezone=None if timezone is None else timezone.this.this,
            scale=int(scale.this.this),
            nullable=nullable,
        )

    @classmethod
    def _from_sqlglot_LOWCARDINALITY(
        cls, inner_type: sge.DataType, nullable: bool | None = None
    ) -> dt.DataType:
        return cls.to_ibis(inner_type, nullable=nullable)

    @classmethod
    def _from_sqlglot_NESTED(
        cls, *fields: sge.DataType, nullable: bool | None = None
    ) -> dt.Struct:
        fields = {
            field.name: dt.Array(cls.to_ibis(field.args["kind"]), nullable=nullable)
            for field in fields
        }
        return dt.Struct(fields, nullable=nullable)

    @classmethod
    def _from_ibis_Timestamp(cls, dtype: dt.Timestamp) -> sge.DataType:
        if dtype.timezone is None:
            timezone = None
        else:
            timezone = sge.DataTypeParam(this=sge.Literal.string(dtype.timezone))

        if dtype.scale is None:
            return sge.DataType(this=typecode.DATETIME, expressions=[timezone])
        else:
            scale = sge.DataTypeParam(this=sge.Literal.number(dtype.scale))
            return sge.DataType(this=typecode.DATETIME64, expressions=[scale, timezone])

    @classmethod
    def _from_ibis_Map(cls, dtype: dt.Map) -> sge.DataType:
        # key cannot be nullable in clickhouse
        key_type = cls.from_ibis(dtype.key_type.copy(nullable=False))
        value_type = cls.from_ibis(dtype.value_type)
        return sge.DataType(
            this=typecode.MAP, expressions=[key_type, value_type], nested=True
        )

    @classmethod
    def _from_ibis_String(cls, dtype: dt.String) -> sge.DataType:
        if (length := dtype.length) is None:
            return super()._from_ibis_String(dtype)
        return sge.DataType(
            this=typecode.FIXEDSTRING,
            expressions=[sge.DataTypeParam(this=sge.convert(length))],
        )


class FlinkType(SqlglotType):
    dialect = "flink"
    default_decimal_precision = 38
    default_decimal_scale = 18

    @classmethod
    def _from_ibis_Binary(cls, dtype: dt.Binary) -> sge.DataType:
        return sge.DataType(this=typecode.VARBINARY)

    @classmethod
    def _from_ibis_Map(cls, dtype: dt.Map) -> sge.DataType:
        # key cannot be nullable in clickhouse
        key_type = cls.from_ibis(dtype.key_type.copy(nullable=False))
        value_type = cls.from_ibis(dtype.value_type)
        return sge.DataType(
            this=typecode.MAP,
            expressions=[
                sge.Var(this=key_type.sql(cls.dialect) + " NOT NULL"),
                value_type,
            ],
            nested=True,
        )


class DatabricksType(SqlglotType):
    dialect = "databricks"

    @classmethod
    def _from_ibis_JSON(cls, dtype: dt.JSON) -> sge.DataType:
        return sge.DataType(this=typecode.VARIANT)

    @classmethod
    def _from_sqlglot_VARIANT(cls, nullable: bool | None = None) -> sge.DataType:
        return dt.JSON(nullable=nullable)

    _from_sqlglot_JSON = _from_sqlglot_VARIANT


class AthenaType(SqlglotType):
    dialect = "athena"


class SingleStoreDBType(MySQLType):
    """SingleStoreDB type implementation, inheriting from MySQL with SingleStoreDB-specific extensions.

    SingleStoreDB uses the MySQL protocol but has additional features:
    - Enhanced JSON support with columnstore optimizations
    - VECTOR type for AI/ML workloads
    - GEOGRAPHY type for extended geospatial operations
    - Better BOOLEAN type handling
    """

    dialect = "singlestore"

    @classmethod
    def to_ibis(cls, typ, nullable=True):
        """Convert SingleStoreDB type to Ibis type.

        Handles both standard MySQL types and SingleStoreDB-specific extensions.
        """
        if hasattr(typ, "this"):
            type_name = str(typ.this).upper()

            # Handle BOOLEAN type directly
            if type_name == "BOOLEAN":
                return dt.Boolean(nullable=nullable)

            # Handle TINYINT as Boolean - MySQL/SingleStoreDB convention
            if type_name.endswith("TINYINT"):
                # Check if it has explicit length parameter
                if hasattr(typ, "expressions") and typ.expressions:
                    # Extract length parameter from TINYINT(length)
                    length_param = typ.expressions[0]
                    if hasattr(length_param, "this") and hasattr(
                        length_param.this, "this"
                    ):
                        length = int(length_param.this.this)
                        if length == 1:
                            # TINYINT(1) is commonly used as BOOLEAN
                            return dt.Boolean(nullable=nullable)

            # Handle DATETIME with scale parameter specially
            if (
                type_name.endswith("DATETIME")
                and hasattr(typ, "expressions")
                and typ.expressions
            ):
                # Extract scale from the first parameter
                scale_param = typ.expressions[0]
                if hasattr(scale_param, "this") and hasattr(scale_param.this, "this"):
                    scale = int(scale_param.this.this)
                    return dt.Timestamp(scale=scale or None, nullable=nullable)

            # Handle BIT types with length parameter
            if (
                type_name.endswith("BIT")
                and hasattr(typ, "expressions")
                and typ.expressions
            ):
                # Extract bit length from the first parameter
                length_param = typ.expressions[0]
                if hasattr(length_param, "this") and hasattr(length_param.this, "this"):
                    bit_length = int(length_param.this.this)
                    # Map bit length to appropriate integer type
                    if bit_length <= 8:
                        return dt.Int8(nullable=nullable)
                    elif bit_length <= 16:
                        return dt.Int16(nullable=nullable)
                    elif bit_length <= 32:
                        return dt.Int32(nullable=nullable)
                    elif bit_length <= 64:
                        return dt.Int64(nullable=nullable)
                    else:
                        raise ValueError(f"BIT({bit_length}) is not supported")

            # Handle DECIMAL types with precision and scale parameters
            if (
                type_name.endswith(("DECIMAL", "NEWDECIMAL"))
                and hasattr(typ, "expressions")
                and typ.expressions
            ):
                # Extract precision and scale from parameters
                if len(typ.expressions) >= 1:
                    precision_param = typ.expressions[0]
                    if hasattr(precision_param, "this") and hasattr(
                        precision_param.this, "this"
                    ):
                        precision = int(precision_param.this.this)

                        scale = 0  # Default scale
                        if len(typ.expressions) >= 2:
                            scale_param = typ.expressions[1]
                            if hasattr(scale_param, "this") and hasattr(
                                scale_param.this, "this"
                            ):
                                scale = int(scale_param.this.this)

                        return dt.Decimal(
                            precision=precision, scale=scale, nullable=nullable
                        )

            # Handle string types with length parameters (VARCHAR, CHAR)
            if (
                type_name.endswith(("VARCHAR", "CHAR"))
                and hasattr(typ, "expressions")
                and typ.expressions
            ):
                # Extract length from the first parameter
                length_param = typ.expressions[0]
                if hasattr(length_param, "this") and hasattr(length_param.this, "this"):
                    length = int(length_param.this.this)
                    return dt.String(length=length, nullable=nullable)

            # Extract just the type part (e.g., "DATETIME" from "TYPE.DATETIME")
            if "." in type_name:
                type_name = type_name.split(".")[-1]

            # Handle SingleStoreDB-specific types
            if type_name == "JSON":
                return dt.JSON(nullable=nullable)
            elif type_name == "GEOGRAPHY":
                return dt.Geometry(nullable=nullable)
            elif type_name == "GEOMETRY":
                return dt.Geometry(nullable=nullable)
            elif type_name == "VECTOR":
                return dt.Binary(nullable=nullable)

        # Fall back to parent implementation for standard types
        return super().to_ibis(typ, nullable=nullable)

    @classmethod
    def from_ibis(cls, dtype):
        """Convert Ibis type to SingleStoreDB type.

        Handles conversion from Ibis types to SingleStoreDB SQL types,
        including support for SingleStoreDB-specific features.
        """
        # Handle SingleStoreDB-specific type conversions
        if isinstance(dtype, dt.JSON):
            # SingleStoreDB has enhanced JSON support
            return sge.DataType(this=sge.DataType.Type.JSON)
        elif isinstance(dtype, dt.Array):
            # SingleStoreDB doesn't support native array types
            # Map arrays to JSON as a workaround for compatibility
            return sge.DataType(this=sge.DataType.Type.JSON)
        elif isinstance(dtype, dt.Geometry):
            # Use GEOMETRY type
            return sge.DataType(this=sge.DataType.Type.GEOMETRY)
        elif isinstance(dtype, dt.Binary):
            # Could be BLOB or VECTOR type - default to BLOB
            return sge.DataType(this=sge.DataType.Type.BLOB)
        elif isinstance(dtype, dt.UUID):
            # SingleStoreDB doesn't support UUID natively, map to CHAR(36)
            return sge.DataType(
                this=sge.DataType.Type.CHAR, expressions=[sge.convert(36)]
            )
        elif isinstance(dtype, dt.Timestamp):
            # SingleStoreDB only supports DATETIME precision 0 or 6
            # Normalize precision to nearest supported value
            if dtype.scale is not None:
                if dtype.scale <= 3:
                    # Use precision 0 for scales 0-3
                    precision = 0
                else:
                    # Use precision 6 for scales 4-9
                    precision = 6

                if precision == 0:
                    return sge.DataType(this=sge.DataType.Type.DATETIME)
                else:
                    return sge.DataType(
                        this=sge.DataType.Type.DATETIME,
                        expressions=[sge.convert(precision)],
                    )
            else:
                # Default DATETIME without precision
                return sge.DataType(this=sge.DataType.Type.DATETIME)

        # Fall back to parent implementation for standard types
        return super().from_ibis(dtype)

    @classmethod
    def from_string(cls, type_string, nullable=True):
        """Convert type string to Ibis type.

        Handles SingleStoreDB-specific type names and aliases.
        """
        import re

        type_string = type_string.strip().upper()

        # Handle SingleStoreDB's datetime type - map to timestamp
        if type_string.startswith("DATETIME"):
            # Extract scale parameter if present
            if "(" in type_string and ")" in type_string:
                # datetime(6) -> extract the 6
                scale_part = type_string[
                    type_string.find("(") + 1 : type_string.find(")")
                ].strip()
                try:
                    scale = int(scale_part)
                    return dt.Timestamp(scale=scale, nullable=nullable)
                except ValueError:
                    # Invalid scale, use default
                    pass
            return dt.Timestamp(nullable=nullable)

        # Handle DECIMAL types with precision/scale
        elif re.match(r"DECIMAL\(\d+(,\s*\d+)?\)", type_string):
            match = re.match(r"DECIMAL\((\d+)(?:,\s*(\d+))?\)", type_string)
            if match:
                precision = int(match.group(1))
                scale = int(match.group(2)) if match.group(2) else 0
                return dt.Decimal(precision=precision, scale=scale, nullable=nullable)

        # Handle BIT types with length
        elif re.match(r"BIT\(\d+\)", type_string):
            match = re.match(r"BIT\((\d+)\)", type_string)
            if match:
                bit_length = int(match.group(1))
                if bit_length <= 8:
                    return dt.Int8(nullable=nullable)
                elif bit_length <= 16:
                    return dt.Int16(nullable=nullable)
                elif bit_length <= 32:
                    return dt.Int32(nullable=nullable)
                elif bit_length <= 64:
                    return dt.Int64(nullable=nullable)

        # Handle CHAR/VARCHAR with length
        elif re.match(r"(CHAR|VARCHAR)\(\d+\)", type_string):
            match = re.match(r"(?:CHAR|VARCHAR)\((\d+)\)", type_string)
            if match:
                length = int(match.group(1))
                return dt.String(length=length, nullable=nullable)

        # Handle binary blob types
        elif type_string in ("BLOB", "MEDIUMBLOB", "LONGBLOB", "TINYBLOB"):
            return dt.Binary(nullable=nullable)

        # Handle binary types with length
        elif re.match(r"(BINARY|VARBINARY)\(\d+\)", type_string):
            return dt.Binary(nullable=nullable)

        # Handle VECTOR types with dimension and element type
        elif re.match(r"VECTOR\(\d+,\s*[A-Z0-9]+\)", type_string):
            match = re.match(r"VECTOR\((\d+),\s*([A-Z0-9]+)\)", type_string)
            if match:
                dimension = int(match.group(1))
                element_type = match.group(2).strip()

                # Map SingleStore element types to Ibis types
                element_type_mapping = {
                    "F16": dt.Float16,
                    "F32": dt.Float32,
                    "F64": dt.Float64,
                    "I8": dt.Int8,
                    "I16": dt.Int16,
                    "I32": dt.Int32,
                    "I64": dt.Int64,
                }

                ibis_element_type = element_type_mapping.get(element_type)
                if ibis_element_type:
                    return dt.Array(
                        ibis_element_type(nullable=False),
                        length=dimension,
                        nullable=nullable,
                    )
                else:
                    # Fallback to float32 for unknown element types
                    return dt.Array(
                        dt.Float32(nullable=False), length=dimension, nullable=nullable
                    )

        # Handle other SingleStoreDB types
        elif type_string == "JSON":
            return dt.JSON(nullable=nullable)
        elif type_string == "GEOGRAPHY":
            return dt.Geometry(nullable=nullable)
        elif type_string == "BOOLEAN":
            return dt.Boolean(nullable=nullable)

        # Fall back to parent implementation for other types
        return super().from_string(type_string, nullable=nullable)


class Db2Type(SqlglotType):
    dialect = "db2"

    default_decimal_precision = 31
    default_decimal_scale = 6

    # The longest VARCHAR, and what an unbounded `string` compiles to.
    max_varchar_length = 32672

    unknown_type_strings = FrozenDict(
        {
            "decfloat": dt.float64,
            "graphic": dt.string,
            "long varchar": dt.string,
            "vargraphic": dt.string,
        }
    )

    @classmethod
    def _from_sqlglot_VARCHAR(
        cls, length: sge.DataTypeParam | None = None, nullable: bool | None = None
    ) -> dt.String:
        bound = int(length.this.this) if length is not None else None
        # An unbounded `string` is created as VARCHAR(32672), so read that back
        # as unbounded. A column declared VARCHAR(32672) is indistinguishable
        # from it and is read back the same way.
        if bound == cls.max_varchar_length:
            bound = None
        return dt.String(length=bound, nullable=nullable)

    @classmethod
    def _from_sqlglot_TIMESTAMP(
        cls, scale: sge.DataTypeParam | None = None, nullable: bool | None = None
    ) -> dt.Timestamp:
        # Db2 allows up to 12 fractional digits; Ibis stops at 9.
        if scale is not None:
            scale = sge.DataTypeParam(this=sge.convert(min(int(scale.this.this), 9)))
        return super()._from_sqlglot_TIMESTAMP(scale=scale, nullable=nullable)

    @classmethod
    def _from_ibis_String(cls, dtype: dt.String) -> sge.DataType:
        length = dtype.length if dtype.length is not None else cls.max_varchar_length
        return sge.DataType(
            this=typecode.VARCHAR,
            expressions=[sge.DataTypeParam(this=sge.convert(length))],
            is_nested=False,
        )

    @classmethod
    def _from_ibis_Binary(cls, dtype: dt.Binary) -> sge.DataType:
        return sge.DataType(
            this=typecode.VARBINARY,
            expressions=[sge.DataTypeParam(this=sge.convert(32672))],
            is_nested=False,
        )

    @classmethod
    def _from_ibis_Array(cls, dtype: dt.Array) -> NoReturn:
        raise com.UnsupportedBackendType("Array types aren't supported in Db2")

    @classmethod
    def _from_ibis_Map(cls, dtype: dt.Map) -> NoReturn:
        raise com.UnsupportedBackendType("Map types aren't supported in Db2")

    @classmethod
    def _from_ibis_Struct(cls, dtype: dt.Struct) -> NoReturn:
        raise com.UnsupportedBackendType("Struct types aren't supported in Db2")

    @classmethod
    def _from_ibis_JSON(cls, dtype: dt.JSON) -> NoReturn:
        raise com.UnsupportedBackendType("JSON types aren't supported in Db2")

    @classmethod
    def _from_ibis_Null(cls, dtype: dt.Null) -> NoReturn:
        raise com.UnsupportedBackendType("Null types aren't supported in Db2")

    @classmethod
    def _from_ibis_UInt8(cls, dtype: dt.UInt8) -> NoReturn:
        raise com.UnsupportedBackendType("Unsigned integers aren't supported in Db2")

    @classmethod
    def _from_ibis_UInt16(cls, dtype: dt.UInt16) -> NoReturn:
        raise com.UnsupportedBackendType("Unsigned integers aren't supported in Db2")

    @classmethod
    def _from_ibis_UInt32(cls, dtype: dt.UInt32) -> NoReturn:
        raise com.UnsupportedBackendType("Unsigned integers aren't supported in Db2")

    @classmethod
    def _from_ibis_UInt64(cls, dtype: dt.UInt64) -> NoReturn:
        raise com.UnsupportedBackendType("Unsigned integers aren't supported in Db2")


# Import backend-specific type mappers before building _TYPE_MAPPERS

_TYPE_MAPPERS: dict[str, type[SqlglotType]] = {
    mapper.dialect: mapper
    for mapper in set(get_subclasses(SqlglotType)) - {SqlglotType, BigQueryUDFType}
}


def get_type_mapper(
    dialect: str | type[sg.Dialect] | sg.Dialect, /
) -> type[SqlglotType]:
    if isinstance(dialect, str):
        dialect_str = dialect.lower()
    else:
        # a dialect class, or an instance such as one pinned to a version
        dialect_cls = dialect if isinstance(dialect, type) else type(dialect)
        dialect_str = dialect_cls.__name__.lower()
    return _TYPE_MAPPERS[dialect_str]

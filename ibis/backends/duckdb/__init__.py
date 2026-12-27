"""DuckDB backend."""

from __future__ import annotations

import ast
import contextlib
import urllib
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import duckdb
import sqlglot as sg
import sqlglot.expressions as sge
from packaging.version import parse as vparse

import ibis
import ibis.backends.sql.compilers as sc
import ibis.common.exceptions as exc
import ibis.expr.datatypes as dt
import ibis.expr.operations as ops
import ibis.expr.schema as sch
import ibis.expr.types as ir
from ibis import util
from ibis.backends import (
    CanCreateDatabase,
    CanListCatalog,
    DirectExampleLoader,
    HasCurrentCatalog,
    HasCurrentDatabase,
    SupportsTempTables,
    UrlFromPath,
)
from ibis.backends.sql import SQLBackend
from ibis.backends.sql.compilers._compat import Drop
from ibis.backends.sql.compilers.base import STAR, AlterTable, C, RenameTable
from ibis.expr.operations.udf import InputType

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterable,
        Iterator,
        Mapping,
        MutableMapping,
        Sequence,
    )

    import pandas as pd
    import polars as pl
    import pyarrow as pa
    import pyarrow_hotfix  # noqa: F401
    import torch
    from fsspec import AbstractFileSystem

    from ibis.expr.schema import IntoSchema

try:
    from duckdb import func as _duckdb_func
except ImportError:
    from duckdb import functional as _duckdb_func


_UDF_INPUT_TYPE_MAPPING = {
    InputType.PYARROW: _duckdb_func.ARROW,
    InputType.PYTHON: _duckdb_func.NATIVE,
}


def _keeps_duckdb_type(typ: Any, target: pa.DataType) -> bool:
    """Whether record batches keep DuckDB's type `typ` instead of using `target`.

    That is only where casting to `target` isn't certain to work: for intervals
    and unions, which pyarrow can't cast, and for decimals with more decimal
    places than ibis expects, as it does for some decimal products.
    """
    import pyarrow as pa

    if typ.id in ("interval", "union"):
        return True
    if typ.id == "decimal":
        return (
            pa.types.is_decimal(target) and dict(typ.children)["scale"] > target.scale
        )
    if typ.id in ("list", "array"):
        return (
            pa.types.is_list(target) or pa.types.is_large_list(target)
        ) and _keeps_duckdb_type(typ.children[0][1], target.value_type)
    if typ.id == "struct":
        return pa.types.is_struct(target) and any(
            _keeps_duckdb_type(child, field.type)
            for (_, child), field in zip(typ.children, target)
        )
    if typ.id == "map" and pa.types.is_map(target):
        (_, key), (_, value) = typ.children
        return _keeps_duckdb_type(key, target.key_type) or _keeps_duckdb_type(
            value, target.item_type
        )
    return False


class _Settings:
    def __init__(self, con: duckdb.DuckDBPyConnection) -> None:
        self.con = con

    def __getitem__(self, key: str) -> Any:
        maybe_value = self.con.execute(
            "select value from duckdb_settings() where name = $1", [key]
        ).fetchone()
        if maybe_value is not None:
            return maybe_value[0]
        raise KeyError(key)

    def __setitem__(self, key, value):
        self.con.execute(f"SET {key} = {str(value)!r}")

    def __repr__(self):
        return repr(self.con.sql("from duckdb_settings()"))


class Backend(
    SupportsTempTables,
    SQLBackend,
    CanListCatalog,
    CanCreateDatabase,
    HasCurrentCatalog,
    HasCurrentDatabase,
    UrlFromPath,
    DirectExampleLoader,
):
    name = "duckdb"
    compiler = sc.duckdb.compiler
    supports_temporary_tables = True

    # counts what has been run on the connection, see `_read_batches`
    _queries_run = 0

    @property
    def dialect(self) -> sg.Dialect:
        """Return the SQL dialect used by the backend."""
        # sqlglot targets the latest DuckDB by default and writes lambdas as
        # `LAMBDA x : ...`, which DuckDB < 1.3 can't parse. Pinning the dialect
        # to the installed version keeps the `x -> ...` syntax for those versions.
        if (version := vparse(duckdb.__version__)) < vparse("1.3"):
            return sg.Dialect.get_or_raise(f"duckdb, version={version.base_version}")
        return super().dialect

    @property
    def settings(self) -> _Settings:
        self._queries_run += 1
        return _Settings(self.con)

    @property
    def current_catalog(self) -> str:
        with self._safe_raw_sql(sg.select(self.compiler.f.current_database())) as cur:
            [(db,)] = cur.fetchall()
        return db

    @property
    def current_database(self) -> str:
        with self._safe_raw_sql(sg.select(self.compiler.f.current_schema())) as cur:
            [(db,)] = cur.fetchall()
        return db

    # TODO(kszucs): should be moved to the base SQLGLot backend
    def raw_sql(self, query: str | sg.Expression, **kwargs: Any) -> Any:
        with contextlib.suppress(AttributeError):
            query = query.sql(dialect=self.name)
        self._queries_run += 1
        return self.con.execute(query, **kwargs)

    def create_table(
        self,
        name: str,
        /,
        obj: ir.Table
        | pd.DataFrame
        | pa.Table
        | pl.DataFrame
        | pl.LazyFrame
        | None = None,
        *,
        schema: IntoSchema | None = None,
        database: tuple[str, str] | str | None = None,
        temp: bool = False,
        overwrite: bool = False,
    ):
        """Create a table in DuckDB.

        Parameters
        ----------
        name
            Name of the table to create
        obj
            The data with which to populate the table; optional, but at least
            one of `obj` or `schema` must be specified
        schema
            The schema of the table to create; optional, but at least one of
            `obj` or `schema` must be specified
        database
            The name of the database in which to create the table; if not
            passed, the current database is used.

            For multi-level table hierarchies, you can pass in a dotted string
            path like `"catalog.database"` or a tuple of strings like
            `("catalog", "database")`.
        temp
            Create a temporary table
        overwrite
            If `True`, replace the table if it already exists, otherwise fail
            if the table exists
        """
        table_loc = self._to_sqlglot_table(database)

        if getattr(table_loc, "catalog", False) and temp:
            raise exc.UnsupportedArgumentError(
                "DuckDB can only create temporary tables in the `temp` catalog. "
                "Don't specify a catalog to enable temp table creation."
            )

        catalog = table_loc.catalog or self.current_catalog
        database = table_loc.db or self.current_database

        if obj is None and schema is None:
            raise ValueError("Either `obj` or `schema` must be specified")

        quoted = self.compiler.quoted
        dialect = self.dialect

        properties = []

        if temp:
            properties.append(sge.TemporaryProperty())
            catalog = "temp"
            database = "main"

        in_memory = False
        if obj is not None:
            if not isinstance(obj, ir.Expr):
                table = ibis.memtable(obj)
                in_memory = True
            else:
                table = obj

            self._run_pre_execute_hooks(table)

            query = self.compiler.to_sqlglot(table)
        else:
            query = None

        if schema is None:
            schema = table.schema()
        else:
            schema = ibis.schema(schema)

        if null_fields := schema.null_fields:
            raise exc.IbisTypeError(
                "DuckDB does not support creating tables with NULL typed columns. "
                "Ensure that every column has non-NULL type. "
                f"NULL columns: {null_fields}"
            )

        if overwrite:
            temp_name = util.gen_name("duckdb_table")
        else:
            temp_name = name

        initial_table = sg.table(temp_name, catalog=catalog, db=database, quoted=quoted)
        target = sge.Schema(
            this=initial_table,
            expressions=schema.to_sqlglot_column_defs(dialect),
        )

        create_stmt = sge.Create(
            kind="TABLE",
            this=target,
            properties=sge.Properties(expressions=properties),
        )

        # This is the same table as initial_table unless overwrite == True
        final_table = sg.table(name, catalog=catalog, db=database, quoted=quoted)
        with self._safe_raw_sql(create_stmt) as cur:
            if query is not None:
                columns = [
                    sge.to_identifier(col, quoted=quoted) for col in table.columns
                ]
                insert_stmt = sge.insert(
                    query, into=initial_table, columns=columns
                ).sql(dialect)
                cur.execute(insert_stmt).fetchall()

                if in_memory:
                    cur.execute(
                        Drop(kind="VIEW", this=table.get_name(), exists=True).sql(
                            dialect
                        )
                    )

            if overwrite:
                cur.execute(
                    Drop(kind="TABLE", this=final_table, exists=True).sql(dialect)
                )
                # TODO: This branching should be removed once DuckDB >=0.9.3 is
                # our lower bound (there's an upstream bug in 0.9.2 that
                # disallows renaming temp tables)
                # We should (pending that release) be able to remove the if temp
                # branch entirely.
                if temp:
                    cur.execute(
                        sge.Create(
                            kind="TABLE",
                            this=final_table,
                            expression=sg.select(STAR).from_(initial_table),
                            properties=sge.Properties(expressions=properties),
                        ).sql(dialect)
                    )
                    cur.execute(
                        Drop(kind="TABLE", this=initial_table, exists=True).sql(dialect)
                    )
                else:
                    cur.execute(
                        AlterTable(
                            this=initial_table, actions=[RenameTable(this=final_table)]
                        ).sql(dialect)
                    )

        return self.table(name, database=(catalog, database))

    def table(
        self, name: str, /, *, database: str | tuple[str, str] | None = None
    ) -> ir.Table:
        table_loc = self._to_sqlglot_table(database)

        # TODO: set these to better defaults
        catalog = table_loc.catalog or None
        database = table_loc.db or None

        table_schema = self.get_schema(name, catalog=catalog, database=database)
        # load geospatial only if geo columns
        if table_schema.geospatial:
            self.load_extension("spatial")
        return ops.DatabaseTable(
            name,
            schema=table_schema,
            source=self,
            namespace=ops.Namespace(catalog=catalog, database=database),
        ).to_expr()

    def get_schema(
        self,
        table_name: str,
        *,
        catalog: str | None = None,
        database: str | None = None,
    ) -> sch.Schema:
        """Compute the schema of a `table`.

        Parameters
        ----------
        table_name
            May **not** be fully qualified. Use `database` if you want to
            qualify the identifier.
        catalog
            Catalog name
        database
            Database name

        Returns
        -------
        sch.Schema
            Ibis schema
        """
        query = sge.Describe(
            this=sg.table(
                table_name, db=database, catalog=catalog, quoted=self.compiler.quoted
            )
        ).sql(self.dialect)

        try:
            pa_table = self._fetch_table(query)
        except duckdb.CatalogException:
            raise exc.TableNotFound(table_name)

        names = pa_table["column_name"].to_pylist()
        types = pa_table["column_type"].to_pylist()
        nullables = pa_table["null"].to_pylist()

        type_mapper = self.compiler.type_mapper
        return sch.Schema(
            {
                name: type_mapper.from_string(typ, nullable=null == "YES")
                for name, typ, null in zip(names, types, nullables)
            }
        )

    def _fetch_table(self, sql: str) -> pa.Table:
        self._queries_run += 1
        return self.con.sql(sql).to_arrow_table()

    @contextlib.contextmanager
    def _safe_raw_sql(self, *args, **kwargs):
        yield self.raw_sql(*args, **kwargs)

    def list_catalogs(self, *, like: str | None = None) -> list[str]:
        col = "catalog_name"
        query = sg.select(sge.Distinct(expressions=[sg.column(col)])).from_(
            sg.table("schemata", db="information_schema")
        )
        pa_table = self._fetch_table(query.sql(self.dialect))
        return self._filter_with_like(pa_table[col].to_pylist(), like)

    def list_databases(
        self, *, like: str | None = None, catalog: str | None = None
    ) -> list[str]:
        col = "schema_name"
        query = sg.select(sge.Distinct(expressions=[sg.column(col)])).from_(
            sg.table("schemata", db="information_schema")
        )

        if catalog is not None:
            query = query.where(sg.column("catalog_name").eq(sge.convert(catalog)))

        pa_table = self._fetch_table(query.sql(self.dialect))
        return self._filter_with_like(pa_table[col].to_pylist(), like=like)

    @staticmethod
    def _convert_kwargs(kwargs: MutableMapping) -> None:
        read_only = str(kwargs.pop("read_only", "False")).capitalize()
        try:
            kwargs["read_only"] = ast.literal_eval(read_only)
        except ValueError as e:
            raise ValueError(
                f"invalid value passed to ast.literal_eval: {read_only!r}"
            ) from e

    @property
    def version(self) -> str:
        # TODO: there is a `PRAGMA version` we could use instead
        import importlib.metadata

        return importlib.metadata.version("duckdb")

    def do_connect(
        self,
        database: str | Path = ":memory:",
        read_only: bool = False,
        extensions: Sequence[str] | None = None,
        **config: Any,
    ) -> None:
        """Create an Ibis client connected to a DuckDB database.

        ::: {.callout-note title="Changed in version 10.0.0"}
        Before, we had special handling if the user passed the `temp_directory`
        parameter, setting a custom default, and creating intermediate
        directories if necessary. Now, we do nothing, and just pass the value
        directly to DuckDB. You may need to add
        `Path(your_temp_dir).mkdir(exists_ok=True, parents=True)`
        to your code to maintain the old behavior.
        :::

        Parameters
        ----------
        database
            Path to a duckdb database.
        read_only
            Whether the database is read-only.
        extensions
            A list of duckdb extensions to install/load upon connection.
        config
            DuckDB configuration parameters. See the [DuckDB configuration
            documentation](https://duckdb.org/docs/sql/configuration) for
            possible configuration values.

        Examples
        --------
        >>> import ibis
        >>> ibis.duckdb.connect(threads=4, memory_limit="1GB")  # doctest: +ELLIPSIS
        <ibis.backends.duckdb.Backend object at 0x...>
        """
        if not isinstance(database, Path) and not database.startswith(
            ("md:", "motherduck:", ":memory:")
        ):
            database = Path(database).absolute()
        self.con = duckdb.connect(str(database), config=config, read_only=read_only)
        self._post_connect(extensions)

    @util.experimental
    @classmethod
    def from_connection(
        cls,
        con: duckdb.DuckDBPyConnection,
        /,
        *,
        extensions: Sequence[str] | None = None,
    ) -> Backend:
        """Create an Ibis client from an existing connection to a DuckDB database.

        Parameters
        ----------
        con
            An existing connection to a DuckDB database.
        extensions
            A list of duckdb extensions to install/load upon connection.
        """
        new_backend = cls(extensions=extensions)
        new_backend._can_reconnect = False
        new_backend.con = con
        new_backend._post_connect(extensions)
        return new_backend

    def _post_connect(self, extensions: Sequence[str] | None = None) -> None:
        # Load any pre-specified extensions
        if extensions is not None:
            self._load_extensions(extensions)

        # Default timezone, can't be set with `config`
        self.settings["timezone"] = "UTC"

        # setting this to false disables magic variables-as-tables discovery,
        # hopefully eliminating large classes of bugs
        if vparse(self.version) > vparse("1"):
            self.settings["python_enable_replacements"] = False

        self._record_batch_readers_consumed = {}

    def _load_extensions(
        self, extensions: list[str], force_install: bool = False
    ) -> None:
        f = self.compiler.f
        query = (
            sg.select(
                f.anon.unnest(
                    f.list_intersect(
                        f.list_append(C.aliases, C.extension_name),
                        f.list_value(*extensions),
                    )
                ),
                C.installed,
                C.loaded,
            )
            .from_(f.duckdb_extensions())
            .where(sg.not_(C.installed & C.loaded))
        )
        with self._safe_raw_sql(query) as cur:
            if not (not_installed_or_loaded := cur.fetchall()):
                return

            commands = [
                "FORCE " * force_install + f"INSTALL '{extension}'"
                for extension, installed, _ in not_installed_or_loaded
                if not installed
            ]
            commands.extend(
                f"LOAD '{extension}'"
                for extension, _, loaded in not_installed_or_loaded
                if not loaded
            )
            command = ";".join(commands)
            cur.execute(command)

    def load_extension(self, extension: str, force_install: bool = False) -> None:
        """Install and load a duckdb extension by name or path.

        Parameters
        ----------
        extension
            The extension name or path.
        force_install
            Force reinstallation of the extension.

        """
        self._load_extensions([extension], force_install=force_install)

    def create_database(
        self, name: str, /, *, catalog: str | None = None, force: bool = False
    ) -> None:
        if catalog is not None:
            raise exc.UnsupportedOperationError(
                "DuckDB cannot create a database in another catalog."
            )

        name = sg.table(name, catalog=catalog, quoted=self.compiler.quoted)
        with self._safe_raw_sql(sge.Create(this=name, kind="SCHEMA", replace=force)):
            pass

    def drop_database(
        self, name: str, /, *, catalog: str | None = None, force: bool = False
    ) -> None:
        if catalog is not None and catalog != self.current_catalog:
            raise exc.UnsupportedOperationError(
                "DuckDB cannot drop a database in another catalog."
            )

        name = sg.table(name, catalog=catalog, quoted=self.compiler.quoted)
        with self._safe_raw_sql(Drop(this=name, kind="SCHEMA", replace=force)):
            pass

    @util.experimental
    def read_json(
        self,
        paths: str | list[str] | tuple[str],
        /,
        *,
        table_name: str | None = None,
        columns: Mapping[str, str] | None = None,
        **kwargs,
    ) -> ir.Table:
        """Read newline-delimited JSON into an ibis table.

        ::: {.callout-note}
        ## This feature requires duckdb>=0.7.0
        :::

        Parameters
        ----------
        paths
            File or list of files
        table_name
            An optional name to use for the created table. This defaults to a
            sequentially generated name.
        columns
            Optional mapping from string column name to duckdb type string.
        **kwargs
            Additional keyword arguments passed to DuckDB's `read_json_auto` function.

            See https://duckdb.org/docs/data/json/overview.html#json-loading
            for parameters and more information about reading JSON.

        Returns
        -------
        Table
            An ibis table expression
        """
        if not table_name:
            table_name = util.gen_name("read_json")

        options = [
            sg.to_identifier(key).eq(sge.convert(val)) for key, val in kwargs.items()
        ]

        if columns:
            options.append(
                sg.to_identifier("columns").eq(
                    sge.Struct.from_arg_list(
                        [
                            sge.PropertyEQ(
                                this=sg.to_identifier(key),
                                expression=sge.convert(value),
                            )
                            for key, value in columns.items()
                        ]
                    )
                )
            )

        self._create_temp_view(
            table_name,
            sg.select(STAR).from_(
                self.compiler.f.read_json_auto(
                    util.normalize_filenames(paths), *options
                )
            ),
        )

        return self.table(table_name)

    def read_csv(
        self,
        paths: str | list[str] | tuple[str],
        /,
        *,
        table_name: str | None = None,
        columns: Mapping[str, str | dt.DataType] | None = None,
        types: Mapping[str, str | dt.DataType] | None = None,
        **kwargs: Any,
    ) -> ir.Table:
        """Register a CSV file as a table in the current database.

        Parameters
        ----------
        paths
            The data source(s). May be a path to a file or directory of CSV
            files, or an iterable of CSV files.
        table_name
            An optional name to use for the created table. This defaults to a
            sequentially generated name.
        columns
            An optional mapping of **all** column names to their types.
        types
            An optional mapping of a **subset** of column names to their types.
        **kwargs
            Additional keyword arguments passed to DuckDB loading function.
            See https://duckdb.org/docs/data/csv for more information.

        Returns
        -------
        ir.Table
            The just-registered table.

        Examples
        --------
        Generate some data

        >>> import tempfile
        >>> data = b'''
        ... lat,lon,geom
        ... 1.0,2.0,POINT (1 2)
        ... 2.0,3.0,POINT (2 3)
        ... '''
        >>> with tempfile.NamedTemporaryFile(delete=False) as f:
        ...     nbytes = f.write(data)

        Import Ibis

        >>> import ibis
        >>> from ibis import _
        >>> ibis.options.interactive = True
        >>> con = ibis.duckdb.connect()

        Read the raw CSV file

        >>> t = con.read_csv(f.name)
        >>> t
        ┏━━━━━━━━━┳━━━━━━━━━┳━━━━━━━━━━━━━┓
        ┃ lat     ┃ lon     ┃ geom        ┃
        ┡━━━━━━━━━╇━━━━━━━━━╇━━━━━━━━━━━━━┩
        │ float64 │ float64 │ string      │
        ├─────────┼─────────┼─────────────┤
        │     1.0 │     2.0 │ POINT (1 2) │
        │     2.0 │     3.0 │ POINT (2 3) │
        └─────────┴─────────┴─────────────┘

        Load the `spatial` extension and read the CSV file again, using
        specific column types

        >>> con.load_extension("spatial")
        >>> t = con.read_csv(f.name, types={"geom": "geometry"})
        >>> t
        ┏━━━━━━━━━┳━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━┓
        ┃ lat     ┃ lon     ┃ geom                 ┃
        ┡━━━━━━━━━╇━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━┩
        │ float64 │ float64 │ geospatial:geometry  │
        ├─────────┼─────────┼──────────────────────┤
        │     1.0 │     2.0 │ <POINT (1 2)>        │
        │     2.0 │     3.0 │ <POINT (2 3)>        │
        └─────────┴─────────┴──────────────────────┘
        """
        paths = util.normalize_filenames(paths)

        if not table_name:
            table_name = util.gen_name("read_csv")

        # auto_detect and columns collide, so we set auto_detect=True
        # unless COLUMNS has been specified
        if any(source.startswith(("http://", "https://", "s3://")) for source in paths):
            self._load_extensions(["httpfs"])

        kwargs.setdefault("header", True)
        kwargs["auto_detect"] = kwargs.pop("auto_detect", columns is None)
        # TODO: clean this up
        # We want to _usually_ quote arguments but if we quote `columns` it messes
        # up DuckDB's struct parsing.
        options = [C[key].eq(sge.convert(val)) for key, val in kwargs.items()]

        def make_struct_argument(obj: Mapping[str, str | dt.DataType]) -> sge.Struct:
            expressions = []
            geospatial = False
            dialect = self.compiler.dialect
            possible_geospatial_types = (
                sge.DataType.Type.GEOGRAPHY,
                sge.DataType.Type.GEOMETRY,
            )

            for name, typ in obj.items():
                sgtype = sg.parse_one(typ, read=dialect, into=sge.DataType)
                geospatial |= sgtype.this in possible_geospatial_types
                prop = sge.PropertyEQ(
                    this=sge.to_identifier(name),
                    expression=sge.convert(sgtype.sql(dialect)),
                )
                expressions.append(prop)

            if geospatial:
                self._load_extensions(["spatial"])
            return sge.Struct(expressions=expressions)

        if columns is not None:
            options.append(C.columns.eq(make_struct_argument(columns)))

        if types is not None:
            options.append(C.types.eq(make_struct_argument(types)))

        self._create_temp_view(
            table_name,
            sg.select(STAR).from_(self.compiler.f.read_csv(paths, *options)),
        )

        return self.table(table_name)

    def read_geo(
        self, path: str, /, *, table_name: str | None = None, **kwargs: Any
    ) -> ir.Table:
        """Register a geospatial data file as a table in the current database.

        Parameters
        ----------
        path
            The data source(s). Path to a file of geospatial files supported by duckdb.
            See https://duckdb.org/docs/extensions/spatial.html#st_read---read-spatial-data-from-files
        table_name
            An optional name to use for the created table. This defaults to
            a sequentially generated name.
        kwargs
            Additional keyword arguments passed to DuckDB loading function.
            See https://duckdb.org/docs/extensions/spatial.html#st_read---read-spatial-data-from-files
            for more information.

        Returns
        -------
        ir.Table
            The just-registered table.
        """

        if not table_name:
            table_name = util.gen_name("read_geo")

        # load geospatial extension
        self.load_extension("spatial")

        path = util.normalize_filename(path)
        if path.startswith(("http://", "https://", "s3://")):
            self._load_extensions(["httpfs"])

        source_expr = sg.select(STAR).from_(
            self.compiler.f.st_read(
                path,
                *(sg.to_identifier(key).eq(val) for key, val in kwargs.items()),
            )
        )

        view = sge.Create(
            kind="VIEW",
            this=sg.table(table_name, quoted=self.compiler.quoted),
            properties=sge.Properties(expressions=[sge.TemporaryProperty()]),
            expression=source_expr,
        )
        with self._safe_raw_sql(view):
            pass
        return self.table(table_name)

    def read_parquet(
        self,
        paths: str | Path | Iterable[str | Path],
        /,
        *,
        table_name: str | None = None,
        **kwargs: Any,
    ) -> ir.Table:
        """Register a parquet file as a table in the current database.

        Parameters
        ----------
        paths
            The data source(s). May be a path to a file, an iterable of files,
            or directory of parquet files.
        table_name
            An optional name to use for the created table. This defaults to
            a sequentially generated name.
        **kwargs
            Additional keyword arguments passed to DuckDB loading function.
            See https://duckdb.org/docs/data/parquet for more information.

        Returns
        -------
        ir.Table
            The just-registered table.
        """
        paths = util.normalize_filenames(paths)

        if not table_name:
            table_name = util.gen_name("read_parquet")

        if any(path.startswith(("http://", "https://", "s3://")) for path in paths):
            self._load_extensions(["httpfs"])

        options = [
            sg.to_identifier(key).eq(sge.convert(val)) for key, val in kwargs.items()
        ]
        self._create_temp_view(
            table_name,
            sg.select(STAR).from_(self.compiler.f.read_parquet(paths, *options)),
        )
        return self.table(table_name)

    def read_delta(
        self, path: str | Path, /, *, table_name: str | None = None, **kwargs: Any
    ) -> ir.Table:
        """Register a Delta Lake table as a table in the current database.

        Parameters
        ----------
        path
            The data source. Must be a directory containing a Delta Lake table.
        table_name
            An optional name to use for the created table. This defaults to
            a sequentially generated name.
        kwargs
            Additional keyword arguments passed to deltalake.DeltaTable.

        Returns
        -------
        ir.Table
            The just-registered table.
        """
        (path,) = util.normalize_filenames(path)

        extensions = ["delta"]
        if path.startswith(("http://", "https://", "s3://")):
            extensions.append("httpfs")

        if not table_name:
            table_name = util.gen_name("read_delta")

        options = [
            sg.to_identifier(key).eq(sge.convert(val)) for key, val in kwargs.items()
        ]

        self._load_extensions(extensions)

        self._create_temp_view(
            table_name,
            sg.select(STAR).from_(self.compiler.f.delta_scan(path, *options)),
        )
        return self.table(table_name)

    def list_tables(
        self, *, like: str | None = None, database: tuple[str, str] | str | None = None
    ) -> list[str]:
        table_loc = self._to_sqlglot_table(database)

        catalog = table_loc.catalog or self.current_catalog
        database = table_loc.db or self.current_database

        col = "table_name"
        sql = (
            sg.select(col)
            .from_(sg.table("tables", db="information_schema"))
            .distinct()
            .where(
                C.table_catalog.isin(sge.convert(catalog), sge.convert("temp")),
                C.table_schema.eq(sge.convert(database)),
            )
            .sql(self.dialect)
        )
        out = self._fetch_table(sql)
        return self._filter_with_like(out[col].to_pylist(), like)

    def read_postgres(
        self, uri: str, /, *, table_name: str | None = None, database: str = "public"
    ) -> ir.Table:
        """Register a table from a postgres instance into a DuckDB table.

        ::: {.callout-note}
        ## Ibis does not use the word `schema` to refer to database hierarchy.

        A collection of `table` is referred to as a `database`.
        A collection of `database` is referred to as a `catalog`.

        These terms are mapped onto the corresponding features in each
        backend (where available), regardless of whether the backend itself
        uses the same terminology.
        :::

        Parameters
        ----------
        uri
            A postgres URI of the form `postgres://user:password@host:port`
        table_name
            The table to read
        database
            PostgreSQL database (schema) where `table_name` resides

        Returns
        -------
        ir.Table
            The just-registered table.

        """
        if table_name is None:
            raise ValueError(
                "`table_name` is required when registering a postgres table"
            )
        self._load_extensions(["postgres_scanner"])

        self._create_temp_view(
            table_name,
            sg.select(STAR).from_(
                self.compiler.f.postgres_scan_pushdown(uri, database, table_name)
            ),
        )

        return self.table(table_name)

    def read_mysql(
        self,
        uri: str,
        /,
        *,
        catalog: str,
        table_name: str | None = None,
    ) -> ir.Table:
        """Register a table from a MySQL instance into a DuckDB table.

        Parameters
        ----------
        uri
            A mysql URI of the form `mysql://user:password@host:port/database`
        catalog
            User-defined alias given to the MySQL database that is being attached
            to DuckDB
        table_name
            The table to read

        Returns
        -------
        ir.Table
            The just-registered table.
        """

        parsed = urllib.parse.urlparse(uri)

        if table_name is None:
            raise ValueError("`table_name` is required when registering a mysql table")

        self._load_extensions(["mysql"])

        database = parsed.path.strip("/")

        query_con = f"""ATTACH 'host={parsed.hostname} user={parsed.username} password={parsed.password} port={parsed.port} database={database}' AS {catalog} (TYPE mysql)"""

        with self._safe_raw_sql(query_con):
            pass

        return self.table(table_name, database=(catalog, database))

    def read_sqlite(
        self, path: str | Path, /, *, table_name: str | None = None
    ) -> ir.Table:
        """Register a table from a SQLite database into a DuckDB table.

        Parameters
        ----------
        path
            The path to the SQLite database
        table_name
            The table to read

        Returns
        -------
        ir.Table
            The just-registered table.

        Examples
        --------
        >>> from contextlib import closing
        >>> import sqlite3
        >>> import ibis
        >>> ibis.options.interactive = True
        >>> with closing(sqlite3.connect("/tmp/sqlite.db")) as con:
        ...     con.execute("DROP TABLE IF EXISTS t")  # doctest: +ELLIPSIS
        ...     con.execute("CREATE TABLE t (a INT, b TEXT)")  # doctest: +ELLIPSIS
        ...     con.execute(
        ...         "INSERT INTO t VALUES (1, 'a'), (2, 'b'), (3, 'c')"
        ...     )  # doctest: +ELLIPSIS
        ...     con.commit()
        <...>
        >>> con = ibis.connect("duckdb://")
        >>> t = con.read_sqlite("/tmp/sqlite.db", table_name="t")
        >>> t
        ┏━━━━━━━┳━━━━━━━━┓
        ┃ a     ┃ b      ┃
        ┡━━━━━━━╇━━━━━━━━┩
        │ int64 │ string │
        ├───────┼────────┤
        │     1 │ a      │
        │     2 │ b      │
        │     3 │ c      │
        └───────┴────────┘

        """

        if table_name is None:
            raise ValueError("`table_name` is required when registering a sqlite table")
        self._load_extensions(["sqlite"])

        self._create_temp_view(
            table_name,
            sg.select(STAR).from_(
                self.compiler.f.sqlite_scan(
                    sg.to_identifier(str(path), quoted=True), table_name
                )
            ),
        )

        return self.table(table_name)

    @util.experimental
    def read_xlsx(
        self,
        path: str | Path,
        /,
        *,
        table_name: str | None = None,
        sheet: str | None = None,
        range: str | None = None,
        **kwargs,
    ) -> ir.Table:
        """Read an Excel file into a DuckDB table. This requires duckdb>=1.2.0.

        Parameters
        ----------
        path
            The path to the Excel file.
        sheet
            The name of the sheet to read, eg 'Sheet3'.
        table_name
            An optional name to use for the created table. This defaults to
            a sequentially generated name.
        range
            The range of cells to read, eg 'A5:Z'.
        **kwargs
            Additional keyword arguments passed to DuckDB loading function.
            See https://duckdb.org/docs/stable/core_extensions/excel#reading-xlsx-files
            for more information.

        Returns
        -------
        ir.Table
            The just-registered table.

        See Also
        --------
        [DuckDB's `excel` extension docs for reading](https://duckdb.org/docs/stable/extensions/excel.html#reading-xlsx-files)

        Examples
        --------
        >>> import os
        >>> import ibis
        >>> t = ibis.memtable({"a": [1, 2, 3], "b": ["a", "b", "c"]})
        >>> con = ibis.duckdb.connect()
        >>> con.to_xlsx(t, "/tmp/test.xlsx", header=True)
        >>> assert os.path.exists("/tmp/test.xlsx")
        >>> t = con.read_xlsx("/tmp/test.xlsx")
        >>> t.columns
        ('a', 'b')
        """
        if not table_name:
            table_name = util.gen_name("read_xlsx")

        if sheet:
            kwargs["sheet"] = sheet

        if range:
            kwargs["range"] = range

        options = [
            sg.to_identifier(key).eq(sge.convert(val)) for key, val in kwargs.items()
        ]

        self.load_extension("excel")
        self._create_temp_view(
            table_name,
            sg.select(STAR).from_(self.compiler.f.read_xlsx(str(path), *options)),
        )
        return self.table(table_name)

    def to_xlsx(
        self,
        expr: ir.Table,
        /,
        path: str | Path,
        *,
        sheet: str = "Sheet1",
        header: bool = False,
        params: Mapping[ir.Scalar, Any] | None = None,
        **kwargs: Any,
    ):
        """Write a table to an Excel file.

        Parameters
        ----------
        expr
            Ibis table expression to write to an excel file.
        path
            Excel output path.
        sheet
            The name of the sheet to write to, eg 'Sheet3'.
        header
            Whether to include the column names as the first row.
        params
            Additional Ibis expression parameters to pass to the backend's
            write function.
        kwargs
            Additional arguments passed to the backend's write function.

        Notes
        -----
        Requires DuckDB >= 1.2.0.

        See Also
        --------
        [DuckDB's `excel` extension docs for writing](https://duckdb.org/docs/stable/extensions/excel.html#writing-xlsx-files)

        Examples
        --------
        >>> import os
        >>> import ibis
        >>> t = ibis.memtable({"a": [1, 2, 3], "b": ["a", "b", "c"]})
        >>> con = ibis.duckdb.connect()
        >>> con.to_xlsx(t, "/tmp/test.xlsx")
        >>> os.path.exists("/tmp/test.xlsx")
        True
        """
        self._run_pre_execute_hooks(expr)
        query = self.compile(expr, params=params)
        kwargs["sheet"] = sheet
        kwargs["header"] = header
        args = ["FORMAT 'xlsx'"]
        args.extend(f"{k.upper()} {v!r}" for k, v in kwargs.items())
        copy_cmd = f"COPY ({query}) TO {str(path)!r} ({', '.join(args)})"
        self.load_extension("excel")
        self.raw_sql(copy_cmd).fetchall()

    def attach(
        self, path: str | Path, name: str | None = None, read_only: bool = False
    ) -> None:
        """Attach another DuckDB database to the current DuckDB session.

        Parameters
        ----------
        path
            Path to the database to attach.
        name
            Name to attach the database as. Defaults to the basename of `path`.
        read_only
            Whether to attach the database as read-only.

        """
        code = f"ATTACH '{path}'"

        if name is not None:
            name = sg.to_identifier(name).sql(self.name)
            code += f" AS {name}"

        if read_only:
            code += " (READ_ONLY)"

        self.raw_sql(code).fetchall()

    def detach(self, name: str) -> None:
        """Detach a database from the current DuckDB session.

        Parameters
        ----------
        name
            The name of the database to detach.

        """
        name = sg.to_identifier(name).sql(self.name)
        self.raw_sql(f"DETACH {name}").fetchall()

    def attach_sqlite(
        self, path: str | Path, overwrite: bool = False, all_varchar: bool = False
    ) -> None:
        """Attach a SQLite database to the current DuckDB session.

        Parameters
        ----------
        path
            The path to the SQLite database.
        overwrite
            Allow overwriting any tables or views that already exist in your current
            session with the contents of the SQLite database.
        all_varchar
            Set all SQLite columns to type `VARCHAR` to avoid type errors on ingestion.

        Examples
        --------
        >>> from contextlib import closing
        >>> import sqlite3
        >>> import ibis
        >>> with closing(sqlite3.connect("/tmp/attach_sqlite.db")) as con:
        ...     con.execute("DROP TABLE IF EXISTS t")  # doctest: +ELLIPSIS
        ...     con.execute("CREATE TABLE t (a INT, b TEXT)")  # doctest: +ELLIPSIS
        ...     con.execute(
        ...         "INSERT INTO t VALUES (1, 'a'), (2, 'b'), (3, 'c')"
        ...     )  # doctest: +ELLIPSIS
        <...>
        >>> con = ibis.connect("duckdb://")
        >>> con.list_tables()
        []
        >>> con.attach_sqlite("/tmp/attach_sqlite.db")
        >>> con.list_tables()
        ['t']

        """
        self.load_extension("sqlite")
        with self._safe_raw_sql(f"SET GLOBAL sqlite_all_varchar={all_varchar}") as cur:
            cur.execute(
                f"CALL sqlite_attach('{path}', overwrite={overwrite})"
            ).fetchall()

    def register_filesystem(self, filesystem: AbstractFileSystem):
        """Register an `fsspec` filesystem object with DuckDB.

        This allow a user to read from any `fsspec` compatible filesystem using
        `read_csv`, `read_parquet`, `read_json`, etc.


        ::: {.callout-note}
        Creating an `fsspec` filesystem requires that the corresponding
        backend-specific `fsspec` helper library is installed.

        e.g. to connect to Google Cloud Storage, `gcsfs` must be installed.
        :::

        Parameters
        ----------
        filesystem
            The fsspec filesystem object to register with DuckDB.
            See https://duckdb.org/docs/guides/python/filesystems for details.

        Examples
        --------
        >>> import ibis
        >>> import fsspec
        >>> ibis.options.interactive = True
        >>> gcs = fsspec.filesystem("gcs")
        >>> con = ibis.duckdb.connect()
        >>> con.register_filesystem(gcs)
        >>> t = con.read_csv(
        ...     "gcs://ibis-examples/data/band_members.csv.gz",
        ...     table_name="band_members",
        ... )
        >>> t
        ┏━━━━━━━━┳━━━━━━━━━┓
        ┃ name   ┃ band    ┃
        ┡━━━━━━━━╇━━━━━━━━━┩
        │ string │ string  │
        ├────────┼─────────┤
        │ Mick   │ Stones  │
        │ John   │ Beatles │
        │ Paul   │ Beatles │
        └────────┴─────────┘
        """
        self.con.register_filesystem(filesystem)

    def _run_pre_execute_hooks(self, expr: ir.Expr) -> None:
        # registering UDFs and memtables, and the query that follows
        self._queries_run += 1

        # Warn for any tables depending on RecordBatchReaders that have already
        # started being consumed.
        for t in expr.op().find(ops.PhysicalTable):
            started = self._record_batch_readers_consumed.get(t.name)
            if started is True:
                warnings.warn(
                    f"Table {t.name!r} is backed by a `pyarrow.RecordBatchReader` "
                    "that has already been partially consumed. This may lead to "
                    "unexpected results. Either recreate the table from a new "
                    "`pyarrow.RecordBatchReader`, or use `Table.cache()`/"
                    "`con.create_table()` to consume and store the results in "
                    "the backend to reuse later."
                )
            elif started is False:
                self._record_batch_readers_consumed[t.name] = True

        if expr.op().find((ops.GeoSpatialUnOp, ops.GeoSpatialBinOp)):
            self.load_extension("spatial")

        super()._run_pre_execute_hooks(expr)

    def _to_duckdb_relation(
        self,
        expr: ir.Expr,
        *,
        params: Mapping[ir.Scalar, Any] | None = None,
        limit: int | str | None = None,
        **kwargs: Any,
    ) -> duckdb.DuckDBPyRelation:
        """Preprocess the expr, and return a `duckdb.DuckDBPyRelation` object.

        When retrieving in-memory results, it's faster to use `duckdb_con.sql`
        than `duckdb_con.execute`, as the query planner can take advantage of
        knowing the output type. Since the relation objects aren't compatible
        with the dbapi, we choose to only use them in select internal methods
        where performance might matter, and use the standard
        `duckdb_con.execute` everywhere else.
        """
        self._run_pre_execute_hooks(expr)
        table_expr = expr.as_table()
        sql = self.compile(table_expr, limit=limit, params=params, **kwargs)
        if table_expr.schema().geospatial:
            self._load_extensions(["spatial"])
        return self.con.sql(sql)

    def to_pyarrow_batches(
        self,
        expr: ir.Expr,
        /,
        *,
        params: Mapping[ir.Scalar, Any] | None = None,
        limit: int | str | None = None,
        chunk_size: int = 1_000_000,
        **_: Any,
    ) -> pa.ipc.RecordBatchReader:
        """Return a stream of record batches.

        The returned `RecordBatchReader` contains a cursor with an unbounded lifetime.

        For analytics use cases this is usually nothing to fret about. In some cases you
        may need to explicit release the cursor.

        Batches have the types that `to_pyarrow` returns, except for columns
        holding an interval, a union, or a decimal with more decimal places than
        the type of `expr`, as for some decimal products. Those keep DuckDB's
        type. `reader.schema` reports the types of the batches.

        Before DuckDB 2.0, running another query on the connection cuts off a
        partly read result, so reading on raises an error. Queries run directly
        on `con.con` are not noticed.

        Parameters
        ----------
        expr
            Ibis expression
        params
            Bound parameters
        limit
            Limit the result to this number of rows
        chunk_size
            The number of rows to fetch per batch
        """
        import pyarrow as pa
        import pyarrow_hotfix  # noqa: F401

        from ibis.backends.duckdb.converter import DuckDBPyArrowData

        table_expr = expr.as_table()
        kept_types, batches = self._to_duckdb_batches(
            table_expr, params=params, limit=limit, chunk_size=chunk_size
        )

        ibis_schema = table_expr.schema()
        schema = pa.schema(
            [
                field if kept is None else field.with_type(kept)
                for field, kept in zip(ibis_schema.to_pyarrow(), kept_types)
            ]
        )

        def cast_batches():
            # DuckDB's Arrow types don't always match the ibis schema, e.g. an
            # integer sum is a HUGEINT. `from_batches` doesn't check the batches
            # it is given, and consumers of the Arrow C stream interface read
            # them according to the reader's schema.
            for batch in batches:
                arrays = [
                    column
                    if kept is not None
                    else DuckDBPyArrowData.convert_column(column, dtype)
                    for column, dtype, kept in zip(
                        batch.columns, ibis_schema.types, kept_types
                    )
                ]
                yield pa.RecordBatch.from_arrays(arrays, schema=schema)

        return pa.ipc.RecordBatchReader.from_batches(schema, cast_batches())

    def _to_duckdb_batches(
        self,
        expr: ir.Table,
        *,
        params: Mapping[ir.Scalar, Any] | None,
        limit: int | str | None,
        chunk_size: int,
    ) -> tuple[list[pa.DataType | None], Iterator[pa.RecordBatch]]:
        """Execute `expr` and return its record batches in DuckDB's Arrow types.

        Also return, for each column, the type the batches keep, if any.
        """
        self._run_pre_execute_hooks(expr)
        sql = self.compile(expr, limit=limit, params=params)
        relation = self.con.sql(sql)
        kept_types = self._kept_arrow_types(relation.types, expr.schema().to_pyarrow())

        if vparse(self.version) >= vparse("2"):
            # an open result blocks other queries from DuckDB 2.0, so only run
            # this one at the first read
            def batches():
                yield from relation.to_arrow_reader(chunk_size)

            return kept_types, batches()

        result = self.raw_sql(sql)

        def open_reader():
            if vparse(self.version) >= vparse("1.5"):
                # DuckDB 1.5 deprecated `fetch_record_batch`
                return result.to_arrow_reader(chunk_size)
            return result.fetch_record_batch(chunk_size)

        return kept_types, self._read_batches(open_reader)

    def _kept_arrow_types(
        self, types: list, targets: pa.Schema
    ) -> list[pa.DataType | None]:
        """Return the Arrow type of each of `types` that is to be kept, else None.

        The Arrow types come from casting NULL to DuckDB's on another cursor,
        which leaves alone whatever is still being read from this connection.
        """
        kept = [None] * len(types)
        casts = ", ".join(
            f"CAST(NULL AS {typ}) AS c{i}"
            for i, (typ, target) in enumerate(zip(types, targets))
            if _keeps_duckdb_type(typ, target.type)
        )
        if casts:
            cursor = self.con.cursor()
            try:
                table = cursor.sql(f"SELECT {casts}").to_arrow_table()
            finally:
                cursor.close()
            for field in table.schema:
                kept[int(field.name[1:])] = field.type
        return kept

    def _read_batches(
        self, open_reader: Callable[[], pa.RecordBatchReader]
    ) -> Iterator[pa.RecordBatch]:
        """Yield the batches of a result, raising if a later query cut it off.

        Before DuckDB 2.0, running a query on a connection ends a result that is
        still being read, and the rest of it goes missing without an error.
        """
        queries_run = self._queries_run

        def check() -> None:
            if self._queries_run != queries_run:
                raise exc.IbisError(
                    "Cannot finish reading this result: another query has run on "
                    "the connection, which before DuckDB 2.0 discards the rows "
                    "not yet read. Read all batches first, or use `Table.cache()`."
                )

        def batches():
            check()
            reader = open_reader()
            batch = next(reader, None)
            while batch is not None:
                # read ahead, so that queries run while the caller holds the last
                # batch can't be mistaken for ones that cut the result off
                check()
                following = next(reader, None)
                yield batch
                batch = following

        return batches()

    def to_pyarrow(
        self,
        expr: ir.Expr,
        /,
        *,
        params: Mapping[ir.Scalar, Any] | None = None,
        limit: int | str | None = None,
        **kwargs: Any,
    ) -> pa.Table:
        from ibis.backends.duckdb.converter import DuckDBPyArrowData

        table = self._to_duckdb_relation(
            expr, params=params, limit=limit, **kwargs
        ).to_arrow_table()
        return expr.__pyarrow_result__(table, data_mapper=DuckDBPyArrowData)

    def execute(
        self,
        expr: ir.Expr,
        /,
        *,
        params: Mapping[ir.Scalar, Any] | None = None,
        limit: int | str | None = None,
        **kwargs: Any,
    ) -> pd.DataFrame | pd.Series | Any:
        """Execute an expression."""
        import pandas as pd
        import pyarrow.types as pat
        import pyarrow_hotfix  # noqa: F401

        from ibis.backends.duckdb.converter import DuckDBPandasData

        rel = self._to_duckdb_relation(expr, params=params, limit=limit, **kwargs)
        table = rel.to_arrow_table()

        df = pd.DataFrame(
            {
                name: (
                    col.to_pylist()
                    if (
                        pat.is_nested(col.type)
                        or pat.is_dictionary(col.type)
                        or
                        # pyarrow / duckdb type null literals columns as int32?
                        # but calling `to_pylist()` will render it as None
                        col.null_count
                    )
                    else col.to_pandas()
                )
                for name, col in zip(table.column_names, table.columns)
            }
        )
        df = DuckDBPandasData.convert_table(df, expr.as_table().schema())
        return expr.__pandas_result__(df)

    @util.experimental
    def to_torch(
        self,
        expr: ir.Expr,
        /,
        *,
        params: Mapping[ir.Scalar, Any] | None = None,
        limit: int | str | None = None,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        """Execute an expression and return results as a dictionary of torch tensors.

        Parameters
        ----------
        expr
            Ibis expression to execute.
        params
            Parameters to substitute into the expression.
        limit
            An integer to effect a specific row limit. A value of `None` means no limit.
        kwargs
            Keyword arguments passed into the backend's `to_torch` implementation.

        Returns
        -------
        dict[str, torch.Tensor]
            A dictionary of torch tensors, keyed by column name.
        """
        return self._to_duckdb_relation(
            expr, params=params, limit=limit, **kwargs
        ).torch()

    @util.experimental
    def to_parquet(
        self,
        expr: ir.Table,
        /,
        path: str | Path,
        *,
        params: Mapping[ir.Scalar, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Write the results of executing the given expression to a parquet file.

        This method is eager and will execute the associated expression
        immediately.

        Parameters
        ----------
        expr
            The ibis expression to execute and persist to parquet.
        path
            The data source. A string or Path to the parquet file.
        params
            Mapping of scalar parameter expressions to value.
        **kwargs
            DuckDB Parquet writer arguments. See
            https://duckdb.org/docs/data/parquet/overview.html#writing-to-parquet-files
            for details.

        Examples
        --------
        Write out an expression to a single parquet file.

        >>> import ibis
        >>> penguins = ibis.examples.penguins.fetch()
        >>> con = ibis.get_backend(penguins)
        >>> con.to_parquet(penguins, "/tmp/penguins.parquet")

        Write out an expression to a hive-partitioned parquet file.

        >>> import tempfile
        >>> penguins = ibis.examples.penguins.fetch()
        >>> con = ibis.get_backend(penguins)

        Partition on a single column.

        >>> con.to_parquet(penguins, tempfile.mkdtemp(), partition_by="year")

        Partition on multiple columns.

        >>> con.to_parquet(penguins, tempfile.mkdtemp(), partition_by=("year", "island"))
        """
        self._run_pre_execute_hooks(expr)
        query = self.compile(expr, params=params)
        args = ["FORMAT 'parquet'", *(f"{k.upper()} {v!r}" for k, v in kwargs.items())]
        copy_cmd = f"COPY ({query}) TO {str(path)!r} ({', '.join(args)})"
        with self._safe_raw_sql(copy_cmd):
            pass

    @util.experimental
    def to_csv(
        self,
        expr: ir.Table,
        /,
        path: str | Path,
        *,
        params: Mapping[ir.Scalar, Any] | None = None,
        header: bool = True,
        **kwargs: Any,
    ) -> None:
        """Write the results of executing the given expression to a CSV file.

        This method is eager and will execute the associated expression
        immediately.

        Parameters
        ----------
        expr
            The ibis expression to execute and persist to CSV.
        path
            The data source. A string or Path to the CSV file.
        params
            Mapping of scalar parameter expressions to value.
        header
            Whether to write the column names as the first line of the CSV file.
        kwargs
            DuckDB CSV writer arguments. https://duckdb.org/docs/data/csv/overview.html#parameters
        """
        self._run_pre_execute_hooks(expr)
        query = self.compile(expr, params=params)
        args = [
            "FORMAT 'csv'",
            f"HEADER {int(header)}",
            *(f"{k.upper()} {v!r}" for k, v in kwargs.items()),
        ]
        copy_cmd = f"COPY ({query}) TO {str(path)!r} ({', '.join(args)})"
        with self._safe_raw_sql(copy_cmd):
            pass

    @util.experimental
    def to_geo(
        self,
        expr: ir.Table,
        /,
        path: str | Path,
        *,
        format: str,
        layer_creation_options: Mapping[str, Any] | None = None,
        params: Mapping[ir.Scalar, Any] | None = None,
        limit: int | str | None = None,
        **kwargs: Any,
    ) -> None:
        """Write the results of executing `expr` to a geospatial output.

        Parameters
        ----------
        expr
            Ibis expression to execute and persist to geospatial output.
        path
            A string or Path to the desired output file location.
        format
            The format of the geospatial output. One of GDAL's supported vector formats.
            The list of vector formats is located here: https://gdal.org/en/latest/drivers/vector/index.html
        layer_creation_options
            A mapping of layer creation options.
        params
            Mapping of scalar parameter expressions to value.
        limit
            An integer to effect a specific row limit. A value of `None` means no limit.
        kwargs
            Additional keyword arguments passed to the DuckDB `COPY` command.

        Examples
        --------
        >>> import os
        >>> import tempfile
        >>> import ibis
        >>> ibis.options.interactive = True
        >>> from ibis import _

        Load some geospatial data

        >>> con = ibis.duckdb.connect()
        >>> zones = ibis.examples.zones.fetch(backend=con)
        >>> zones[["zone", "geom"]].head()
        ┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
        ┃ zone                                  ┃ geom                                 ┃
        ┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┩
        │ string                                │ geospatial:geometry                  │
        ├───────────────────────────────────────┼──────────────────────────────────────┤
        │                                       │ <POLYGON ((933100.918 192536.086,    │
        │ Newark Airport                        │ 933091.011 192572.175, 933088.585    │
        │                                       │ 192604.9...>                         │
        │                                       │ <MULTIPOLYGON (((1033269.244         │
        │ Jamaica Bay                           │ 172126.008, 1033439.643 170883.946,  │
        │                                       │ 1033473.265...>                      │
        │                                       │ <POLYGON ((1026308.77 256767.698,    │
        │ Allerton/Pelham Gardens               │ 1026495.593 256638.616, 1026567.23   │
        │                                       │ 256589....>                          │
        │                                       │ <POLYGON ((992073.467 203714.076,    │
        │ Alphabet City                         │ 992068.667 203711.502, 992061.716    │
        │                                       │ 203711.7...>                         │
        │                                       │ <POLYGON ((935843.31 144283.336,     │
        │ Arden Heights                         │ 936046.565 144173.418, 936387.922    │
        │                                       │ 143967.75...>                        │
        └───────────────────────────────────────┴──────────────────────────────────────┘

        Write to a GeoJSON file

        >>> with tempfile.TemporaryDirectory() as tmpdir:
        ...     con.to_geo(
        ...         zones,
        ...         path=os.path.join(tmpdir, "zones.geojson"),
        ...         format="geojson",
        ...     )

        Write to a Shapefile

        >>> with tempfile.TemporaryDirectory() as tmpdir:
        ...     con.to_geo(
        ...         zones,
        ...         path=os.path.join(tmpdir, "zones.shp"),
        ...         format="ESRI Shapefile",
        ...     )
        """
        self._run_pre_execute_hooks(expr)
        query = self.compile(expr, params=params, limit=limit)

        args = ["FORMAT GDAL", f"DRIVER '{format}'"]

        if layer_creation_options := " ".join(
            f"{k.upper()}={v}" for k, v in (layer_creation_options or {}).items()
        ):
            args.append(f"LAYER_CREATION_OPTIONS '{layer_creation_options}'")

        args.extend(f"{k.upper()} {v!r}" for k, v in (kwargs or {}).items())

        copy_cmd = f"COPY ({query}) TO {str(path)!r} ({', '.join(args)})"

        with self._safe_raw_sql(copy_cmd):
            pass

    @util.experimental
    def to_json(
        self,
        expr: ir.Table,
        /,
        path: str | Path,
        *,
        compression: Literal["auto", "none", "gzip", "zstd"] = "auto",
        dateformat: str | None = None,
        timestampformat: str | None = None,
    ) -> None:
        """Write the results of `expr` to a json file of [{column -> value}, ...] objects.

        This method is eager and will execute the associated expression
        immediately.
        See https://duckdb.org/docs/sql/statements/copy.html#json-options
        for more info.

        Parameters
        ----------
        expr
            The ibis expression to execute and persist to Delta Lake table.
        path
            URLs such as S3 buckets are supported.
        compression
            Compression codec to use. One of "auto", "none", "gzip", "zstd".
        dateformat
            Date format string.
        timestampformat
            Timestamp format string.
        """
        opts = [f"COMPRESSION '{compression.upper()}'"]
        if dateformat:
            opts.append(f"DATEFORMAT '{dateformat}'")
        if timestampformat:
            opts.append(f"TIMESTAMPFORMAT '{timestampformat}'")

        options = f"FORMAT JSON, ARRAY TRUE, {', '.join(opts)}"

        self.raw_sql(f"COPY ({self.compile(expr)}) TO '{path!s}' ({options})")

    def _get_schema_using_query(self, query: str) -> sch.Schema:
        rows = self._fetch_table(f"DESCRIBE {query}").to_pydict()
        type_mapper = self.compiler.type_mapper
        return sch.Schema(
            {
                name: type_mapper.from_string(typ, nullable=null == "YES")
                for name, typ, null in zip(
                    rows["column_name"], rows["column_type"], rows["null"]
                )
            }
        )

    def _register_in_memory_table(self, op: ops.InMemoryTable) -> None:
        data = op.data
        schema = op.schema

        try:
            obj = data.to_pyarrow_dataset(schema)
        except AttributeError:
            obj = data.to_pyarrow(schema)

        self.con.register(op.name, obj)

    def _register_udfs(self, expr: ir.Expr) -> None:
        con = self.con

        for udf_node in expr.op().find(ops.ScalarUDF):
            register_func = getattr(
                self, f"_register_{udf_node.__input_type__.name.lower()}_udf"
            )
            with contextlib.suppress(duckdb.InvalidInputException):
                con.remove_function(udf_node.__class__.__name__)

            registration_func = register_func(udf_node)
            if registration_func is not None:
                registration_func(con)

    def _register_udf(self, udf_node: ops.ScalarUDF):
        type_mapper = self.compiler.type_mapper
        input_types = [
            type_mapper.to_string(param.annotation.pattern.dtype)
            for param in udf_node.__signature__.parameters.values()
        ]

        def register_udf(con):
            return con.create_function(
                name=type(udf_node).__name__,
                function=udf_node.__func__,
                parameters=input_types,
                return_type=type_mapper.to_string(udf_node.dtype),
                type=_UDF_INPUT_TYPE_MAPPING[udf_node.__input_type__],
                **udf_node.__config__,
            )

        return register_udf

    _register_python_udf = _register_udf
    _register_pyarrow_udf = _register_udf

    def _get_temp_view_definition(self, name: str, definition: str) -> str:
        return sge.Create(
            this=sg.to_identifier(name, quoted=self.compiler.quoted),
            kind="VIEW",
            expression=definition,
            replace=True,
            properties=sge.Properties(expressions=[sge.TemporaryProperty()]),
        )

    def _create_temp_view(self, table_name, source):
        with self._safe_raw_sql(self._get_temp_view_definition(table_name, source)):
            pass

"""Some common rewrite functions to be shared between backends."""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING, Optional

import toolz
from typing_extensions import Self

import ibis.expr.operations as ops
from ibis.common.collections import FrozenDict  # noqa: TC001
from ibis.common.deferred import Item, _, deferred, var
from ibis.common.exceptions import ExpressionError, IbisInputError
from ibis.common.graph import Node as Traversable
from ibis.common.graph import traverse
from ibis.common.grounds import Annotable
from ibis.common.patterns import Check, pattern, replace
from ibis.common.typing import VarTuple  # noqa: TC001
from ibis.util import Namespace, promote_list

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping

    import ibis.expr.types as ir
    from ibis.expr.builders import WindowBuilder

p = Namespace(pattern, module=ops)
d = Namespace(deferred, module=ops)


x = var("x")
y = var("y")
name = var("name")


class DerefMap(Annotable, Traversable):
    """Trace and replace fields from earlier relations in the hierarchy.

    In order to provide a nice user experience, we need to allow expressions
    from earlier relations in the hierarchy. Consider the following example:

    t = ibis.table([('a', 'int64'), ('b', 'string')], name='t')
    t1 = t.select([t.a, t.b])
    t2 = t1.filter(t.a > 0)  # note that not t1.a is referenced here
    t3 = t2.select(t.a)  # note that not t2.a is referenced here

    However the relational operations in the IR are strictly enforcing that
    the expressions are referencing the immediate parent only. So we need to
    track fields upwards the hierarchy to replace `t.a` with `t1.a` and `t2.a`
    in the example above. This is called dereferencing.

    Whether we can treat or not a field of a relation semantically equivalent
    with a field of an earlier relation in the hierarchy depends on the
    `.values` mapping of the relation. Leaf relations, like `t` in the example
    above, have an empty `.values` mapping, so we cannot dereference fields
    from them. On the other hand a projection, like `t1` in the example above,
    has a `.values` mapping like `{'a': t.a, 'b': t.b}`, so we can deduce that
    `t1.a` is semantically equivalent with `t.a` and so on.
    """

    """The relations we want the values to point to."""
    rels: frozenset[ops.Relation]

    """Extra substitutions to be added to the dereference map. Stored on the
    instance to facilitate lazy dereferencing."""
    extra: Optional[FrozenDict[ops.Node, ops.Node]]

    """Substitution mapping from values of earlier relations to the fields of `rels`."""
    subs: Optional[FrozenDict[ops.Value, ops.Field]] = None

    """Ambiguous field references."""
    ambigs: Optional[FrozenDict[ops.Value, VarTuple[ops.Value]]] = None

    @classmethod
    def from_targets(
        cls, rels, extra: Mapping[ops.Node, ops.Node] | None = None
    ) -> Self:
        """Create a dereference map from a list of target relations.

        Usually a single relation is passed except for joins where multiple
        relations are involved.

        Parameters
        ----------
        rels
            The target relations to dereference to.
        extra
            Extra substitutions to be added to the dereference map.

        Returns
        -------
        DerefMap
        """
        return cls(rels=frozenset(promote_list(rels)), extra=extra)

    @classmethod
    def backtrack(cls, value) -> Iterator[tuple[ops.Field, int]]:
        """Backtrack the field in the relation hierarchy.

        The field is traced back until no modification is made, so only follow
        ops.Field nodes not arbitrary values.

        Parameters
        ----------
        value : ops.Value
            The value to backtrack.

        Yields
        ------
        tuple[ops.Field, int]
            The value node and the distance from the original value.
        """
        distance = 0
        # track down the field in the hierarchy until no modification
        # is made so only follow ops.Field nodes not arbitrary values;
        while isinstance(value, ops.Field):
            yield value, distance
            value = value.rel.values.get(value.name)
            distance += 1
        if (
            value is not None
            and value.relations
            and not value.find(ops.Impure, filter=ops.Value)
        ):
            yield value, distance

    def _fill_substitution_mappings(self) -> None:
        if self.subs is not None and self.ambigs is not None:
            return

        mapping = defaultdict(dict)

        for rel in self.rels:
            for field in rel.fields.values():
                for val, distance in self.__class__.backtrack(field):
                    mapping[val][field] = distance

        subs, ambigs = {}, {}
        for from_, to in mapping.items():
            mindist = min(to.values())
            minkeys = [k for k, v in to.items() if v == mindist]
            # if all the closest fields are from the same relation, then we
            # can safely substitute them and we pick the first one arbitrarily
            if all(minkeys[0].relations == k.relations for k in minkeys):
                subs[from_] = minkeys[0]
            else:
                ambigs[from_] = minkeys

        if extra := self.extra:
            subs.update(extra)

        self.subs = subs
        self.ambigs = ambigs

    def dereference(self, *values: ir.Value) -> Iterator[ops.Value]:
        """Dereference values to target relations.

        Also check for ambiguous field references. If a field reference is found
        which is marked as ambiguous, then raise an error.

        Parameters
        ----------
        values
            Expression values to dereference.

        Returns
        -------
        tuple[ops.Value]
            The dereferenced values.
        """
        for v in values:
            if (rels := v.relations) and rels != self.rels:
                # called on every iteration but only does work once per
                # instance
                self._fill_substitution_mappings()

                if ambigs := v.find(self.ambigs.__contains__, filter=ops.Value):
                    raise IbisInputError(
                        f"Ambiguous field reference {ambigs!r} in expression {v!r}"
                    )
                yield v.replace(self.subs, filter=ops.Value)
            else:
                yield v


def flatten_predicates(node):
    """Yield the expressions corresponding to the `And` nodes of a predicate.

    Examples
    --------
    >>> import ibis
    >>> t = ibis.table([("a", "int64"), ("b", "string")], name="t")
    >>> filt = (t.a == 1) & (t.b == "foo")
    >>> predicates = flatten_predicates(filt.op())
    >>> len(predicates)
    2
    >>> predicates[0].to_expr().name("left")
    r0 := UnboundTable: t
      a int64
      b string
    left: r0.a == 1
    >>> predicates[1].to_expr().name("right")
    r0 := UnboundTable: t
      a int64
      b string
    right: r0.b == 'foo'

    """

    def predicate(node):
        if isinstance(node, ops.And):
            # proceed and don't yield the node
            return True, None
        else:
            # halt and yield the node
            return False, node

    return list(traverse(predicate, node))


@replace(p.Field(p.JoinChain))
def peel_join_field(_):
    return _.rel.values[_.name]


@replace(p.ScalarParameter)
def replace_parameter(_, params, **kwargs):
    """Replace scalar parameters with their values."""
    return ops.Literal(value=params[_], dtype=_.dtype)


@replace(p.StringSlice)
def lower_stringslice(_, **kwargs):
    """Rewrite StringSlice in terms of Substring."""
    if _.end is None:
        return ops.Substring(_.arg, start=_.start)
    if _.start is None:
        return ops.Substring(_.arg, start=0, length=_.end)
    if (
        isinstance(_.start, ops.Literal)
        and isinstance(_.start.value, int)
        and isinstance(_.end, ops.Literal)
        and isinstance(_.end.value, int)
    ):
        # optimization for constant values
        length = _.end.value - _.start.value
    else:
        length = ops.Subtract(_.end, _.start)
    return ops.Substring(_.arg, start=_.start, length=length)


@replace(p.Analytic)
def wrap_analytic(_, **__):
    # Wrap analytic functions in a window function
    return ops.WindowFunction(_)


@replace(p.Reduction)
def project_wrap_reduction(_, rel):
    # Query all the tables that the reduction depends on
    if _.relations == {rel}:
        # The reduction is fully originating from the `rel`, so turn
        # it into a window function of `rel`
        return ops.WindowFunction(_, order_by=getattr(_, "order_by", ()))
    else:
        # 1. The reduction doesn't depend on any table, constructed from
        #    scalar values, so turn it into a scalar subquery.
        # 2. The reduction is originating from `rel` and other tables,
        #    so this is a correlated scalar subquery.
        # 3. The reduction is originating entirely from other tables,
        #    so this is an uncorrelated scalar subquery.
        return ops.ScalarSubquery(_.to_expr().as_table())


def rewrite_project_input(value, relation):
    # we need to detect reductions which are either turned into window functions
    # or scalar subqueries depending on whether they are originating from the
    # relation
    return value.replace(
        wrap_analytic | project_wrap_reduction,
        filter=p.Value & ~p.WindowFunction,
        context={"rel": relation},
    )


ReductionLike = p.Reduction | p.Field(p.Aggregate(groups={}))


@replace(ReductionLike)
def filter_wrap_reduction(_):
    # Wrap reductions or fields referencing an aggregation without a group by -
    # which are scalar fields - in a scalar subquery. In the latter case we
    # use the reduction value from the aggregation.
    if isinstance(_, ops.Field):
        value = _.rel.values[_.name]
    else:
        value = _
    return ops.ScalarSubquery(value.to_expr().as_table())


def rewrite_filter_input(value):
    return value.replace(
        wrap_analytic | filter_wrap_reduction, filter=p.Value & ~p.WindowFunction
    )


def dedupe_sort_keys(keys: Iterable[ops.SortKey]) -> tuple[ops.SortKey, ...]:
    """Keep one sort key per expression.

    Each expression keeps its first position, and its last direction and null
    ordering.
    """
    return tuple({key.arg: key for key in keys}.values())


def hoist_order_by(
    reduction: ops.Orderable, window: WindowBuilder
) -> tuple[ops.SortKey, ...]:
    """Combine the ordering of a reduction with the ordering of its window.

    The keys of the reduction are more specific, so they come first. The keys of
    the window break ties.
    """
    outer = dedupe_sort_keys(window.orderings)
    inner = dedupe_sort_keys(reduction.order_by)
    inner_args = {key.arg for key in inner}
    merged = inner + tuple(key for key in outer if key.arg not in inner_args)

    # The ordering of a window also determines which rows are in a bounded
    # frame, so there the reduction can't be allowed to change it.
    is_bounded = window.start is not None or window.end is not None
    if is_bounded and outer and merged != outer:
        raise ExpressionError(
            f"`{reduction.__class__.__name__}` has an `order_by` that conflicts with "
            "the `order_by` of its window, which is ambiguous when the window frame "
            "is bounded. Specify `order_by` in only one of the two places."
        )
    return merged


@replace(p.Analytic | p.Reduction)
def window_wrap_reduction(_: ops.Analytic | ops.Reduction, window: WindowBuilder):
    # Wrap analytic and reduction functions in a window function. Used in the
    # value.over() API.
    if isinstance(_, ops.Orderable):
        order_by = hoist_order_by(_, window)
        _ = _.copy(order_by=())
    else:
        order_by = dedupe_sort_keys(window.orderings)
    return ops.WindowFunction(
        _,
        how=window.how,
        start=window.start,
        end=window.end,
        group_by=tuple(toolz.unique(window.groupings)),
        order_by=order_by,
    )


@replace(p.WindowFunction)
def window_merge_frames(_: ops.WindowFunction, window: WindowBuilder):
    # Merge window frames, used in the value.over() and groupby.select() APIs.
    if _.how != window.how:
        raise ExpressionError(
            f"Unable to merge {_.how} window with {window.how} window"
        )
    elif _.start and window.start and _.start != window.start:
        raise ExpressionError(
            "Unable to merge windows with conflicting `start` boundary"
        )
    elif _.end and window.end and _.end != window.end:
        raise ExpressionError("Unable to merge windows with conflicting `end` boundary")

    start = _.start or window.start
    end = _.end or window.end
    group_by = tuple(toolz.unique(_.group_by + window.groupings))

    order_by = dedupe_sort_keys(window.orderings + _.order_by)
    return _.copy(start=start, end=end, group_by=group_by, order_by=order_by)


def rewrite_window_input(node: ops.Node, window: WindowBuilder):
    context = {"window": window}
    # merge the requested window frame into any existing window functions. This
    # must come before the wrapping below, so that the newly created window
    # functions aren't merged with the window they were created from
    node = node.replace(window_merge_frames, filter=p.Value, context=context)
    # wrap any remaining reductions or analytic functions in a window function
    return node.replace(
        window_wrap_reduction,
        filter=p.Value & ~p.WindowFunction,
        context=context,
    )


# TODO(kszucs): schema comparison should be updated to not distinguish between
# different column order
@replace(p.Project(y @ p.Relation) & Check(_.schema == y.schema))
def complete_reprojection(_, y):
    # TODO(kszucs): this could be moved to the pattern itself but not sure how
    # to express it, especially in a shorter way then the following check
    for name in _.schema:
        if _.values[name] != ops.Field(y, name):
            return _
    return y


@replace(p.Project(y @ p.Project))
def subsequent_projects(_, y):
    rule = p.Field(y, name) >> Item(y.values, name)
    values = {k: v.replace(rule, filter=ops.Value) for k, v in _.values.items()}
    return ops.Project(y.parent, values)


@replace(p.Filter(y @ p.Filter))
def subsequent_filters(_, y):
    rule = p.Field(y, name) >> d.Field(y.parent, name)
    preds = tuple(v.replace(rule, filter=ops.Value) for v in _.predicates)
    return ops.Filter(y.parent, y.predicates + preds)


@replace(p.Filter(y @ p.Project))
def reorder_filter_project(_, y):
    rule = p.Field(y, name) >> Item(y.values, name)
    preds = tuple(v.replace(rule, filter=ops.Value) for v in _.predicates)

    inner = ops.Filter(y.parent, preds)
    rule = p.Field(y.parent, name) >> d.Field(inner, name)
    projs = {k: v.replace(rule, filter=ops.Value) for k, v in y.values.items()}

    return ops.Project(inner, projs)


def simplify(node):
    # TODO(kszucs): add a utility to the graph module to do rewrites in multiple
    # passes after each other
    node = node.replace(reorder_filter_project)
    node = node.replace(reorder_filter_project)
    node = node.replace(subsequent_projects | subsequent_filters)
    node = node.replace(complete_reprojection)
    return node

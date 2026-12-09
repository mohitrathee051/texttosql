"""Spider difficulty ("hardness") of a SQL query: easy / medium / hard / extra.

Re-implements the counting rules of the official Spider evaluation script
(taoyds/spider, evaluation.py: eval_hardness) on a sqlglot parse tree, so scores can be
broken down the same way published Spider results are. Only the top-level query is
scored, as in the official script. Three counts drive the label:

    component1: WHERE, GROUP BY, ORDER BY, LIMIT, each JOIN, each OR, each LIKE
    component2: nested queries in WHERE/HAVING, plus a UNION / INTERSECT / EXCEPT
    others:     >1 aggregate, >1 selected column, >1 WHERE condition, >1 GROUP BY column

Our parser is sqlglot, not Spider's own, so a few edge cases may be labeled differently.
On Spider dev the distribution is checked against the official counts in tests.
"""

from __future__ import annotations

import sqlglot
from sqlglot import exp

LEVELS = ("easy", "medium", "hard", "extra")
_NESTED_QUERY = (exp.Select, exp.Subquery, exp.SetOperation)


def _shallow(node: exp.Expression | None) -> tuple[list[exp.Expression], int]:
    """All nodes under `node` without entering nested queries, plus how many nested queries were skipped."""
    if node is None:
        return [], 0
    nodes, nested, stack = [], 0, [node]
    while stack:
        n = stack.pop()
        nodes.append(n)
        for child in n.iter_expressions():
            if isinstance(child, _NESTED_QUERY):
                nested += 1
            else:
                stack.append(child)
    return nodes, nested


def _unparen(node: exp.Expression | None) -> exp.Expression | None:
    while isinstance(node, exp.Paren):
        node = node.this
    return node


def counts(sql: str) -> tuple[int, int, int] | None:
    """(component1, component2, others) for a query, or None if it can't be parsed."""
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except Exception:
        return None

    comp2 = 0
    main = _unparen(tree)
    if isinstance(main, exp.SetOperation):
        comp2 += 1  # the official parser keeps the left query and counts the set operation once
        while isinstance(main, (exp.SetOperation, exp.Subquery, exp.Paren)):
            main = main.left if isinstance(main, exp.SetOperation) else main.this
    if not isinstance(main, exp.Select):
        return None

    where, having = main.args.get("where"), main.args.get("having")
    group, order = main.args.get("group"), main.args.get("order")
    limit, joins = main.args.get("limit"), main.args.get("joins") or []

    where_nodes, where_nested = _shallow(where.this if where else None)
    having_nodes, having_nested = _shallow(having.this if having else None)
    cond_nodes = where_nodes + having_nodes

    comp1 = sum(x is not None for x in (where, group, order, limit)) + len(joins)
    comp1 += sum(isinstance(n, exp.Or) for n in cond_nodes)
    comp1 += sum(isinstance(n, (exp.Like, exp.ILike)) for n in cond_nodes)
    comp2 += where_nested + having_nested

    # The official count_agg() has two quirks we reproduce on purpose: for WHERE/HAVING it
    # counts conditions with NOT (NOT IN, NOT LIKE, ...) rather than aggregates, so a
    # HAVING count(*) is not counted; for SELECT / GROUP BY / ORDER BY it counts items
    # whose outermost function is an aggregate.
    def top_agg(e: exp.Expression, both_sides: bool = False) -> int:
        e = _unparen(e.unalias() if isinstance(e, exp.Alias) else e)
        if isinstance(e, exp.Ordered):
            e = _unparen(e.this)
        if isinstance(e, exp.AggFunc):
            return 1
        if both_sides and isinstance(e, exp.Binary):  # ORDER BY max(a) - min(a): both sides count
            return sum(isinstance(_unparen(s), exp.AggFunc) for s in (e.left, e.right))
        return 0

    n_agg = sum(top_agg(e) for e in main.expressions)
    n_agg += sum(top_agg(e) for e in (group.expressions if group else []))
    n_agg += sum(top_agg(e, both_sides=True) for e in (order.expressions if order else []))
    n_agg += sum(isinstance(n, exp.Not) for n in cond_nodes)

    others = 0
    others += n_agg > 1
    others += len(main.expressions) > 1
    others += where is not None and isinstance(_unparen(where.this), (exp.And, exp.Or))
    others += group is not None and len(group.expressions) > 1
    return comp1, comp2, int(others)


def hardness(sql: str) -> str:
    """Spider difficulty of `sql`: 'easy', 'medium', 'hard', 'extra', or 'unknown' if unparsable."""
    c = counts(sql)
    if c is None:
        return "unknown"
    comp1, comp2, others = c
    if comp1 <= 1 and others == 0 and comp2 == 0:
        return "easy"
    if (others <= 2 and comp1 <= 1 and comp2 == 0) or (comp1 <= 2 and others < 2 and comp2 == 0):
        return "medium"
    if (
        (others > 2 and comp1 <= 2 and comp2 == 0)
        or (2 < comp1 <= 3 and others <= 2 and comp2 == 0)
        or (comp1 <= 1 and others == 0 and comp2 <= 1)
    ):
        return "hard"
    return "extra"

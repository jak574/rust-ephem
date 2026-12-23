"""Constraint tree -> annotated TOML document compiler.

See the :mod:`rust_ephem.constraint_toml` package docstring for the full
rationale; in short, combinators flatten to ``[definitions.*]`` tables plus
an ``expression`` string instead of nested TOML tables.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import tomlkit

from ..constraints import (
    AndConstraint,
    AtLeastConstraint,
    BoresightOffsetConstraint,
    NotConstraint,
    OrConstraint,
    RustConstraintMixin,
    XorConstraint,
)
from ._fields import _add_comment_lines, _write_leaf_fields

# Operator precedence, matching Python's own bitwise operator precedence
# exactly (~ tightest, then &, then ^, then | loosest) since these are the
# same symbols RustConstraintMixin overloads for combinator construction.
_PRECEDENCE_OR = 0
_PRECEDENCE_XOR = 1
_PRECEDENCE_AND = 2
_PRECEDENCE_NOT = 3
_PRECEDENCE_ATOM = 4

_LOGICAL_OPERATORS: dict[str, tuple[str, int]] = {
    "and": ("&", _PRECEDENCE_AND),
    "or": ("|", _PRECEDENCE_OR),
    "xor": ("^", _PRECEDENCE_XOR),
}

_EXPRESSION_LEGEND = (
    "Boolean expression combining the [definitions.*] below by name. "
    "Operators follow Python's own precedence: ~ (NOT) binds tightest, then "
    "& (AND), then ^ (XOR), then | (OR); use parentheses to override. "
    "at_least(k, a, b, ...) spells out a k-of-n threshold combinator."
)

_EXPRESSION_STATUS_COMMENT = (
    "status -- how to treat a violation of the whole expression: 'required' "
    "makes the observation ineligible, 'preferred' leaves it eligible with the "
    "preference unmet. Omitted when 'required'."
)

_CONSTRAINT_EXPRESSION_COMMENT = (
    "constraint_expression -- boolean expression for the wrapped constraint, "
    "see [definitions.*] {ref}"
)


class _Compiler:
    """Flattens a constraint tree into named, unnested leaf definitions plus a
    boolean expression string that references them by name."""

    def __init__(self, names: set[str]) -> None:
        # name -> (model, constraint_expression or None)
        self.definitions: dict[str, tuple[RustConstraintMixin, str | None]] = {}
        # Names given in the tree, which a generated name must not take.
        self._names = names

    def _unique_name(self, base: str) -> str:
        name, index = base, 2
        while name in self.definitions or name in self._names:
            name = f"{base}_{index}"
            index += 1
        return name

    def compile(
        self, node: RustConstraintMixin, *, root: bool = False
    ) -> tuple[str, int]:
        # An expression string has nowhere to hold a field of a combinator. The
        # root combinator's status is written beside ``expression``; one deeper
        # in the tree cannot be represented, and dropping it would silently
        # turn a preference into a requirement.
        if _is_combinator(node) and not root and node.status != "required":
            raise ValueError(
                "TOML cannot represent status="
                f"{node.status!r} on a nested {node.type!r} combinator; "  # type: ignore[attr-defined]
                "only the outermost combinator and the individual constraints "
                "can carry a status. Use JSON for this constraint."
            )
        if isinstance(node, (AndConstraint, OrConstraint, XorConstraint)):
            # One child compiles to that child alone, so the combinator and its
            # status are not in the file. That loses nothing while the two
            # statuses agree. When they differ, reading the file back would
            # give the child's status to the whole expression: a preference
            # would become a requirement, or a requirement a preference.
            if len(node.constraints) == 1:
                child_status = node.constraints[0].status
                if child_status != node.status:
                    raise ValueError(
                        "TOML cannot represent a one-child "
                        f"{node.type!r} combinator whose status "
                        f"({node.status!r}) differs from its child's "
                        f"({child_status!r}): the expression is written as the "
                        "child alone, so only one status can be kept. Give both "
                        "the same status, or use JSON for this constraint."
                    )
            symbol, level = _LOGICAL_OPERATORS[node.type]
            parts = []
            for child in node.constraints:
                text, prec = self.compile(child)
                parts.append(f"({text})" if prec < level else text)
            return f" {symbol} ".join(parts), level

        if isinstance(node, NotConstraint):
            # A negation is an operator in the expression, not a definition.
            if node.name is not None:
                raise ValueError(
                    f"TOML cannot represent the name {node.name!r} on a 'not' "
                    "constraint. Name the constraint it negates, or use JSON "
                    "for this constraint."
                )
            text, prec = self.compile(node.constraint)
            text = f"({text})" if prec < _PRECEDENCE_NOT else text
            return f"~{text}", _PRECEDENCE_NOT

        if isinstance(node, AtLeastConstraint):
            parts = [self.compile(child)[0] for child in node.constraints]
            args = ", ".join([str(node.min_violated), *parts])
            return f"at_least({args})", _PRECEDENCE_ATOM

        # A concrete constraint: BoresightOffsetConstraint carries its own
        # scalar config plus one nested constraint, so its inner tree still
        # needs compiling; every other leaf type is fully self-contained.
        constraint_expression = None
        if isinstance(node, BoresightOffsetConstraint):
            constraint_expression, _ = self.compile(node.constraint)
        # A named constraint's table takes its name, unless the name is
        # taken or is the at_least keyword; the table's name key still holds it.
        name = node.name
        if name is None or name in self.definitions or name == "at_least":
            name = self._unique_name(node.type)  # type: ignore[attr-defined]
        self.definitions[name] = (node, constraint_expression)
        return name, _PRECEDENCE_ATOM


def _given_names(node: RustConstraintMixin) -> set[str]:
    """Every name given in the tree."""
    children = getattr(node, "constraints", None) or [getattr(node, "constraint", None)]
    names = set() if node.name is None else {node.name}
    return names.union(*(_given_names(c) for c in children if c is not None))


def _is_combinator(node: RustConstraintMixin) -> bool:
    return isinstance(
        node,
        (AndConstraint, OrConstraint, XorConstraint, NotConstraint, AtLeastConstraint),
    )


def _write_constraint_expression(
    tbl: Any, constraint_expression: str, ref: str
) -> None:
    _add_comment_lines(tbl, _CONSTRAINT_EXPRESSION_COMMENT.format(ref=ref))
    tbl.add("constraint_expression", constraint_expression)
    tbl.add(tomlkit.nl())


def _write_definitions(
    definitions: dict[str, tuple[RustConstraintMixin, str | None]], doc: Any
) -> None:
    if not definitions:
        return
    table = tomlkit.table(is_super_table=True)
    for name, (model, constraint_expression) in definitions.items():
        sub = tomlkit.table()
        _write_leaf_fields(model, sub)
        if constraint_expression is not None:
            _write_constraint_expression(sub, constraint_expression, "above")
        table.add(name, sub)
    doc.append("definitions", table)


def constraint_to_toml_document(
    constraint: RustConstraintMixin,
) -> tomlkit.TOMLDocument:
    """Render a constraint config as an annotated :class:`tomlkit.TOMLDocument`."""
    doc = tomlkit.document()

    if _is_combinator(constraint):
        compiler = _Compiler(_given_names(constraint))
        expression, _ = compiler.compile(constraint, root=True)
        _add_comment_lines(doc, _EXPRESSION_LEGEND)
        doc.add("expression", expression)
        doc.add(tomlkit.nl())
        if constraint.status != "required":
            _add_comment_lines(doc, _EXPRESSION_STATUS_COMMENT)
            doc.add("status", constraint.status)
            doc.add(tomlkit.nl())
        _write_definitions(compiler.definitions, doc)
        return doc

    if isinstance(constraint, BoresightOffsetConstraint):
        compiler = _Compiler(_given_names(constraint))
        constraint_expression, _ = compiler.compile(constraint.constraint)
        _write_leaf_fields(constraint, doc)
        _write_constraint_expression(doc, constraint_expression, "below")
        _write_definitions(compiler.definitions, doc)
        return doc

    _write_leaf_fields(constraint, doc)
    return doc


def constraint_to_toml_string(constraint: RustConstraintMixin) -> str:
    """Render a constraint config as an annotated TOML string."""
    return tomlkit.dumps(constraint_to_toml_document(constraint))


def write_constraint_toml(constraint: RustConstraintMixin, path: str | Path) -> None:
    """Write a constraint config to *path* as annotated TOML."""
    Path(path).write_text(constraint_to_toml_string(constraint), encoding="utf-8")

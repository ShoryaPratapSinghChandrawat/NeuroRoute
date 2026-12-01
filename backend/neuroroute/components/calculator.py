"""Safe AST-based calculator tool (Section 5.7, 11, Phase 1 Task 6).

Never uses eval(). Rejects names, attribute access, non-whitelisted calls, and huge exponents.
"""

from __future__ import annotations

import ast
import math
import operator
import re
from typing import Any

_BIN_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_MAX_EXPONENT = 1000

_UNIT_CONVERSIONS: dict[tuple[str, str], float] = {
    ("km", "m"): 1000.0,
    ("m", "km"): 0.001,
    ("cm", "m"): 0.01,
    ("m", "cm"): 100.0,
    ("kg", "g"): 1000.0,
    ("g", "kg"): 0.001,
    ("lb", "kg"): 0.45359237,
    ("kg", "lb"): 2.20462262,
    ("mi", "km"): 1.609344,
    ("km", "mi"): 0.62137119,
    ("ft", "m"): 0.3048,
    ("m", "ft"): 3.2808399,
    ("in", "cm"): 2.54,
    ("cm", "in"): 0.39370079,
    ("hr", "min"): 60.0,
    ("min", "hr"): 1.0 / 60.0,
    ("min", "s"): 60.0,
    ("s", "min"): 1.0 / 60.0,
}

_UNIT_RE = re.compile(
    r"^\s*([+-]?\d+(?:\.\d+)?)\s*([a-zA-Z]+)\s+(?:to|in)\s+([a-zA-Z]+)\s*$",
    re.IGNORECASE,
)
_PERCENT_OF_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*%\s*of\s*(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
        if isinstance(node.value, bool):
            raise ValueError("Boolean literals are not allowed.")
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return float(_UNARY_OPS[type(node.op)](_eval_node(node.operand)))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_EXPONENT:
            raise ValueError(f"Exponent {right} exceeds safe limit {_MAX_EXPONENT}.")
        return float(_BIN_OPS[type(node.op)](left, right))
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id != "sqrt":
            raise ValueError("Only sqrt() function calls are allowed.")
        if len(node.args) != 1 or node.keywords:
            raise ValueError("sqrt() takes exactly one positional argument.")
        val = _eval_node(node.args[0])
        if val < 0:
            raise ValueError("sqrt() domain error: negative input.")
        return float(math.sqrt(val))
    raise ValueError(f"Disallowed expression element: {type(node).__name__}")


def calculate(expression: str) -> dict[str, Any]:
    """Safely evaluate a numeric, percentage, or unit-conversion expression."""
    raw = expression.strip()
    if not raw:
        raise ValueError("Empty expression.")

    # Unit conversion check (e.g. "10 km to mi", "100 C to F")
    u_match = _UNIT_RE.match(raw)
    if u_match:
        val = float(u_match.group(1))
        src = u_match.group(2).lower()
        dst = u_match.group(3).lower()
        if src == "c" and dst == "f":
            res = (val * 9.0 / 5.0) + 32.0
            return {"expression": raw, "result": round(res, 6), "unit": "F"}
        if src == "f" and dst == "c":
            res = (val - 32.0) * 5.0 / 9.0
            return {"expression": raw, "result": round(res, 6), "unit": "C"}
        factor = _UNIT_CONVERSIONS.get((src, dst))
        if factor is not None:
            return {"expression": raw, "result": round(val * factor, 6), "unit": dst}
        raise ValueError(f"Unsupported unit conversion: {src} to {dst}")

    # Rewrite "18% of 2450" -> "(18 / 100) * 2450"
    normalized = _PERCENT_OF_RE.sub(r"((\1 / 100) * \2)", raw)

    try:
        tree = ast.parse(normalized, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid expression syntax: {exc}") from exc

    result = _eval_node(tree)
    return {"expression": raw, "result": round(result, 6), "unit": None}

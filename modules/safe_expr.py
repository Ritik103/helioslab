"""Safe evaluation of user-typed math expressions.

Used by the formula column tool, the custom curve-fit model and the
sensitivity sandbox. Only arithmetic, comparisons, numbers, known variable
names and a whitelist of NumPy functions are allowed: no attribute access,
indexing, keywords, lambdas or builtins. That keeps the hosted demo safe
when anyone can type into it.

Column names that are not valid identifiers can be written in backticks,
e.g. ```Power (W)` / `Area (cm2)```.

These functions are inlined verbatim into generated scripts, so they only
use ``ast``, ``re`` and ``np``.
"""

import ast
import re

import numpy as np

SAFE_FUNCTIONS = {
    "sin": np.sin, "cos": np.cos, "tan": np.tan,
    "arcsin": np.arcsin, "arccos": np.arccos, "arctan": np.arctan,
    "sinh": np.sinh, "cosh": np.cosh, "tanh": np.tanh,
    "exp": np.exp, "log": np.log, "log10": np.log10, "log2": np.log2,
    "sqrt": np.sqrt, "abs": np.abs, "sign": np.sign,
    "minimum": np.minimum, "maximum": np.maximum, "clip": np.clip,
    "where": np.where, "power": np.power, "floor": np.floor, "ceil": np.ceil,
    "round": np.round,
}
SAFE_CONSTANTS = {"pi": np.pi, "e": np.e}

_ALLOWED_NODES = (
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.Compare, ast.BoolOp, ast.Call,
    ast.Name, ast.Load, ast.Constant,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod, ast.FloorDiv,
    ast.USub, ast.UAdd, ast.Not, ast.And, ast.Or,
    ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq,
    ast.BitAnd, ast.BitOr, ast.Invert,
)


class ExpressionError(ValueError):
    """Raised when an expression is invalid or uses something not allowed."""


def _replace_backticks(expr):
    """Swap `quoted names` for safe placeholder identifiers."""
    mapping = {}

    def _sub(match):
        key = "__col%d" % len(mapping)
        mapping[key] = match.group(1)
        return key

    return re.sub(r"`([^`]+)`", _sub, expr), mapping


class _IntToFloat(ast.NodeTransformer):
    """Make integer literals floats so 9**9**9 overflows instead of hanging."""

    def visit_Constant(self, node):
        if isinstance(node.value, bool):
            return node
        if isinstance(node.value, int):
            return ast.copy_location(ast.Constant(float(node.value)), node)
        return node


def compile_expression(expr, variable_names=()):
    """Validate ``expr`` and return (code_object, placeholder_mapping, used_names).

    ``variable_names`` are the names the caller will supply at evaluation time.
    Unknown names raise ExpressionError, listing what is available.
    """
    if not isinstance(expr, str) or not expr.strip():
        raise ExpressionError("Expression is empty.")
    if len(expr) > 2000:
        raise ExpressionError("Expression is too long (max 2000 characters).")
    text, mapping = _replace_backticks(expr.strip())
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise ExpressionError("Syntax error: %s" % exc.msg) from None
    allowed_vars = set(variable_names) | set(mapping)
    used = []
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODES):
            raise ExpressionError("'%s' is not allowed in expressions." % type(node).__name__)
        if isinstance(node, ast.Constant) and not isinstance(node.value, (int, float)):
            raise ExpressionError("Only numeric constants are allowed.")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in SAFE_FUNCTIONS:
                raise ExpressionError(
                    "Unknown function. Allowed: %s" % ", ".join(sorted(SAFE_FUNCTIONS)))
            if node.keywords:
                raise ExpressionError("Keyword arguments are not allowed.")
        if isinstance(node, ast.Name):
            name = node.id
            if name in SAFE_FUNCTIONS or name in SAFE_CONSTANTS:
                continue
            if name not in allowed_vars:
                shown = sorted(set(variable_names))[:20]
                raise ExpressionError(
                    "Unknown name '%s'. Available: %s" % (name, ", ".join(shown) or "none"))
            if name not in used:
                used.append(name)
    tree = ast.fix_missing_locations(_IntToFloat().visit(tree))
    code = compile(tree, "<expression>", "eval")
    used_original = [mapping.get(n, n) for n in used]
    return code, mapping, used_original


def evaluate_expression(expr, variables):
    """Evaluate ``expr`` with ``variables`` (name -> number/array). Returns the result."""
    code, mapping, _ = compile_expression(expr, list(variables))
    namespace = dict(SAFE_FUNCTIONS)
    namespace.update(SAFE_CONSTANTS)
    namespace.update(variables)
    for key, original in mapping.items():
        if original not in variables:
            raise ExpressionError("Unknown column `%s`." % original)
        namespace[key] = variables[original]
    with np.errstate(all="ignore"):
        return eval(code, {"__builtins__": {}}, namespace)  # noqa: S307 - AST-whitelisted


def eval_column_expression(df, expr):
    """Evaluate ``expr`` against DataFrame columns, returning a float array."""
    variables = {}
    for col in df.columns:
        values = df[col]
        if np.issubdtype(values.dtype, np.number) or values.dtype == bool:
            variables[str(col)] = values.to_numpy(dtype=float)
    result = evaluate_expression(expr, variables)
    return np.broadcast_to(np.asarray(result, dtype=float), (len(df),)).copy()


def free_names(expr, exclude=()):
    """Names in ``expr`` that are not functions/constants (used to build sliders)."""
    text, mapping = _replace_backticks(expr)
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError:
        return []
    names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            n = mapping.get(node.id, node.id)
            if n in SAFE_FUNCTIONS or n in SAFE_CONSTANTS or n in exclude or n in names:
                continue
            names.append(n)
    return names

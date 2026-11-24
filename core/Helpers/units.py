"""Physical dimensions for a model's derived scales: a unit's, read through pint, and an expression's, read from the
units of its symbols.

A derived scale is a short formula for the scale an entry point's drive is divided by -- a force from the bath
temperature, n*beta*k_B*T/x_scale, say -- and the compiler checks, when a model is compiled, that the formula has
the dimension of its entry point's unit. A missing factor (the /x_scale above) would otherwise go unnoticed and
scale every drive by that factor's magnitude. Only dimensions are read here, never magnitudes: converting a value
from one unit to another is the drive builder's.

pint is reached through config.unit_registry(), the one registry of the process, so that a dimension read here
compares with every other unit the program reads.
"""
import sympy

from core import config


def dimension(unit: str):
    """pint's dimensionality of ``unit``, a ``UnitsContainer`` (``[mass] * [length] / [time] ** 2`` for N), or a
    ValueError naming a unit pint cannot read. A unit is a unit alone: one with a number in it (``1e-9*N``) is not
    one pint reads as a unit."""
    try:
        return config.unit_registry().parse_units(str(unit)).dimensionality
    except Exception as e:                                     # noqa: BLE001 -- pint raises several kinds
        raise ValueError(f"pint cannot read the unit '{unit}' ({str(e) or type(e).__name__}).") from e


def _exponent(value: sympy.Expr):
    """A numeric sympy exponent as the number pint takes: an int when it is a whole number, a float otherwise."""
    return int(value) if value.is_Integer else float(value)


def expression_dimension(expr: sympy.Expr, symbol_units: dict):
    """The dimensionality of ``expr``, a ``UnitsContainer``, each symbol's read from ``symbol_units`` (its name ->
    its unit; None, or a name the mapping does not hold, meaning dimensionless) and every number dimensionless.

    A ValueError, naming the part at fault, on a sum of unlike dimensions, a function of a dimensional argument, a
    power whose exponent has a dimension, a non-numeric power of a dimensional base, or a construct this reader does
    not know: none of them has a dimension. Every function counts, the absolute value and the sign among them, so
    that only a plain product of powers and the sums of like ones can carry a unit."""
    from pint.util import UnitsContainer
    dimensionless = UnitsContainer()

    def walk(node: sympy.Expr):
        if node.is_number:
            return dimensionless
        if isinstance(node, sympy.Symbol):
            unit = symbol_units.get(node.name)
            return dimensionless if unit is None else dimension(unit)
        if isinstance(node, sympy.Add):
            terms = [walk(term) for term in node.args]
            for other in terms[1:]:
                if other != terms[0]:
                    raise ValueError(f"'{node}' adds unlike dimensions, {terms[0]} and {other}.")
            return terms[0]
        if isinstance(node, sympy.Mul):
            product = dimensionless
            for factor in node.args:
                product = product * walk(factor)
            return product
        if isinstance(node, sympy.Pow):
            base, exponent = walk(node.base), walk(node.exp)
            if exponent != dimensionless:
                raise ValueError(f"'{node}' has an exponent of dimension {exponent}; an exponent must be "
                                 f"dimensionless.")
            if base == dimensionless:
                return dimensionless
            if not node.exp.is_number:
                raise ValueError(f"'{node}' raises '{node.base}', of dimension {base}, to '{node.exp}', which is "
                                 f"not a number.")
            return base ** _exponent(node.exp)
        if isinstance(node, sympy.Function):
            for argument in node.args:
                inner = walk(argument)
                if inner != dimensionless:
                    raise ValueError(f"'{node}' applies {node.func.__name__} to '{argument}', of dimension {inner}; "
                                     f"a function's argument must be dimensionless.")
            return dimensionless
        raise ValueError(f"cannot read the dimension of '{node}'.")

    return walk(expr)

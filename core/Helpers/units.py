"""Physical dimensions for a model's derived scales, and physical values in a cell's units.

A derived scale is a short formula for the scale an entry point's drive is divided by -- a force from the bath
temperature, n*beta*k_B*T/x_scale, say -- and the compiler checks, when a model is compiled, that the formula has
the dimension of its entry point's unit (``dimension``, ``expression_dimension``). A missing factor (the /x_scale
above) would otherwise go unnoticed and scale every drive by that factor's magnitude.

A cell's numbers -- its bounds, its cell values, the drive a simulator is handed -- are in the units its units file
declares, a length, a time and a force ("nm ms pN kHz" for the master cell). ``cell_unit`` gives the unit a value of
any dimension is in there, built from those tokens by dimension, never by their place in the file, and ``to_cell``
converts a physical value into it: a drive's amplitude in newtons, its frequency in hertz, Boltzmann's constant in
SI. Units that cannot express a value are refused under the units.

pint is reached through config.unit_registry(), the one registry of the process, so that a dimension read here
compares with every other unit the program reads.
"""
import sympy

from core import config
from core.refusals import Refusal

# The dimensions a cell's units express: a length, a time and a force each by the units file's own token, a mass as
# force x time^2 / length, and a temperature in kelvin, which a units file does not name.
_LENGTH, _MASS, _TIME, _TEMPERATURE = "[length]", "[mass]", "[time]", "[temperature]"
_KELVIN = "K"
# Each kind of token a cell's unit is built from: its name, the SI unit whose dimension finds it in the units file, and
# the example a refusal names.
_TOKEN_KINDS = (("force", "N", "pN"), ("length", "m", "nm"), ("time", "s", "ms"))
# How far a frequency token's value per cell time may be from 1 and still be the time token's reciprocal: the
# tolerance of SimConfig.check_unit_consistency, the same reading of the same file.
_RECIPROCAL_TOLERANCE = 1e-9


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


def _tokens_text(tokens) -> str:
    """The units file's tokens as a refusal quotes them."""
    return " ".join(str(token) for token in tokens)


def _token_dimensions(tokens) -> list:
    """``(token, dimension)`` for each of the units file's tokens. A token pint cannot read is refused under the
    units: which of the cell's quantities it stands for cannot be told."""
    found = []
    for token in tokens:
        try:
            found.append((str(token), dimension(token)))
        except ValueError as e:
            raise Refusal(f"The units cannot be read: {e}", field="units") from None
    return found


def _first_of(found: list, unit: str):
    """The first token in ``found`` of ``unit``'s dimension, or None: the file's token for that kind of quantity."""
    want = dimension(unit)
    return next((token for token, dim in found if dim == want), None)


def _is_reciprocal(frequency: str, time: str) -> bool:
    """True when the frequency token ``frequency`` is the reciprocal of the time token ``time``, as kHz is of ms."""
    per_time = config.unit_registry().Quantity(1.0, frequency).to(f"1 / {time}").magnitude
    return abs(per_time - 1.0) <= _RECIPROCAL_TOLERANCE


def _power(token: str, exponent) -> str:
    """``token`` raised to the magnitude of ``exponent``, as pint spells it: the token alone at 1."""
    magnitude = abs(exponent)
    if magnitude == 1:
        return token
    return f"{token} ** {int(magnitude) if float(magnitude).is_integer() else float(magnitude)!r}"


def cell_unit(unit: str, tokens: tuple) -> str:
    """The units file's expression of ``unit``'s dimension: the unit a value of that dimension is in, in a cell whose
    units file declares ``tokens`` (``("nm", "ms", "pN", "kHz")``, say).

    A length, a time and a force are the file's own tokens, each found by its dimension; a mass is force x time^2 /
    length, and a temperature is kelvin. So, in that cell, N is "pN", J/K "pN * nm / K", m/s "nm / ms" and kg
    "pN * ms ** 2 / nm". A frequency is the file's frequency token when that is the reciprocal of its time token
    ("kHz" beside ms), and "1 / <time>" otherwise: a drive's frequency is read per cell time whatever the file names
    for frequency, as ``SimConfig.freq_si_to_cell`` reads it. A dimensionless unit (a radian) is "dimensionless".

    A Refusal under the units when the file cannot express the unit: it names no unit of a kind the dimension needs
    (newtons, on units without a force unit), the dimension is not one of a cell's (an ampere), or one of its tokens
    is not a unit pint reads. A ValueError when pint cannot read ``unit`` itself."""
    dim = dimension(unit)
    found = _token_dimensions(tokens)
    foreign = sorted(set(dim) - {_LENGTH, _MASS, _TIME, _TEMPERATURE})
    if foreign:
        raise Refusal(f"The units cannot express {unit}, whose dimension is {dim}: a cell's units are a length, a time "
                      f"and a force, with temperatures in kelvin; got '{_tokens_text(tokens)}'.", field="units")
    mass = dim[_MASS]
    powers = {"force": mass, "length": dim[_LENGTH] - mass, "time": dim[_TIME] + 2 * mass}
    temperature = dim[_TEMPERATURE]
    chosen = {kind: _first_of(found, si) for kind, si, _ in _TOKEN_KINDS}
    if powers == {"force": 0, "length": 0, "time": -1} and temperature == 0:
        frequency = _first_of(found, "Hz")
        if frequency is not None and chosen["time"] is not None and _is_reciprocal(frequency, chosen["time"]):
            return frequency
    missing = [(kind, example) for kind, _, example in _TOKEN_KINDS if powers[kind] != 0 and chosen[kind] is None]
    if missing:
        kinds = " and ".join(f"a {kind} unit" for kind, _ in missing)
        examples = " and ".join(example for _, example in missing)
        raise Refusal(f"The units must name {kinds}, such as {examples}, to express {unit} in the cell's units; got "
                      f"'{_tokens_text(tokens)}'.", field="units")
    numerator = [_power(chosen[kind], powers[kind]) for kind, _, _ in _TOKEN_KINDS if powers[kind] > 0]
    denominator = [_power(chosen[kind], powers[kind]) for kind, _, _ in _TOKEN_KINDS if powers[kind] < 0]
    if temperature:
        (numerator if temperature > 0 else denominator).append(_power(_KELVIN, temperature))
    if not numerator and not denominator:
        return "dimensionless"
    return (" * ".join(numerator) or "1") + "".join(f" / {part}" for part in denominator)


def to_cell(value: float, unit: str, tokens: tuple) -> float:
    """``value``, given in ``unit``, in the cell's units (``cell_unit``): 1 N is 1e12 in a cell whose force unit is pN,
    and 1 Hz is 1e-3 in a cell that counts milliseconds. Refused as ``cell_unit`` refuses."""
    target = cell_unit(unit, tokens)
    return float(config.unit_registry().Quantity(float(value), str(unit)).to(target).magnitude)

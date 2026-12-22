"""User-defined SDE models: sympy parsing into the compiled form the kernel's printer and the plain stepping read.

A user declares state variables and, per variable, types (1) the deterministic RHS of dx/dt (first-order,
nondimensional) and (2) a white-noise strength D (parameters and numbers give additive noise; a D that
references a state variable gives multiplicative noise and sets ``state_dep_noise``; the noise amplitude
is g = sqrt(2*D), matching <xi(t)xi(t')> = 2 D delta(t-t')). A model may also declare (3) named intermediate
expressions, each evaluated in its order from the state, the parameters and the intermediates before it, which
the drifts and the noises read by name; (4) entry points, the names through which a drive enters the drifts,
each with the unit its drive is given in and the scale that drive is divided by, a scale the box may declare or
a derived expression may stand in for; and (5) named physical constants, which only a derived scale reads.

``parse_user_model`` compiles the typed expressions into a ``CompiledUserModel``: closures over one flat argument
layout and the sympy expressions they were compiled from, which the fused simulator's printer
(core/Models/cuda_model.py) and the plain stepping (core/Models/stepping.py) read. A model with entry points takes
one drive channel per entry point and reads each where the drifts name it; a model with none keeps one channel per
state variable, added after that variable's drift.
``compile_channel`` compiles what an experiment records of a model, a recorded channel's expression over the compiled
model's variables, intermediates and parameters, into a function of a whole simulated trajectory, which computes the
intermediates it needs elementwise over the frames.

Parsing is sandboxed: a token pre-filter rejects everything outside identifiers/numbers/operators, the
sympy namespace is locked to an explicit whitelist, and evaluation of the parsed tree is a hand-rolled
walk over a fixed set of node types -- no eval of arbitrary Python anywhere. A power of numbers too large to be
worked out is refused before the parser, which would work it out to its last digit (``refuse_powers_too_large``).
"""
import ast
import math
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from fractions import Fraction

import sympy
import torch
from sympy.core.function import AppliedUndef
from sympy.parsing.sympy_parser import parse_expr

from core.Helpers import units
from core.refusals import Refusal


class ModelParseError(Refusal):
    """Raised when a user-typed model definition cannot be parsed/compiled. Message is user-facing."""


# ── the expression whitelist ─────────────────────────────────────────────────
# name -> (sympy class for parsing, torch fn for tensor args, python fn for constant args)
_FUNCS = {
    "sin":  (sympy.sin,  torch.sin,  math.sin),
    "cos":  (sympy.cos,  torch.cos,  math.cos),
    "tan":  (sympy.tan,  torch.tan,  math.tan),
    "asin": (sympy.asin, torch.asin, math.asin),
    "acos": (sympy.acos, torch.acos, math.acos),
    "atan": (sympy.atan, torch.atan, math.atan),
    "sinh": (sympy.sinh, torch.sinh, math.sinh),
    "cosh": (sympy.cosh, torch.cosh, math.cosh),
    "tanh": (sympy.tanh, torch.tanh, math.tanh),
    "exp":  (sympy.exp,  torch.exp,  math.exp),
    "log":  (sympy.log,  torch.log,  math.log),
    "sqrt": (sympy.sqrt, torch.sqrt, math.sqrt),   # note: sympy.sqrt(x) becomes Pow(x, 1/2)
    "Abs":  (sympy.Abs,  torch.abs,  abs),
    "abs":  (sympy.Abs,  torch.abs,  abs),
    "sign": (sympy.sign, torch.sign, lambda v: float((v > 0) - (v < 0))),
}
# NOTE: no "E" constant -- a physics parameter named E (modulus, field, energy) would silently become
# Euler's number; exp() covers the use case, so E parses as an ordinary user parameter instead.
_CONSTANTS = {"pi": sympy.pi}

# The minimal constructors sympy's parser transformations reference at eval time. Nothing else.
# Their NAMES are also refused as user identifiers: a parameter named e.g. "Float" would shadow the
# constructor inside parse_expr's namespace and break every numeric literal with a baffling error.
_GLOBAL_DICT = {
    "Symbol": sympy.Symbol, "Integer": sympy.Integer, "Float": sympy.Float,
    "Rational": sympy.Rational, "Function": sympy.Function,
}
RESERVED_NAMES = frozenset(_FUNCS) | frozenset(_CONSTANTS) | frozenset(_GLOBAL_DICT) | {"t", "force", "I"}

# Legal characters for a user expression. Everything else (brackets, quotes, '=', '@', ';', ...) is
# rejected BEFORE sympy ever sees the string.
_TOKEN_RE = re.compile(r"^[A-Za-z0-9_+\-*/^().,\s]*$")
#: The functions an expression may name.
FUNCTION_NAMES = tuple(_FUNCS)


def may_hold(character: str) -> bool:
    """Whether an expression may hold ``character``."""
    return _TOKEN_RE.match(character) is not None


# A '.' adjacent to a letter/underscore is attribute access, not a decimal point -- reject it.
_ATTR_DOT_RE = re.compile(r"[A-Za-z_]\s*\.|\.\s*[A-Za-z_]")
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
# A numeric literal (incl. scientific notation and hex) NOT glued to an identifier. Stripped before
# identifier discovery: the tokenizer reads "1e-3"/"0x1F" as single NUMBER tokens, so scanning the
# raw text would otherwise shed phantom "parameters" like e/e3/x1F out of the mantissa tail.
_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_.])(?:0[xX][0-9A-Fa-f]+|(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)")


# A power of numbers alone: the largest result, as a power of ten, the largest number a computer's double precision has;
# the most digits worked out for one that is smaller, such as 10^-400, which is 0 to a simulation; and the most of its
# text a refusal shows.
_MOST_POWER, _MOST_DIGITS, _MOST_SAID = math.log10(sys.float_info.max), 100_000, 60


class _PowerTooLarge(Exception):
    """A power of numbers alone that is not to be worked out."""


def refuse_powers_too_large(text: str, where: str) -> None:
    """Refuse a power of numbers alone in ``text``, Python's ``**`` its sign, whose result is past what a simulation can
    hold, or which takes more than ``_MOST_DIGITS`` digits to work out.

    sympy works a power of whole numbers out as it parses it, to the last digit: 9^9^9 has 370 million, and until they
    are found nothing else in the process runs, whatever thread it is asked for on. So the numbers of the text are
    followed here first, from the innermost out, through its shape as Python's own grammar gives it; nothing of the text
    is run. A text with no such shape is left for the parser to refuse."""
    text = " ".join(text.split())
    try:
        nodes = list(ast.walk(ast.parse(text, mode="eval")))
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        return
    known: dict = {}                                           # each part's number, None for one that is not a number
    for node in reversed(nodes):                               # a part comes before what it is a part of
        try:
            known[node] = _number_of(node, known)
        except _PowerTooLarge:
            said = (ast.get_source_segment(text, node) or text).replace("**", "^")
            said = said if len(said) <= _MOST_SAID else said[:_MOST_SAID - 3] + "..."
            raise ModelParseError(f"{where}: {said} is past what a simulation can hold.") from None


def _number_of(node: ast.AST, known: dict) -> "Fraction | float | None":
    """The number a part of an expression is, its own parts' in ``known``: exact where sympy keeps it exact, a float where
    it does not, and None where it is no number or none can be told. Raises ``_PowerTooLarge``."""
    if isinstance(node, ast.Constant):
        if type(node.value) is int:
            return Fraction(node.value)
        return node.value if type(node.value) is float and math.isfinite(node.value) else None
    if isinstance(node, ast.Name):
        return math.pi if node.id == "pi" else None
    try:
        if isinstance(node, ast.UnaryOp) and known[node.operand] is not None:
            return {ast.USub: lambda one: -one, ast.UAdd: lambda one: one}[type(node.op)](known[node.operand])
        if isinstance(node, ast.BinOp) and None not in (known[node.left], known[node.right]):
            left, right = known[node.left], known[node.right]
            if isinstance(node.op, ast.Pow):
                return _power_of(left, right)
            return {ast.Add: lambda: left + right, ast.Sub: lambda: left - right, ast.Mult: lambda: left * right,
                    ast.Div: lambda: left / right}[type(node.op)]()
        if isinstance(node, ast.Call) and len(node.args) == 1 and known[node.args[0]] is not None:
            given, name = known[node.args[0]], node.func.id
            value = _FUNCS[name][2](float(given))
            # Of an exact number, a root, an absolute value and a sign may be exact, and any other function where it is
            # a whole number.
            exact = isinstance(given, Fraction) and (name in ("sqrt", "abs", "Abs", "sign") or value.is_integer())
            return Fraction(value) if exact else float(value)
    except (ArithmeticError, AttributeError, KeyError, ValueError):   # no such number, or a sign or a name of no use here
        pass
    return None


def _power_of(base, exponent) -> "Fraction | float | None":
    """``base`` to the power ``exponent``, two numbers as ``_number_of`` gives them, as it gives one. Raises
    ``_PowerTooLarge`` in place of working out one that is past the limits."""
    whole = isinstance(exponent, Fraction) and exponent.denominator == 1
    if base == 0:
        return None if exponent < 0 else Fraction(int(exponent == 0))
    if abs(base) == 1:
        return base if base > 0 else base ** (int(exponent) % 2) if whole else None
    exact = isinstance(base, Fraction) and isinstance(exponent, Fraction)
    top, under = (abs(base.numerator), base.denominator) if isinstance(base, Fraction) else (abs(base), 1)
    try:
        times = float(exponent)
    except OverflowError:
        times = math.copysign(math.inf, exponent)
    size, digits = math.log10(top) - math.log10(under), max(math.log10(top), math.log10(under))
    if times * size > _MOST_POWER or (exact and abs(times) * digits > _MOST_DIGITS):
        raise _PowerTooLarge
    if exact and whole:
        return base ** int(exponent)
    if base < 0 and not float(exponent).is_integer():
        return None
    return float(base) ** float(exponent)


def _parse_one(text: str, where: str, local_dict: dict) -> sympy.Expr:
    """Parse a single user expression inside the locked-down namespace, or raise ModelParseError."""
    text = (text or "").strip()
    if not text:
        raise ModelParseError(f"{where}: expression is empty.")
    if not _TOKEN_RE.match(text):
        raise ModelParseError(f"{where}: only names, numbers and + - * / ^ ( ) are allowed.")
    if _ATTR_DOT_RE.search(text):
        raise ModelParseError(f"{where}: '.' is only allowed inside a number (e.g. 0.5).")
    refuse_powers_too_large(text.replace("^", "**"), where)
    try:
        expr = parse_expr(text.replace("^", "**"), local_dict=local_dict, global_dict=_GLOBAL_DICT)
    except ModelParseError:
        raise
    except Exception as e:                                     # noqa: BLE001 -- any parse failure
        raise ModelParseError(f"{where}: could not parse '{text}' ({e}).") from e
    if not isinstance(expr, sympy.Expr):
        raise ModelParseError(f"{where}: '{text}' is not a numeric expression.")
    undef = expr.atoms(AppliedUndef)
    if undef:
        names = ", ".join(sorted(str(u.func) for u in undef))
        raise ModelParseError(
            f"{where}: unknown function(s) {names}. Allowed: {', '.join(sorted(set(_FUNCS) - {'Abs'}))}.")
    return expr


def identifiers(text: str) -> list[str]:
    """Identifiers in TEXT order (first appearance), with numeric literals stripped first -- the
    user-visible parameter discovery order."""
    return [m.group(0) for m in _IDENT_RE.finditer(_NUMBER_RE.sub(" ", text or ""))]


def _compile_tree(expr: sympy.Expr, arg_index: dict, where: str):
    """Recursively compile a sympy tree into a closure ``fn(args) -> tensor | float``.

    ``args`` is the flat tuple (*state_columns, *param_tensors, *entry_point_drives, *intermediates) of a model's
    expressions, or a derived scale's own values; ``arg_index`` maps Symbol -> position.
    Only the whitelisted node types below are compilable -- anything else is a parse-stage bug or an
    exotic sympy object the UI should not accept, so raise ModelParseError.
    """
    if expr is sympy.pi:
        return lambda args: math.pi
    if expr is sympy.E:
        return lambda args: math.e
    if isinstance(expr, sympy.Symbol):
        idx = arg_index[expr]
        return lambda args: args[idx]
    if isinstance(expr, (sympy.Integer, sympy.Float, sympy.Rational)):
        val = float(expr)
        return lambda args: val
    if isinstance(expr, sympy.Add):
        parts = [_compile_tree(a, arg_index, where) for a in expr.args]
        def _add(args, _parts=parts):
            acc = _parts[0](args)
            for p in _parts[1:]:
                acc = acc + p(args)
            return acc
        return _add
    if isinstance(expr, sympy.Mul):
        parts = [_compile_tree(a, arg_index, where) for a in expr.args]
        def _mul(args, _parts=parts):
            acc = _parts[0](args)
            for p in _parts[1:]:
                acc = acc * p(args)
            return acc
        return _mul
    if isinstance(expr, sympy.Pow):
        base = _compile_tree(expr.base, arg_index, where)
        exponent = _compile_tree(expr.exp, arg_index, where)
        return lambda args: base(args) ** exponent(args)
    if isinstance(expr, sympy.Function):
        name = expr.func.__name__
        if name in _FUNCS:
            _, torch_fn, py_fn = _FUNCS[name]
            arg = _compile_tree(expr.args[0], arg_index, where)
            def _apply(args, _arg=arg, _t=torch_fn, _p=py_fn):
                v = _arg(args)
                return _t(v) if torch.is_tensor(v) else _p(v)
            return _apply
    raise ModelParseError(f"{where}: unsupported construct '{expr}'.")


def compile_expression(expr: sympy.Expr, names: list[str], where: str):
    """``expr`` compiled as ``parse_user_model`` compiles every expression of a model: a closure ``fn(args)``, ``args``
    holding the value of each of ``names`` in their order, each a tensor or a number. A number in the expression is a
    Python float, a sum and a product fold left to right, and a function takes torch's form on a tensor and Python's on
    a number, so the closure returns a tensor where the expression reads one and a float where it reads none. A
    construct the closures cannot compute is a ModelParseError naming ``where``."""
    return _compile_tree(expr, {sympy.Symbol(name): i for i, name in enumerate(names)}, where)


@dataclass(frozen=True)
class EntryPoint:
    """One entry point: a name the drifts read, through which a drive enters the model on a channel of its own.

    ``unit`` is the unit the drive's components are given in, and ``scale`` names the box's column the drive is
    divided by; an entry point with neither is on the default scale, x_scale / t_scale, and its drive is a length
    per time. ``derived`` is the expression that stands in for the scale when the box does not declare it, over the
    model's parameters, x_scale, t_scale, its own ``inputs`` (name -> unit) and the model's constants, and
    ``derived_fn`` evaluates it from ``{symbol name: tensor or float}``, which must hold every symbol it names, the
    constants' values in the units the caller computes in (KeyError, naming the missing, otherwise)."""
    name: str
    unit: str | None = None
    scale: str | None = None
    derived: sympy.Expr | None = None
    inputs: dict[str, str] = field(default_factory=dict)
    derived_fn: Callable[[dict], torch.Tensor] | None = field(default=None, compare=False)


@dataclass
class CompiledUserModel:
    """The runnable form of a user model definition.

    ``param_names`` order is LOAD-BEARING: it is the parameters' column order every simulation of the model takes,
    the kernel's and the plain stepping's, and the Bounds-file ND section order of a file the model builder writes.

    Every expression of the model compiles against ONE flat argument layout, (*states, *params, *entries,
    *intermediates): the state columns, the parameter columns, the drive at each entry point, and the intermediates,
    each appended once it is evaluated, in declared order, so that each reads only those before it.
    """
    var_names: list = field(default_factory=list)     # declared order; index 0 = the observable
    param_names: list = field(default_factory=list)   # first appearance in the typed expressions
    drift_fns: list = field(default_factory=list)     # fn(args) per variable, over the layout above
    diff_fns: list = field(default_factory=list)      # D_j as fn(args); same flat args (may use state);
                                                      # an additive D with its intermediates written out
    state_dep_noise: bool = False                     # True if any D references a state variable ->
                                                      # multiplicative noise; g(x) is evaluated per step
    drift_exprs: list = field(default_factory=list)   # sympy Expr per variable (for the kernel's printer)
    diff_exprs: list = field(default_factory=list)    # sympy Expr per variable
    # True if some variable's D names that variable itself. Averaging such a noise over a step integrates
    # another equation than the one typed (its Ito-Stratonovich correction, half of dD/dx, is not zero), so
    # the model keeps the plain Euler-Maruyama step; every other model takes the corrected one. Read off the
    # typed expressions, conservatively: a D that names its own variable keeps the plain step even where its
    # derivative happens to vanish. parse_user_model sets it; its default is the conservative side, so a
    # compiled model built without reading its expressions keeps the plain step. (It cannot go without a
    # default: every field before it has one.)
    self_dependent_noise: bool = True
    intermediate_names: list = field(default_factory=list)   # declared order, the order they are evaluated in
    intermediate_exprs: list = field(default_factory=list)   # sympy Expr per intermediate, as typed
    intermediate_fns: list = field(default_factory=list)     # fn(args) per intermediate, reading those before it
    entry_points: list = field(default_factory=list)         # EntryPoint per entry point, declared order
    constants: dict = field(default_factory=dict)            # name -> (value, unit), read by derived scales only

    @property
    def entry_names(self) -> list[str]:
        """The entry points' names, in declared order: the drive's channel order."""
        return [entry.name for entry in self.entry_points]

    @property
    def implicit_drive(self) -> bool:
        """True for a model that declares no entry point: it keeps one drive channel per state variable, added
        after that variable's drift."""
        return not self.entry_points

    @property
    def n_drive_channels(self) -> int:
        """The drive's width: one channel per state variable when the drive is implicit, else one per entry
        point."""
        return len(self.var_names) if self.implicit_drive else len(self.entry_points)


# The two scales every box declares, which a derived scale reads in their physical units (a length, a time) and
# which no intermediate, entry point, scale, input or constant may be named after.
_SCALES = {"x_scale": ("the model's length scale", "m"), "t_scale": ("the model's time scale", "s")}


def _check_name(name: str, role: str) -> None:
    """Refuse ``name`` for ``role`` (a noun phrase: "an intermediate") when it is not an identifier, is reserved, or
    is one of the two scales."""
    if not _NAME_RE.match(name):
        raise ModelParseError(f"'{name}' is not a valid name for {role} (letters/digits/_, no leading _ or digit).")
    if name in RESERVED_NAMES:
        raise ModelParseError(f"'{name}' is reserved and cannot name {role}.")
    if name in _SCALES:
        raise ModelParseError(f"'{name}' is {_SCALES[name][0]} and cannot name {role}.")


def _unit_dimension(unit, what: str):
    """The dimension of ``unit``, or a ModelParseError that starts with ``what`` ("The unit of constant 'k_B'") and
    names the unit pint cannot read."""
    try:
        return units.dimension(unit)
    except ValueError as e:
        raise ModelParseError(f"{what}: {e}") from e


def _derived_function(expr: sympy.Expr, where: str):
    """A derived scale's ``derived_fn``: ``expr`` over its own symbols, evaluated from a mapping of symbol name ->
    tensor or float that holds every one of them, the constants included. None is filled in from the model file:
    a constant's value there is in the units the file declares, which need not be those the caller computes in,
    so a constant left out would scale the drive by the ratio of the two."""
    names = sorted(s.name for s in expr.free_symbols)
    fn = _compile_tree(expr, {sympy.Symbol(n): i for i, n in enumerate(names)}, where)

    def derived_fn(values: dict):
        missing = [n for n in names if n not in values]
        if missing:
            raise KeyError(f"{where} reads {missing}, which the values do not hold.")
        return fn(tuple(values[n] for n in names))
    return derived_fn


def _derived_scale(name: str, unit, want, derived: dict, inputs: dict, param_names: list, constants: dict):
    """Parse and check entry point ``name``'s derived scale; return the parsed expression and its ``derived_fn``.

    The entry point must have a unit, whose dimension is ``want``; its inputs' units must be read, and an input that
    is a temperature must be declared in kelvin; the scale may name only the model's parameters, x_scale, t_scale,
    its own inputs and the constants (``constants``: name -> (value, unit)), and x_scale or t_scale not when a
    parameter takes that name; and its dimension, the parameters dimensionless, x_scale a length and t_scale a time,
    must be ``want``.

    An input is read from the bounds file as it stands, in the cell's units, so its declared unit must be the cell's
    for its dimension, or every drive on the entry point is off by the ratio, or the offset, between the two. A
    cell's temperature is always in kelvin, so a temperature declared otherwise (mK, degC) is refused here; a
    length, a time or a force is in the units file's tokens, which only a drive knows (core.drives)."""
    where = f"Derived scale of entry point '{name}'"
    if unit is None:
        raise ModelParseError(f"{where}: the entry point declares no unit, so the scale's dimension cannot be "
                              f"checked.")
    for input_name, input_unit in inputs.items():
        input_dimension = _unit_dimension(input_unit, f"The unit of input '{input_name}' of entry point '{name}'")
        if input_dimension == units.dimension(units.KELVIN) and not units.same_unit(input_unit, units.KELVIN):
            raise ModelParseError(f"{where}: its input '{input_name}' is a temperature declared in {input_unit}, but "
                                  f"the scale reads it from the bounds file as it stands, and a bounds file gives a "
                                  f"temperature in kelvin; declare it in {units.KELVIN}.")
    text = str(derived.get("expr", ""))
    named = identifiers(text.replace("^", "**"))
    for scale_name, (what, _) in _SCALES.items():
        if scale_name in named and scale_name in param_names:
            raise ModelParseError(f"{where}: '{scale_name}' is both a parameter of the model and {what}, so the "
                                  f"scale cannot tell which it names; rename the parameter.")
    known = set(param_names) | set(_SCALES) | set(inputs) | set(constants)
    unknown = sorted({n for n in named if n not in known and n not in _FUNCS and n not in _CONSTANTS})
    if unknown:
        raise ModelParseError(f"{where}: unknown name(s) {unknown}; a derived scale may name only the model's "
                              f"parameters, x_scale, t_scale, its own inputs and the constants.")
    scale_dict = {n: sympy.Symbol(n) for n in known}
    scale_dict.update({n: cls for n, (cls, _, _) in _FUNCS.items()})
    scale_dict.update(_CONSTANTS)
    expr = _parse_one(text, where, scale_dict)
    stray = {str(s) for s in expr.free_symbols} - known
    if stray:
        raise ModelParseError(f"{where}: unknown symbol(s) {sorted(stray)}.")
    symbol_units = {n: None for n in param_names}
    symbol_units.update({n: u for n, (_, u) in _SCALES.items()})
    symbol_units.update(inputs)
    symbol_units.update({n: u for n, (_, u) in constants.items()})
    try:
        got = units.expression_dimension(expr, symbol_units)
    except ValueError as e:
        raise ModelParseError(f"{where}: {e}") from e
    if got != want:
        raise ModelParseError(f"{where}: '{text}' has the dimension {got}, but the entry point's unit, {unit}, has "
                              f"the dimension {want}.")
    return expr, _derived_function(expr, where)


def parse_user_model(variables: list, intermediates=(), entry_points=(), constants=None) -> CompiledUserModel:
    """Compile a model's texts, in the model file's shapes, into a CompiledUserModel.

    ``variables`` is ``[{name, drift, D}, ...]`` in declared order; ``intermediates`` is ``[{name, expr}, ...]``;
    ``entry_points`` is ``[{name, unit?, scale?, derived?}, ...]``, a ``derived`` being ``{expr, inputs}`` with
    ``inputs`` mapping a name to its unit; ``constants`` maps a name to ``{value, unit}``. A caller that passes
    ``variables`` alone compiles what it always compiled.

    Every identifier that is not a declared name (or a whitelisted function/constant) is a PARAMETER, ordered by
    first appearance in the variables' texts (each drift, then its D, in declared order) and then in the
    intermediates' expressions, in their order. D MAY reference state variables, itself or through the
    intermediates it names: if any does, the model has multiplicative (state-dependent) noise and
    ``state_dep_noise`` is set, so g(x) = sqrt(2 D(x)) is evaluated at each step's state; otherwise D is a constant
    amplitude.

    A name means one thing: it names one variable, intermediate, entry point, scale, input or constant, or one
    parameter, and x_scale and t_scale stay the two scales' (a variable or a parameter may take them, as always).
    Several entry points may share a scale, or an input of their derived scales, when they declare it alike: a
    scale with the same unit and the same derived form (the same expression and inputs, or none), an input with the
    same unit.
    An intermediate reads only the state, the parameters and the intermediates listed before it, so that no cycle
    can be written, and is read by a drift, a noise strength or an intermediate after it that is read itself, so
    that none changes nothing. An entry point appears only in drifts and in one at least, and a constant only in
    derived scales and in one at least. A derived scale names only the parameters, x_scale, t_scale, its own inputs
    and the constants, and must have the dimension of its entry point's unit, with the parameters dimensionless,
    x_scale a length and t_scale a time: a scale of the wrong dimension would divide every drive by the wrong
    amount; an input of it that is a temperature is declared in kelvin, the unit a bounds file gives one in. Each
    refusal is a ModelParseError naming the names at fault.
    """
    if not variables:
        raise ModelParseError("Declare at least one state variable.")
    var_names = [str(v.get("name", "")).strip() for v in variables]
    for name in var_names:
        if not _NAME_RE.match(name):
            raise ModelParseError(f"'{name}' is not a valid variable name (letters/digits/_, no leading _ or digit).")
        if name in RESERVED_NAMES:
            raise ModelParseError(f"'{name}' is reserved and cannot be a variable name.")
    if len(set(var_names)) != len(var_names):
        raise ModelParseError("Variable names must be unique.")

    inter_names = [str(item.get("name", "")).strip() for item in intermediates]
    inter_texts = [str(item.get("expr", "")) for item in intermediates]
    entries = list(entry_points)
    entry_names = [str(entry.get("name", "")).strip() for entry in entries]
    declared_constants = {str(name).strip(): spec for name, spec in (constants or {}).items()}

    # Every declared name, with what it names, so that a name used for two things is refused with both its uses. A
    # scale, or an input of a derived scale, is the one kind several entry points may share: the first to declare
    # it claims the name, and each later one must declare it alike (an input below, a scale once it is parsed).
    roles = {name: "a variable" for name in var_names}
    shared_kind: dict = {}                                     # a shared name -> "scale" or "input"

    def claim(name: str, role: str, kind: str | None = None) -> None:
        if kind is not None and shared_kind.get(name) == kind:
            return
        _check_name(name, role)
        if name in roles:
            raise ModelParseError(f"'{name}' is used twice: as {roles[name]} and as {role}.")
        roles[name] = role
        if kind is not None:
            shared_kind[name] = kind

    for name in inter_names:
        claim(name, "an intermediate")
    entry_scales, entry_inputs, input_first = [], [], {}
    for entry, name in zip(entries, entry_names):
        claim(name, "an entry point")
        scale = entry.get("scale")
        scale = None if scale is None else str(scale).strip()
        if scale is not None:
            claim(scale, f"the scale of entry point '{name}'", "scale")
        inputs = {str(k).strip(): str(u).strip()
                  for k, u in ((entry.get("derived") or {}).get("inputs") or {}).items()}
        for input_name, input_unit in inputs.items():
            claim(input_name, f"an input of the derived scale of entry point '{name}'", "input")
            first, first_unit = input_first.setdefault(input_name, (name, input_unit))
            if first_unit != input_unit:
                raise ModelParseError(f"The input '{input_name}' is given the unit {first_unit} by entry point "
                                      f"'{first}' and {input_unit} by entry point '{name}'; entry points that share "
                                      f"an input must give it the same unit.")
        entry_scales.append(scale)
        entry_inputs.append(inputs)
    for name in declared_constants:
        claim(name, "a constant")

    # Parameter discovery in text order (numeric literals pre-stripped): drift then D, per variable, then each
    # intermediate's expression, in its order. Each text is checked here for the names it may not use.
    entry_set = set(entry_names)
    inter_position = {name: m for m, name in enumerate(inter_names)}
    param_names: list[str] = []

    def discover(text, where: str, kind: str, position: int | None = None) -> None:
        for ident in identifiers(str(text).replace("^", "**")):
            if ident in var_names or ident in param_names:
                continue
            if ident in inter_position:
                if position is not None and inter_position[ident] >= position:
                    which = "itself" if inter_position[ident] == position else "which is listed after it"
                    raise ModelParseError(f"{where} names '{ident}', {which}; an intermediate may use only the "
                                          f"variables, the parameters and the intermediates listed before it.")
                continue
            if ident in entry_set:
                if kind != "drift":
                    raise ModelParseError(f"{where}: '{ident}' is an entry point, and an entry point may appear "
                                          f"only in a drift.")
                continue
            if ident in declared_constants:
                raise ModelParseError(f"{where}: '{ident}' is a constant, and a constant may appear only in a "
                                      f"derived scale.")
            if ident in _GLOBAL_DICT:
                raise ModelParseError(f"'{ident}' is a reserved name and cannot be a parameter.")
            if ident in RESERVED_NAMES:
                continue                                       # functions/constants, not parameters
            if not _NAME_RE.match(ident):
                raise ModelParseError(f"'{ident}' is not a valid parameter name.")
            if ident in roles:                                 # a scale or an input, whose name it would take
                raise ModelParseError(f"'{ident}' is used twice: as {roles[ident]} and as a parameter, in {where}.")
            param_names.append(ident)

    for v, name in zip(variables, var_names):
        discover(v.get("drift", ""), f"d{name}/dt", "drift")
        discover(v.get("D", "0"), f"D of {name}", "noise")
    for m, (name, text) in enumerate(zip(inter_names, inter_texts)):
        discover(text, f"Intermediate '{name}'", "intermediate", m)

    state_syms = [sympy.Symbol(n) for n in var_names]
    param_syms = [sympy.Symbol(n) for n in param_names]
    entry_syms = [sympy.Symbol(n) for n in entry_names]
    inter_syms = [sympy.Symbol(n) for n in inter_names]
    local_dict = {n: s for n, s in zip(var_names, state_syms)}
    local_dict.update({n: s for n, s in zip(param_names, param_syms)})
    local_dict.update({n: s for n, s in zip(entry_names, entry_syms)})
    local_dict.update({n: s for n, s in zip(inter_names, inter_syms)})
    local_dict.update({n: cls for n, (cls, _, _) in _FUNCS.items()})
    local_dict.update(_CONSTANTS)
    in_noise = set(state_syms) | set(param_syms) | set(inter_syms)     # what a D may read
    in_drift = in_noise | set(entry_syms)                               # and a drift, the drive besides

    # Pass 1 -- parse + validate every expression (so the used-symbol set is known before indices
    # are frozen: a discovered name the tokenizer never emits as a Symbol must not become a column).
    drift_exprs, diff_exprs, inter_exprs = [], [], []
    used: set = set()
    for v, name in zip(variables, var_names):
        where_d = f"d{name}/dt"
        expr = _parse_one(str(v.get("drift", "")), where_d, local_dict)
        stray = expr.free_symbols - in_drift
        if stray:
            raise ModelParseError(f"{where_d}: unknown symbol(s) {sorted(map(str, stray))}.")
        drift_exprs.append(expr)
        used |= expr.free_symbols

        where_n = f"D of {name}"
        d_expr = _parse_one(str(v.get("D", "0") or "0"), where_n, local_dict)
        stray = d_expr.free_symbols - in_noise
        if stray:
            raise ModelParseError(f"{where_n}: unknown symbol(s) {sorted(map(str, stray))}.")
        diff_exprs.append(d_expr)
        used |= d_expr.free_symbols
    for m, (name, text) in enumerate(zip(inter_names, inter_texts)):
        where_i = f"Intermediate '{name}'"
        expr = _parse_one(text, where_i, local_dict)
        stray = expr.free_symbols - (set(state_syms) | set(param_syms) | set(inter_syms[:m]))
        if stray:
            raise ModelParseError(f"{where_i}: unknown symbol(s) {sorted(map(str, stray))}.")
        inter_exprs.append(expr)
        used |= expr.free_symbols

    # An intermediate that no drift, no noise strength and no intermediate listed after it reads, directly or through
    # another, would change nothing, and a parameter it alone names would still be a column of the bounds file, which
    # a training would infer to no purpose. Each intermediate can be read only by the texts and by those after it, so
    # a walk from the last to the first finds every one that is read, each adding what it reads itself.
    read_by_model = set().union(*(expr.free_symbols for expr in drift_exprs + diff_exprs))
    for sym, expr in zip(reversed(inter_syms), reversed(inter_exprs)):
        if sym in read_by_model:
            read_by_model |= expr.free_symbols
    unread = [f"'{name}'" for name, sym in zip(inter_names, inter_syms) if sym not in read_by_model]
    if unread:
        several = len(unread) > 1
        listed = ", ".join(unread[:-1]) + " and " + unread[-1] if several else unread[0]
        raise ModelParseError(f"Intermediate{'s' if several else ''} {listed} {'are' if several else 'is'} read by no "
                              f"drift and no noise strength, directly or through another intermediate; an "
                              f"intermediate that nothing reads changes nothing, and a parameter it alone names would "
                              f"be inferred to no purpose.")

    # Keep only parameters the parsed expressions actually reference: this drops any phantom the
    # literal-stripping missed AND unused typo-parameters, keeping the positional contract honest.
    param_syms = [s for s in param_syms if s in used]
    param_names = [str(s) for s in param_syms]

    # An entry point no parsed drift reads (one never named, or one that cancels out) would drop its drive.
    read_by_drifts = set().union(*(expr.free_symbols for expr in drift_exprs))
    for name, sym in zip(entry_names, entry_syms):
        if sym not in read_by_drifts:
            raise ModelParseError(f"Entry point '{name}' appears in no drift; a drive enters the model only where "
                                  f"a drift names its entry point.")

    compiled_constants = {}
    for name, spec in declared_constants.items():
        _unit_dimension(spec.get("unit"), f"The unit of constant '{name}'")
        compiled_constants[name] = (float(spec.get("value")), str(spec.get("unit")))

    compiled_entries, read_by_scales, scale_first = [], set(), {}
    for entry, name, scale, inputs in zip(entries, entry_names, entry_scales, entry_inputs):
        unit = entry.get("unit")
        want = None if unit is None else _unit_dimension(unit, f"The unit of entry point '{name}'")
        expr = derived_fn = None
        if entry.get("derived"):
            expr, derived_fn = _derived_scale(name, unit, want, entry["derived"], inputs, param_names,
                                              compiled_constants)
            read_by_scales |= {str(s) for s in expr.free_symbols}
        if scale is not None:
            # A shared scale is one column of the box, or one derived value, for every entry point that names it,
            # so each must declare it as the first did: the same unit and the same derived form, or none.
            declared = (None if unit is None else str(unit).strip(), expr, inputs)
            first, first_declared = scale_first.setdefault(scale, (name, declared))
            if declared != first_declared:
                raise ModelParseError(f"The scale '{scale}' is declared by entry point '{first}' and otherwise by "
                                      f"entry point '{name}'; entry points that share a scale must give it the same "
                                      f"unit and the same derived form (the same expression and inputs, or none).")
        compiled_entries.append(EntryPoint(name=name, unit=unit, scale=scale, derived=expr, inputs=inputs,
                                           derived_fn=derived_fn))
    for name in compiled_constants:
        if name not in read_by_scales:
            raise ModelParseError(f"Constant '{name}' appears in no derived scale, and a constant may appear only "
                                  f"in one.")

    # Multiplicative noise iff any diffusion expression references a state variable, and the plain step iff some
    # variable's references that variable itself -- each read through the intermediates it names, with every
    # intermediate written out in its place, in declared order, so that each written-out form holds no other.
    written_out: dict = {}
    for sym, expr in zip(inter_syms, inter_exprs):
        written_out[sym] = expr.xreplace(written_out)
    diff_read = [d.xreplace(written_out) for d in diff_exprs]
    state_dep_noise = any(bool(d.free_symbols & set(state_syms)) for d in diff_read)
    self_dependent_noise = any(sym in d.free_symbols for sym, d in zip(state_syms, diff_read))

    # Pass 2 -- compile against the final argument layout: states, used params, entry points, intermediates.
    arg_index = {s: i for i, s in enumerate(state_syms + param_syms + entry_syms + inter_syms)}
    inter_fns = [_compile_tree(expr, arg_index, f"Intermediate '{name}'")
                 for name, expr in zip(inter_names, inter_exprs)]
    drift_fns = [_compile_tree(expr, arg_index, f"d{name}/dt")
                 for name, expr in zip(var_names, drift_exprs)]
    # An additive noise is compiled as the flag that chose it was read: written out, the parameters alone, so that it
    # takes a value at any state. As typed, its intermediates would be evaluated at the state it is handed, where one
    # that cancels out of the noise may have no value (1/x at x = 0). For a model without intermediates the noise
    # written out is the noise as typed.
    diff_fns = [_compile_tree(expr, arg_index, f"D of {name}")
                for name, expr in zip(var_names, diff_exprs if state_dep_noise else diff_read)]

    return CompiledUserModel(var_names=var_names, param_names=param_names,
                             drift_fns=drift_fns, diff_fns=diff_fns, state_dep_noise=state_dep_noise,
                             drift_exprs=drift_exprs, diff_exprs=diff_exprs,
                             self_dependent_noise=self_dependent_noise,
                             intermediate_names=inter_names, intermediate_exprs=inter_exprs,
                             intermediate_fns=inter_fns, entry_points=compiled_entries,
                             constants=compiled_constants)


# ── a recorded channel ───────────────────────────────────────────────────────
#: A recorded channel's expression over a whole trajectory, as ``compile_channel`` makes it: ``fn(states, params)``,
#: the states (rows, the model's variables, frames) and the parameters (rows, the model's parameters), returns
#: (rows, frames).
ChannelFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]

# The rule every refusal of a name in a channel's expression ends on.
_CHANNEL_NAMES = "may name only the model's variables, intermediates and parameters"


def compile_channel(compiled: CompiledUserModel, name: str, expr: str) -> ChannelFn:
    """Compile ``expr``, the expression of the recorded channel ``name``, over ``compiled``'s names into a function of a
    whole simulated trajectory.

    A channel is computed from the trajectory and the parameters alone, without the drive, in the model's own units,
    its scale giving it a unit afterwards. Its expression is parsed as the model's own texts are, against the same
    whitelist, and may name only the model's variables, intermediates and parameters besides the whitelist's functions
    and pi: an entry point, a constant, x_scale, t_scale or any other name is refused, read in the text as typed, so
    that one the expression cancels out is refused all the same. An expression that needs an intermediate reading an
    entry point is refused too (the compiler never lets an intermediate read one), since the function is handed no
    drive. Each refusal, the parser's own among them, is a ModelParseError keyed to the experiment; it names the
    channel, and the name at fault where there is one.

    The function takes ``states``, (rows, the model's variables, frames), and ``params``, (rows, the model's
    parameters), each in the model's order and non-dimensional, as a simulation takes and returns them; a parameter is
    read as a column, (rows, 1), its row's value at every frame. It computes the intermediates the channel needs, those
    its expression names and those they name in turn, and no others, in their declared order, elementwise over the
    trajectory, by the model's own compiled functions, as a step computes them. It returns (rows, frames) in the states'
    dtype and on their device, the parameters taken to them first; a channel of the
    parameters alone, or of a number, holds its row's value at every frame. Nothing is copied that need not be: a
    channel of one variable is a view of that variable's row of ``states``, and one of a parameter a view of its column
    of ``params`` spread over the frames, so a caller that writes into a result copies it first. States or parameters
    of another shape are a ValueError, a caller's mistake rather than a refusal."""
    where = f"Channel '{name}'"

    def refused(message: str) -> ModelParseError:
        return ModelParseError(message, field="experiment")

    model_names = compiled.var_names + compiled.param_names + compiled.intermediate_names
    local_dict = {n: sympy.Symbol(n) for n in model_names}
    local_dict.update({n: cls for n, (cls, _, _) in _FUNCS.items()})
    local_dict.update(_CONSTANTS)
    try:
        parsed = _parse_one(expr, where, local_dict)
    except ModelParseError as e:
        raise refused(e.message) from e

    for ident in identifiers(expr.replace("^", "**")):
        if ident in _SCALES:
            raise refused(f"{where} names '{ident}', {_SCALES[ident][0]}, but a channel's expression is in the "
                          f"model's own units, the channel's scale giving it a unit, and {_CHANNEL_NAMES}.")
        if ident in model_names or ident in _FUNCS or ident in _CONSTANTS:
            continue
        if ident in compiled.entry_names:
            raise refused(f"{where} names '{ident}', an entry point of the model, but a channel is computed without "
                          f"the drive, and its expression {_CHANNEL_NAMES}.")
        if ident in compiled.constants:
            raise refused(f"{where} names '{ident}', a constant of the model, which only a derived scale may name; a "
                          f"channel's expression {_CHANNEL_NAMES}.")
        raise refused(f"{where} names '{ident}', which is not a variable, an intermediate or a parameter of the "
                      f"model; a channel's expression may name only those.")

    # The intermediates the channel needs: those it names and those they name in turn. Each reads only those listed
    # before it, so a walk from the last to the first finds every one, each adding what it reads itself.
    inter_syms = [sympy.Symbol(n) for n in compiled.intermediate_names]
    needed = set(parsed.free_symbols)
    for sym, inter_expr in zip(reversed(inter_syms), reversed(compiled.intermediate_exprs)):
        if sym in needed:
            needed |= inter_expr.free_symbols
    for inter_name, sym, inter_expr in zip(compiled.intermediate_names, inter_syms, compiled.intermediate_exprs):
        entries = [entry for entry in compiled.entry_names if sympy.Symbol(entry) in inter_expr.free_symbols]
        if sym in needed and entries:
            raise refused(f"{where} needs the intermediate '{inter_name}', which reads the entry point '{entries[0]}', "
                          f"but a channel is computed without the drive, so it may need no entry point, even "
                          f"through an intermediate.")
    computed = [sym in needed for sym in inter_syms]

    # The model's own argument layout, (*states, *params, *entries, *intermediates), which its intermediates' functions
    # read by position: each entry point's place holds nothing, and so does each intermediate the channel does not need.
    layout = compiled.var_names + compiled.param_names + compiled.entry_names + compiled.intermediate_names
    try:
        fn = _compile_tree(parsed, {sympy.Symbol(n): i for i, n in enumerate(layout)}, where)
    except ModelParseError as e:
        raise refused(e.message) from e
    var_names, param_names = list(compiled.var_names), list(compiled.param_names)
    inter_fns = list(compiled.intermediate_fns)
    no_drive = (None,) * len(compiled.entry_points)

    def channel(states: torch.Tensor, params: torch.Tensor) -> torch.Tensor:
        if states.dim() != 3 or states.shape[1] != len(var_names):
            raise ValueError(f"{where} reads states of shape (rows, {len(var_names)}, frames), the variables "
                             f"{var_names} in the middle; got {tuple(states.shape)}.")
        rows, frames = states.shape[0], states.shape[2]
        if tuple(params.shape) != (rows, len(param_names)):
            raise ValueError(f"{where} reads parameters of shape ({rows}, {len(param_names)}), one row of "
                             f"{param_names} for each row of the states; got {tuple(params.shape)}.")
        params = params.to(dtype=states.dtype, device=states.device)
        args = torch.unbind(states, dim=1) + torch.unbind(params.unsqueeze(-1), dim=1) + no_drive
        for inter_fn, wanted in zip(inter_fns, computed):
            args = args + (inter_fn(args) if wanted else None,)
        value = fn(args)
        if not torch.is_tensor(value):
            return torch.full((rows, frames), float(value), dtype=states.dtype, device=states.device)
        return value.expand(rows, frames)

    return channel


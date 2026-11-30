"""A typed model printed as C, for the fused simulator: the model's drifts, noise amplitudes, intermediates and recorded
channels written as two functions in single precision, which a kernel compiled at run time calls, on the card through
NVIDIA's runtime compiler (core.Solvers.nvrtc) and on the processor through a C compiler, from the same printed text.

THE ARITHMETIC is today's compiled step's, the TorchScript step today's simulator integrates on the card, written from
``user_model._step_sources``: each expression in the form that step computes, with each intermediate whose value is a
number written into its readers as the step writes it, and a noise strength that is a number doubled as Python float
arithmetic, in double, as the step doubles it; each form computed in single precision as ``_compile_tree``'s closure
of it computes it on float32 tensors on the card. That equals the model's own closures, which read an intermediate as
its own value, wherever writing a number in changes no rounding, as in every shipped model. It may differ from them,
and a channel from ``compile_channel``'s, by float32 rounding where a number intermediate joins a run of numbers once
written in (sympy merges it into the run, which is folded in double, where the closures meet it after a tensor); and
the amplitude of a noise strength that is a number below float32's smallest normal number differs from theirs, which
double its float32.

THE PRINTER (``print_c``) is the sibling of ``user_model._print_torch`` over exactly its node set, and prints one
expression as ``user_model._compile_tree``'s closure of it computes on float32 tensors:
  * a number prints as a literal (``f32_literal``): the nearest float32 to its double, which is what torch rounds a
    Python float to where it meets a float32 tensor, written by its shortest decimal that reads back as that float32,
    with an f suffix. A number with no value in single precision (infinite, not a number, past float32's largest, or an
    expression of numbers that has no finite real value) is refused before anything is spent, keyed to the model, or to
    the experiment when it stands in a recorded channel;
  * a symbol prints as its slot, x{j} for a variable, p{k} for a parameter, f{k} for an entry point's drive and i{m}
    for an intermediate, never as the name the user typed, which may be any identifier, a word of C among them;
  * a sum or a product folds left to right, as the closures fold it. A leading run of numbers is folded first, in
    double, as the closures' accumulator is a Python float while its terms are numbers, and rounded to float32 once,
    where it meets the first tensor; a number after the first tensor is rounded on its own;
  * a power of a number exponent takes torch's own rule for that exponent: 0 gives 1 and 1 the base; 0.5, -0.5 and -1,
    tested on the double, the square root, its reciprocal and the reciprocal; 2, 3 and -2, tested once rounded to
    float32, a square, a cube and one over the square; any other exponent powf. A symbol exponent, or a number base,
    powf;
  * a whitelisted function prints as its float function: Abs as fabsf, and sign as torch's (0 < a) - (a < 0), so that
    the sign of 0 and of NaN is 0.

THE MODEL'S SOURCE (``model_source``) holds two functions over float pointers:
  prism_eval(x, f, p, dx, g, dd, im)   from the state x, the drive f (one channel for each entry point, or for each
      variable when the model declares none) and the parameters p: each drift into dx, each noise amplitude into g, and,
      when dd and im are not null, each noise strength as typed into dd and each intermediate into im;
  prism_channels(x, p, ch)             each recorded channel into ch, from the state and the parameters alone.
Each intermediate is computed once, in declared order, before the expressions that read it; one whose value is a number
is folded into the expressions that read it, as the compiled step folds it. A channel computes only the
intermediates it needs. A model without entry points adds each variable's drive after its drift, and a model with entry
points anchors a drift that is a number with + 0, as the compiled step does. The noise law is the compiled step's:
g = sqrt(2 D + 0), and sqrt(max(2 D + 0, 0)), NaN kept, for a model whose noise reads its state; a strength that is a
number is doubled in double and rounded once, as the step doubles it.

THE PRELUDE. The printed text is C that compiles both as CUDA C++ under NVRTC and as plain C: nothing C++ alone has, and
every qualifier and helper a target spells its own way named, for a prelude to define. A target's prelude, placed
before the model's source, defines
  PRISM_FN               the qualifier of the two functions: on the card a device function, inlined; on the processor
                         static inline;
  prism_sq, prism_cube   b * b and b * b * b, each a function of one float, so that its argument is evaluated once;
  prism_sign             (float)((0 < a) - (a < 0)), a function of one float;
  rsqrtf                 one over the square root: the card's own function, which C's maths library lacks;
and the printed text calls C's float functions besides (sqrtf, powf, fabsf, fmaxf, isnan, sinf, cosf, tanf, asinf,
acosf, atanf, sinhf, coshf, tanhf, expf, logf), which the card has built in and a C compiler takes from math.h.
``CARD_PRELUDE`` is the card's.
"""
import math

import numpy as np
import sympy

from core.Models.user_model import (_CONSTANTS, _FUNCS, CompiledUserModel, ModelParseError, _compile_tree, _parse_one,
                                    compile_channel)

#: The card's prelude: the definitions the printed text needs that the card does not have built in.
CARD_PRELUDE = """\
#define PRISM_FN __device__ __forceinline__
PRISM_FN float prism_sq(float b) { return b * b; }
PRISM_FN float prism_cube(float b) { return b * b * b; }
PRISM_FN float prism_sign(float a) { return (float)((0.0f < a) - (a < 0.0f)); }
"""

# Each whitelisted function, by the name of the node the parser makes of it, and the float function torch's kernel calls
# for it on the card. The whitelist's sqrt makes a power and its abs an Abs, so neither is a node of its own.
_C_FUNCS = {"sin": "sinf", "cos": "cosf", "tan": "tanf", "asin": "asinf", "acos": "acosf", "atan": "atanf",
            "sinh": "sinhf", "cosh": "coshf", "tanh": "tanhf", "exp": "expf", "log": "logf", "Abs": "fabsf",
            "sign": "prism_sign"}


def _single(value: float) -> np.float32:
    """The nearest float32 to ``value``; past float32's largest, infinity, without numpy's warning."""
    with np.errstate(over="ignore"):
        return np.float32(value)


def f32_literal(value: float) -> str:
    """The C literal of ``value`` as torch rounds a Python float scalar into a float32 kernel: the nearest float32 to
    the double, printed by its shortest decimal that reads back as that float32 (numpy's own), with an f suffix, and a
    negative one in parentheses so that it stands as one operand wherever it is placed. A value that is not finite, or
    whose float32 is not, has no value in single precision and is refused, keyed to the model."""
    value = float(value)
    if not math.isfinite(value):
        raise ModelParseError(f"The constant {value!r} is not a finite number, so the model has no value with it.",
                              field="model")
    single = _single(value)
    if not np.isfinite(single):
        raise ModelParseError(f"The constant {value!r} is past the largest number single precision holds (about "
                              f"3.4e38), in which the model is computed.", field="model")
    text = f"{single!s}f"
    return f"({text})" if text.startswith("-") else text


def _value(expr: sympy.Expr) -> float:
    """A number's value as the closures compute it: ``_compile_tree``'s double arithmetic, in its order (pi as math.pi,
    a function of a number by Python's math module). One with no real value there (a logarithm of 0, a division by 0,
    an overflow, an even root of a negative number, or a form the closures cannot compute at all) is refused, keyed to
    the model."""
    try:
        return float(_compile_tree(expr, {}, "A constant")(()))
    except (ArithmeticError, ValueError, TypeError) as e:
        raise ModelParseError(f"The constant {expr} has no finite real value.", field="model") from e


def print_c(expr: sympy.Expr, name_src: dict[str, str]) -> str:
    """The C source of ``expr`` in single precision, computing what ``_compile_tree``'s closure computes on float32
    tensors (the module's docstring gives the rules), each symbol written as ``name_src`` maps its name. Every result is
    one operand (a literal, a slot, a call, or a parenthesised sum, product or quotient), so that it can be placed
    anywhere without regard to precedence."""
    if expr.is_number:
        return f32_literal(_value(expr))
    if isinstance(expr, sympy.Symbol):
        return name_src[expr.name]
    if isinstance(expr, (sympy.Add, sympy.Mul)):
        add = isinstance(expr, sympy.Add)
        args = list(expr.args)
        run = 0
        while args[run].is_number:                       # the whole is no number, so some term ends the run
            run += 1
        parts = []
        if run:
            acc = _value(args[0])
            for arg in args[1:run]:
                acc = acc + _value(arg) if add else acc * _value(arg)
            parts.append(f32_literal(acc))
        parts += [print_c(arg, name_src) for arg in args[run:]]
        return "(" + (" + " if add else " * ").join(parts) + ")"
    if isinstance(expr, sympy.Pow):
        base = print_c(expr.base, name_src)
        if not expr.exp.is_number:
            return f"powf({base}, {print_c(expr.exp, name_src)})"
        exponent = _value(expr.exp)
        if exponent == 0.0:
            return "1.0f"
        if exponent == 1.0:
            return base
        if exponent == 0.5:
            return f"sqrtf({base})"
        if exponent == -0.5:
            return f"rsqrtf({base})"
        if exponent == -1.0:
            return f"(1.0f / {base})"
        rounded = float(_single(exponent))
        if rounded == 2.0:
            return f"prism_sq({base})"
        if rounded == 3.0:
            return f"prism_cube({base})"
        if rounded == -2.0:
            return f"(1.0f / prism_sq({base}))"
        return f"powf({base}, {f32_literal(exponent)})"
    if isinstance(expr, sympy.Function) and expr.func.__name__ in _C_FUNCS:
        return f"{_C_FUNCS[expr.func.__name__]}({print_c(expr.args[0], name_src)})"
    raise ModelParseError(f"The expression '{expr}' cannot be written as C.", field="model")


def channel_exprs(compiled: CompiledUserModel, channels: list[tuple[str, str]]) -> list[sympy.Expr]:
    """Each recorded channel's expression, ``channels`` being (name, expression) pairs, parsed as ``compile_channel``
    parses it, after ``compile_channel`` has refused whatever it refuses, keyed to the experiment."""
    local = {name: sympy.Symbol(name)
             for name in compiled.var_names + compiled.param_names + compiled.intermediate_names}
    local.update({name: cls for name, (cls, _, _) in _FUNCS.items()})
    local.update(_CONSTANTS)
    exprs = []
    for name, text in channels:
        compile_channel(compiled, name, text)
        exprs.append(_parse_one(text, f"Channel '{name}'", local))
    return exprs


def _numbers(compiled: CompiledUserModel) -> dict:
    """The intermediates whose value is a number, by symbol, each folded as the compiled step folds it: one that reads
    nothing, or only intermediates that are numbers themselves, is the number it is."""
    numbers: dict = {}
    for name, expr in zip(compiled.intermediate_names, compiled.intermediate_exprs):
        folded = expr.xreplace(numbers)
        if folded.is_number:
            numbers[sympy.Symbol(name)] = folded
    return numbers


def _printed(expr: sympy.Expr, name_src: dict[str, str], where: str, field: str = "model") -> str:
    """``print_c`` of ``expr``, a refusal naming ``where`` the expression stands and keyed to ``field``."""
    try:
        return print_c(expr, name_src)
    except ModelParseError as e:
        raise ModelParseError(f"{where}: {e.message}", field=field) from e


def _doubled(strength: sympy.Expr) -> str:
    """Twice the noise strength ``strength``, the printed ``_d``, as the compiled step computes it. A strength that is a
    number the step doubles as Python float arithmetic, in double, and rounds once to float32, which below float32's
    smallest normal number differs from twice its float32. Past float32's largest both are infinite, so there, as for
    a strength that is no number, the product is printed for the target to compute."""
    if strength.is_number:
        doubled = 2.0 * _value(strength)
        if np.isfinite(_single(doubled)):
            return f32_literal(doubled)
    return "2.0f * _d"


def _slot_lines(compiled: CompiledUserModel, exprs: list, *, entries: bool) -> list[str]:
    """The lines that read into its slot each variable, parameter and (with ``entries``) entry point's drive that
    ``exprs`` read, in slot order."""
    read = set().union(*(expr.free_symbols for expr in exprs))
    lines = [f"  const float x{j} = _x[{j}];" for j, name in enumerate(compiled.var_names)
             if sympy.Symbol(name) in read]
    lines += [f"  const float p{k} = _p[{k}];" for k, name in enumerate(compiled.param_names)
              if sympy.Symbol(name) in read]
    if entries:
        lines += [f"  const float f{k} = _f[{k}];" for k, name in enumerate(compiled.entry_names)
                  if sympy.Symbol(name) in read]
    return lines


def model_source(compiled: CompiledUserModel, channels: list[tuple[str, str]]) -> str:
    """The C source of ``compiled``'s two functions, ``prism_eval`` and ``prism_channels``, recording ``channels``
    ((name, expression) pairs, in their order), as the module's docstring describes them; target-neutral C, for a
    target's prelude to precede. A constant the printer refuses is refused naming the expression it stands in, keyed to
    the model, or to the experiment for a channel's (the experiment holds the channels), as is whatever
    ``compile_channel`` refuses in a channel.

    The functions' parameters and the noise's two temporaries are named with a leading underscore, which no slot has and
    no name a user types can have."""
    numbers = _numbers(compiled)
    slots = {name: f"x{j}" for j, name in enumerate(compiled.var_names)}
    slots.update({name: f"p{k}" for k, name in enumerate(compiled.param_names)})
    slots.update({name: f"f{k}" for k, name in enumerate(compiled.entry_names)})
    slots.update({name: f"i{m}" for m, name in enumerate(compiled.intermediate_names)})
    # Every expression, the channels' too, in the form the compiled step computes: each number intermediate written in,
    # where sympy merges it into a run of numbers beside it, a run then folded in double as the step folds it.
    inters = [expr.xreplace(numbers) for expr in compiled.intermediate_exprs]
    drifts = [expr.xreplace(numbers) for expr in compiled.drift_exprs]
    noises = [expr.xreplace(numbers) for expr in compiled.diff_exprs]
    traces = [expr.xreplace(numbers) for expr in channel_exprs(compiled, channels)]

    lines = ["PRISM_FN void prism_eval(const float* _x, const float* _f, const float* _p, float* _dx, float* _g, "
             "float* _dd, float* _im) {"]
    lines += _slot_lines(compiled, inters + drifts + noises, entries=True)
    for m, (name, value) in enumerate(zip(compiled.intermediate_names, inters)):
        text = _printed(value, slots, f"Intermediate '{name}'")
        lines.append(f"  const float i{m} = {text};")
        lines.append(f"  if (_im) _im[{m}] = i{m};")
    for j, (name, value) in enumerate(zip(compiled.var_names, drifts)):
        text = _printed(value, slots, f"d{name}/dt")
        if compiled.implicit_drive:
            lines.append(f"  _dx[{j}] = {text} + _f[{j}];")
        elif value.is_number:
            lines.append(f"  _dx[{j}] = {text} + 0.0f;")
        else:
            lines.append(f"  _dx[{j}] = {text};")
    amplitude = "sqrtf(isnan(_v) ? _v : fmaxf(_v, 0.0f))" if compiled.state_dep_noise else "sqrtf(_v)"
    for j, (name, value) in enumerate(zip(compiled.var_names, noises)):
        text = _printed(value, slots, f"D of {name}")
        lines.append(f"  {{ const float _d = {text}; const float _v = {_doubled(value)} + 0.0f;")
        lines.append(f"    if (_dd) _dd[{j}] = _d; _g[{j}] = {amplitude}; }}")
    lines.append("}")

    # A channel needs the intermediates it reads and those they read in turn; each reads only those before it, so a
    # walk from the last to the first finds every one. The folded forms name no intermediate that is a number.
    inter_syms = [sympy.Symbol(name) for name in compiled.intermediate_names]
    needed = set().union(*(expr.free_symbols for expr in traces))
    for sym, value in zip(reversed(inter_syms), reversed(inters)):
        if sym in needed:
            needed |= value.free_symbols
    need = [m for m, sym in enumerate(inter_syms) if sym in needed]
    lines.append("PRISM_FN void prism_channels(const float* _x, const float* _p, float* _ch) {")
    lines += _slot_lines(compiled, [inters[m] for m in need] + traces, entries=False)
    for m in need:
        text = _printed(inters[m], slots, f"Intermediate '{compiled.intermediate_names[m]}'")
        lines.append(f"  const float i{m} = {text};")
    for c, ((name, _), value) in enumerate(zip(channels, traces)):
        text = _printed(value, slots, f"Channel '{name}'", field="experiment")
        lines.append(f"  _ch[{c}] = {text};")
    lines.append("}")
    return "\n".join(lines) + "\n"

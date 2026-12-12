"""The fused simulator for typed models: every recording of a call simulated by one thread of one kernel, generated from
the model's grammar and compiled at run time, on the card through NVIDIA's runtime compiler (core.Solvers.nvrtc).

ONE THREAD A RECORDING. A thread reads its row's parameters into registers, its start, its drive's settings and its
row's recorded step, and runs the whole record clock (core/SBI/clock.py) in registers: the settling, ``n_transient``
steps of ``transient_step``, then ``stride`` steps of its row's ``step`` before each frame after the first, and no step
past the last frame (today's solver integrates ``stride - 1`` more, which no frame keeps). At each frame it writes each
recorded channel, ``scale * value + offset`` for its row plus its measurement noise, and the drive at that fine point;
at the end, its final state. The frames are written frame-major, (frames, channels, recordings), so that the writes of
a warp are coalesced, and returned as views, (recordings, channels, frames).

THE STEPS are today's compiled steps' arithmetic, in their order of operations (``build_compiled_step`` and
``build_corrected_step``, core/Models/user_model.py):
    plain      x' = (x + f dt) + (g dW) sqdt
    corrected  e0 = (g dW) sqdt;  xp = (x + f dt) + e0;  x' = (x + (0.5 (f + f_end)) dt) + 0.5 (e0 + (g_end dW) sqdt)
with f and g the model's drift and noise amplitude as core/Models/cuda_model.py prints them, the drive read at the
step's start and, for the corrected step, at its end; the step and its square root each rounded once to single
precision from double, as ``sdeint.step_tensors`` rounds them. Compiled with the compiler's default contraction into
fused multiply-adds, as today's compiled step is fused on the card, the plain step is today's to the bit wherever the
printed expressions are the ones torch's fuser computes, as in every shipped model. A power of exactly 4 is not: the
fuser computes it as the square of a square, where the printer writes powf, as torch's own kernels compute it, and the
two round apart in the last place.

THE NOISE is Philox4x32-10, a counter-based generator, its words drawn in registers and turned into normals by
Box-Muller in single precision. The counter is four words: the fine step, counted from the settling's first; the block
of four normals within that step; the recording's global index; and the stream, 0 for the dynamics, under the call's
``key``, and 1 for the measurement noise, under ``noise_key``, its first word the frame. So a recording's normals depend
only on the key, its global index and the step, never on how a batch is split or on which recordings run beside it.
THE GLOBAL INDEX of the recording in slot ``s`` of the call's row ``r`` is ``(row0 + r) * recordings_per_row + s``: the
recordings of a row are contiguous, and a row run alone at ``row0 = k`` draws what row ``k`` of the batch draws. A
caller that makes several calls under one key (recordings of other lengths, launched apart) must give each call global
indices no other call under that key uses, or two recordings would draw the same normals. A key is two unsigned 32-bit
words, drawn from torch's processor generator (``draw_key``), so that two calls differ and restoring the generator
reproduces a call, or made from a seed (``key_from_seed``).

THE DRIVE is evaluated inline at every fine step from each recording's packed components (``pack_drive``): at each
entry point the sum of its components, in their order, divided by that entry point's scale for the row. A component's
time is counted from the first kept frame, negative through the settling, as ``FrameClock.drive_times`` counts it, and
its form is exact where today's single-precision times drift: a tone's phase is formed in cycles, from its cycles a
fine step (recorded and settling) computed in double on the host and split into a float and the float of the rest, its
product by the step's count rounded explicitly and taken with its exact error, then reduced to a fraction of a cycle,
right to about 1e-7 of a cycle while the count stays below ``MAX_FINE_STEPS``; a triangle is formed from the same
fraction; a step switches on at the first fine point at or after its onset, that point found in double on the host; and
an exponential's exponent counts from its exact onset, formed as a tone's phase is. No component and no drive is ever
skipped because an amplitude is 0. A kernel serves one drive layout, the most components a recording has at one entry
point, compiled in as a number so that each recording's settings are held in registers through its run: ``build`` gives
the spontaneous layout, which evaluates no drive at all, and a driven call launches its pack's layout, built from it
the first time a call asks for it (``with_components``).

THE TARGETS. The text a kernel is compiled from is a target's prelude, then ``template`` (the model's two functions,
the random numbers, the drive and ``prism_record``, the body of one recording, all of it C that compiles both as CUDA
C++ under NVRTC and as plain C), then the target's own entry point, over the parameters every target's takes
(``_ENTRY_PARAMETERS``), which runs ``_one_recording`` for each recording it is given: ``prism_record`` called with
that recording's global index, its own inputs (its row's parameters, its start, its drive's settings, which a
spontaneous layout never reads, and its row's channel scales and offsets) and its place in the outputs. The card's
entry point (``_card_entry``) does it one thread a recording; the processor's (core/Solvers/cpu_kernel.py) over a
slice of the recordings, a slice a thread. A target's prelude defines what core/Models/cuda_model.py asks of one
(PRISM_FN, prism_sq, prism_cube, prism_sign and rsqrtf) and
    prism_umulhi(a, b)        the high 32 bits of the 64-bit product of two unsigned 32-bit words;
    prism_mul_rn(a, b)        a * b, rounded once and never contracted into what follows it;
    prism_sub_rn(a, b)        a - b, rounded once and never contracted;
    prism_sinpi(a)            sin(pi a), its argument reduced exactly;
    prism_sincospi(a, s, c)   sin(pi a) into *s and cos(pi a) into *c, likewise;
and the template calls C's float functions besides (sqrtf, logf, expf, floorf, fmaf). ``CARD_PRELUDE`` is the card's,
on NVIDIA's intrinsics; the card's entry point runs one thread a recording, in blocks of 128. The host's work around a
launch is the same on every target (``_simulated``): the same refusals and checks, the same budget, the same result.

THE MIXED CLOCK. A kernel built with ``mixed`` runs the mixed-clock entry (``_mixed_entry``), which ``simulate_mixed``
launches: one recording a row, each at a stride and a count of frames of its own, read from two arrays of 32-bit whole
numbers beside the step it reads as today's entry does (``MixedClock``), the settling shared. Recording ``t`` of a call
is at global index ``row0 + t``, and runs exactly what today's entry runs for it in a launch of its own stride and
length at that place, with the same arguments, so that its frames, its drive and its final state are that launch's, bit
for bit. A call's outputs run over its longest recording's frames; a recording's frames past its own are never written,
and never read. Each recording is held to the fine-step guard before anything is allocated
(``refuse_mixed_past_the_guard``).

MEMORY. A call holds its outputs, its starts and its packed drive (``peak_elements``): no time segments, no buffer of
fine points and no drive tensor. Its outputs are its result, so a call is held whole, in one launch: no split inside a
call could lower what it holds. Before allocating anything, ``simulate`` checks the call against the budget the
memory planner plans against on the kernel's device (``memory.sim_memory_budget_elements``: on the card the free memory
reported, less its headroom, on the processor a fixed budget, either within the learned cap and the memory limit); over
it, the call raises an out-of-memory error that ``memory.is_oom`` recognises, naming the rows that fit, and
allocates nothing.
The split to fit is the caller's: it sizes its calls by ``rows_that_fit``, splitting a batch by rows, each call at its
rows' global place (``row0``), which changes no number, and it halves a call that meets an out-of-memory as today's
halving does. On the card, an out-of-memory in allocating a call, where the free memory was read too high, is noted in
the learned cap with the call's elements and raised; nothing else here touches that cap, which is the card's. On the
processor, torch's allocator refuses in a plain RuntimeError, which ``memory.is_oom`` does not recognise: a call's
allocation it refuses is raised as an out-of-memory error, chained from torch's own, so that a caller halves the call as
on the card, and the learned cap is left as it was, since the processor's memory says nothing about the card's.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from core import drives, experiments
from core.Models import cuda_model
from core.Models.user_model import CompiledUserModel
from core.refusals import Refusal
from core.SBI import memory
from core.SBI.clock import FrameClock
from core.Solvers import nvrtc

#: The fine steps a recording may take on either side of its first frame, exclusive: below 2^24 a count of them in
#: single precision is exact, and so is the drive's phase, to about 1e-7 of a cycle.
MAX_FINE_STEPS = 2 ** 24
#: The simulator, as the records of what it simulates name it; raised by hand when the simulated law changes, as the
#: record clock's name is (``clock.RECORD_CLOCK``).
SIMULATOR_VERSION = "fused/1"

#: A call's Philox key: two unsigned 32-bit words.
Key = tuple[int, int]


class SimulationError(RuntimeError):
    """A launch of the kernel that fails once the kernel was built and test-launched (``core.SBI.recordings``), naming
    the engine it failed on.

    Always raised ``from`` the underlying error, so the original traceback survives as ``__cause__`` and Python
    prints both. Callers that need to branch on the cause can test it directly, e.g.
    ``isinstance(err.__cause__, torch.OutOfMemoryError)``; ``memory.is_oom`` reads an out-of-memory error wrapped in
    it as one.

    Today's simulator raises an error of its own of the same name for a solver's failure
    (``core.Simulator.simulator``), kept apart from this one: importing this module would bring the drives of an
    experiment with it, which only the recordings' path may reach, and nothing catches either error by its class.
    """


_NAME = "prism_simulate"
_BLOCK = 128
# The name torch's processor allocator gives itself in the RuntimeError with which it refuses a request.
_PROCESSOR_ALLOCATOR = "DefaultCPUAllocator"
# The floats one component of a packed drive takes (``pack_drive``), and each kind's code among them; 0 is an empty
# place, which a recording with fewer components than the call's most leaves.
_WIDTH = 9
_KINDS = {"sin": 1, "triangular": 2, "step": 3, "exponential": 4}

#: The card's prelude: the printer's own (core/Models/cuda_model.py), and NVIDIA's intrinsics under the names the
#: template calls.
CARD_PRELUDE = cuda_model.CARD_PRELUDE + """\
PRISM_FN unsigned int prism_umulhi(unsigned int a, unsigned int b) { return __umulhi(a, b); }
PRISM_FN float prism_mul_rn(float a, float b) { return __fmul_rn(a, b); }
PRISM_FN float prism_sub_rn(float a, float b) { return __fsub_rn(a, b); }
PRISM_FN float prism_sinpi(float a) { return sinpif(a); }
PRISM_FN void prism_sincospi(float a, float* s, float* c) { sincospif(a, s, c); }
"""

#: The random numbers, target-neutral: Philox4x32-10, with Random123's constants, and Box-Muller.
RANDOM_SOURCE = """\
typedef unsigned int prism_u32;
typedef struct { prism_u32 x, y, z, w; } prism_u4;
/* Ten rounds of Philox4x32 on the counter c under the key (k0, k1). */
PRISM_FN prism_u4 prism_philox(prism_u4 c, prism_u32 k0, prism_u32 k1) {
  int r;
  for (r = 0; r < 10; ++r) {
    const prism_u32 hi0 = prism_umulhi(0xD2511F53u, c.x), lo0 = 0xD2511F53u * c.x;
    const prism_u32 hi1 = prism_umulhi(0xCD9E8D57u, c.z), lo1 = 0xCD9E8D57u * c.z;
    prism_u4 n;
    n.x = hi1 ^ c.y ^ k0;
    n.y = lo1;
    n.z = hi0 ^ c.w ^ k1;
    n.w = lo0;
    c = n;
    k0 += 0x9E3779B9u;
    k1 += 0xBB67AE85u;
  }
  return c;
}
/* Two normals from two words: u in (0, 1] from the first, as curand maps a word, v in (0, 2] from the second, and
   sqrt(-2 log u) times the cosine and the sine of pi v, in single precision. */
PRISM_FN void prism_box_muller(prism_u32 a, prism_u32 b, float* z0, float* z1) {
  const float u = (float)a * 2.3283064365386963e-10f + 1.1641532182693481e-10f;
  const float v = (float)b * 4.6566128730773926e-10f + 2.3283064365386963e-10f;
  const float s = sqrtf(-2.0f * logf(u));
  float sn, cs;
  prism_sincospi(v, &sn, &cs);
  *z0 = s * cs;
  *z1 = s * sn;
}
/* Four normals at the counter (step, block, recording, stream) under the key (k0, k1). */
PRISM_FN void prism_normals4(prism_u32 step, prism_u32 block, prism_u32 recording, prism_u32 stream, prism_u32 k0,
                             prism_u32 k1, float* z) {
  prism_u4 c;
  prism_u4 r;
  c.x = step;
  c.y = block;
  c.z = recording;
  c.w = stream;
  r = prism_philox(c, k0, k1);
  prism_box_muller(r.x, r.y, z, z + 1);
  prism_box_muller(r.z, r.w, z + 2, z + 3);
}
"""

#: The drive, target-neutral: a component's value at a fine step, and the drive at each entry point.
DRIVE_SOURCE = f"""\
#define PRISM_DW {_WIDTH}
/* The fraction of a cycle that n (hi + lo) cycles pass a whole number by, n a whole number below 2^24 in size: the
   product n hi rounded once, its exact error by a fused multiply-add, the product's fraction (exact for a product at or
   above 0, within 3e-8 of a cycle just below it), and the small terms added to that fraction. */
PRISM_FN float prism_cycles(float n, float hi, float lo) {{
  const float p = prism_mul_rn(n, hi);
  const float e = fmaf(n, hi, -p);
  const float r = prism_sub_rn(p, floorf(p));
  const float c = r + (e + n * lo);
  return c - floorf(c);
}}
/* (2 / pi) asin(sin(2 pi x)) at the fraction of a cycle x: a triangle from -1 to 1. */
PRISM_FN float prism_triangle(float x) {{
  if (x < 0.25f) return 4.0f * x;
  if (x < 0.75f) return 2.0f - 4.0f * x;
  return 4.0f * x - 4.0f;
}}
/* A component's value at fine step n from the first kept frame, negative through the settling, from its settings d:
   d[0] its kind and d[1] its amplitude. A tone, 1 a sine and 2 a triangle: d[2] its offset, d[3] its phase in cycles,
   d[5] and d[6] its cycles a recorded step, d[7] and d[8] its cycles a settling step, each pair a float and the float
   of the rest. A step, 3: d[2] the first fine step at or after its onset. An exponential, 4: d[2] likewise, d[3] and
   d[4] its onset over its time constant, d[5] to d[8] a recorded and a settling step over its time constant, each
   times its sign. */
PRISM_FN float prism_component(const float* d, int n) {{
  const int kind = (int)d[0];
  const float fn = (float)n;
  const float hi = n > 0 ? d[5] : d[7];
  const float lo = n > 0 ? d[6] : d[8];
  if (kind == 1 || kind == 2) {{
    float x = prism_cycles(fn, hi, lo) + d[3];
    x = x - floorf(x);
    return d[1] * (kind == 1 ? prism_sinpi(2.0f * x) : prism_triangle(x)) + d[2];
  }}
  if (n < (int)d[2]) return 0.0f;
  if (kind == 3) return d[1];
  {{
    const float p = prism_mul_rn(fn, hi);
    const float e = fmaf(fn, hi, -p);
    return d[1] * expf(prism_sub_rn(p, d[3]) + ((e + fn * lo) - d[4]));
  }}
}}
/* The drive at fine step n into f, at each of the entries entry points, from one recording's settings: for each entry
   point its scale, then nk components, those of kind 0 empty; the others summed in their order and the sum divided by
   the scale. */
PRISM_FN void prism_drive(int n, const float* settings, int entries, int nk, float* f) {{
  int e, k;
  for (e = 0; e < entries; ++e) {{
    const float* d = settings + e * (1 + nk * PRISM_DW);
    float sum = 0.0f;
    int any = 0;
    for (k = 0; k < nk; ++k) {{
      const float* c = d + 1 + k * PRISM_DW;
      if (c[0] != 0.0f) {{
        const float v = prism_component(c, n);
        sum = any ? sum + v : v;
        any = 1;
      }}
    }}
    f[e] = sum / d[0];
  }}
}}
"""


def _components(compiled: CompiledUserModel, components: int) -> int:
    """The components a recording may have at one entry point in a kernel of ``compiled``: ``components``, or none for
    a model that declares no entry point, whose drive no component reaches."""
    return int(components) if compiled.entry_points else 0


def _record_source(compiled: CompiledUserModel, n_channels: int, *, corrected: bool, normals_from_buffer: bool,
                   components: int) -> str:
    """``prism_record``: one recording's whole run, on the corrected or the plain step, its unit normals drawn or read
    from a buffer, (fine steps, recordings, variables). Its pointers ``p``, ``x0``, ``drv``, ``cs`` and ``co`` are the
    recording's own (its row's parameters, its start, its drive's settings, its row's channel scales and offsets); it
    writes its frames and its drive at column ``col`` of the frame-major outputs, ``pitch`` columns wide, and its final
    state at row ``col`` of ``xf``. With ``components`` above 0 the recording's drive settings, ``components`` places
    at each entry point, are copied into registers before its run, the drive's loops then of known lengths; with none
    the recording is spontaneous, and no drive is evaluated at all."""
    nv, ne = len(compiled.var_names), len(compiled.entry_points)
    nd, npar = compiled.n_drive_channels, len(compiled.param_names)
    nc, blocks, channel_blocks = n_channels, (nv + 3) // 4, max(1, (n_channels + 3) // 4)
    nk = _components(compiled, components)
    width = ne * (1 + nk * _WIDTH)
    driven = corrected and nk > 0                  # whether the step's end has a drive of its own
    arrays = [f"x[{nv}]", f"pr[{max(npar, 1)}]", f"f[{nd}]", f"dx[{nv}]", f"g[{nv}]", f"dw[{nv}]"]
    if corrected:
        arrays += [f"xp[{nv}]", f"e0[{nv}]", f"dxe[{nv}]", f"ge[{nv}]"] + ([f"fe[{nd}]"] if driven else [])
    if nk:
        arrays.append(f"dl[{width}]")
    if not normals_from_buffer:
        arrays.append(f"z[{4 * blocks}]")
    if normals_from_buffer:
        normals = f"for (v = 0; v < {nv}; ++v) dw[v] = normals[((long long)j * pitch + col) * {nv} + v];"
    else:
        normals = (f"for (b = 0; b < {blocks}; ++b) prism_normals4((prism_u32)j, (prism_u32)b, gid, 0u, k0, k1, "
                   f"z + 4 * b);\n"
                   f"      for (v = 0; v < {nv}; ++v) dw[v] = z[v];")
    end = "fe" if driven else "f"
    if corrected:
        step = f"""{f"prism_drive(j + 1 - n_tr, dl, {ne}, {nk}, fe);" if driven else ""}
      prism_eval(x, f, pr, dx, g, (float*)0, (float*)0);
      for (v = 0; v < {nv}; ++v) {{
        e0[v] = (g[v] * dw[v]) * sq;
        xp[v] = (x[v] + dx[v] * dt) + e0[v];
      }}
      prism_eval(xp, {end}, pr, dxe, ge, (float*)0, (float*)0);
      for (v = 0; v < {nv}; ++v) x[v] = (x[v] + (0.5f * (dx[v] + dxe[v])) * dt) + 0.5f * (e0[v] + (ge[v] * dw[v]) * sq);
      {f"for (e = 0; e < {nd}; ++e) f[e] = fe[e];" if driven else ""}"""
    else:
        step = f"""prism_eval(x, f, pr, dx, g, (float*)0, (float*)0);
      for (v = 0; v < {nv}; ++v) x[v] = (x[v] + dx[v] * dt) + (g[v] * dw[v]) * sq;
      {f"prism_drive(j + 1 - n_tr, dl, {ne}, {nk}, f);" if nk else ""}"""
    start = f"for (e = 0; e < {nd}; ++e) f[e] = 0.0f;"
    if nk:
        start += (f"\n  for (q = 0; q < {width}; ++q) dl[q] = drv[q];"
                  f"\n  prism_drive(-n_tr, dl, {ne}, {nk}, f);")
    return f"""\
PRISM_FN void prism_record(prism_u32 gid, long long col, long long pitch, const float* p, const float* x0,
                           const float* drv, const float* cs, const float* co, const float* mn, const float* normals,
                           int n_tr, float dt_tr, float sq_tr, float h, float sq_h, int stride, int n_frames,
                           prism_u32 k0, prism_u32 k1, prism_u32 m0, prism_u32 m1, float* out, float* drive_out,
                           float* xf) {{
  float {", ".join(arrays)};
  int v, k, e, c, b, fr, j = 0{", q" if nk else ""};
  for (k = 0; k < {npar}; ++k) pr[k] = p[k];
  for (v = 0; v < {nv}; ++v) x[v] = x0[v];
  {start}
  for (fr = 0; fr < n_frames; ++fr) {{
    const int steps = fr == 0 ? n_tr : stride;
    const float dt = fr == 0 ? dt_tr : h;
    const float sq = fr == 0 ? sq_tr : sq_h;
    for (k = 0; k < steps; ++k, ++j) {{
      {normals}
      {step}
    }}
    {{
      float ch[{max(nc, 1)}], mz[{4 * channel_blocks}];
      int noisy = 0;
      prism_channels(x, pr, ch);
      for (c = 0; c < {nc}; ++c) noisy = noisy || mn[c] > 0.0f;
      if (noisy) for (b = 0; b < {channel_blocks}; ++b) prism_normals4((prism_u32)fr, (prism_u32)b, gid, 1u, m0, m1,
                                                                      mz + 4 * b);
      for (c = 0; c < {nc}; ++c) {{
        float value = cs[c] * ch[c] + co[c];
        if (mn[c] > 0.0f) value = value + mn[c] * mz[c];
        out[((long long)fr * {nc} + c) * pitch + col] = value;
      }}
      for (e = 0; e < {ne}; ++e) drive_out[((long long)fr * {ne} + e) * pitch + col] = f[e];
    }}
  }}
  for (v = 0; v < {nv}; ++v) xf[col * {nv} + v] = x[v];
}}
"""


def template(compiled: CompiledUserModel, channels: list[tuple[str, str]], *, corrected: bool,
             normals_from_buffer: bool = False, components: int = 0) -> str:
    """The target-neutral C a kernel of ``compiled`` is compiled from, between a target's prelude and its entry point:
    the model's two functions recording ``channels`` ((name, expression) pairs, in their order), the random numbers,
    the drive, and ``prism_record``, one recording's run on the corrected or the plain step, its unit normals drawn or,
    with ``normals_from_buffer`` (a check's mode), read from a buffer, and its drive packed with ``components`` places
    at each entry point (``pack_drive``), none for spontaneous recordings. A constant the printer refuses is refused
    here (``cuda_model.model_source``), before anything is compiled."""
    return (cuda_model.model_source(compiled, channels) + RANDOM_SOURCE + DRIVE_SOURCE
            + _record_source(compiled, len(channels), corrected=corrected, normals_from_buffer=normals_from_buffer,
                             components=components))


#: The parameters of a call's entry point on every target, in their order: the inputs and the outputs, then the call's
#: numbers (``_simulated`` hands a target's launch its arguments in this order).
_ENTRY_PARAMETERS = """\
    const float* __restrict__ params, const float* __restrict__ starts, const float* __restrict__ steps,
    const float* __restrict__ drive, const float* __restrict__ scale, const float* __restrict__ offset,
    const float* __restrict__ noise, const float* __restrict__ normals, float* __restrict__ out,
    float* __restrict__ drive_out, float* __restrict__ final_state, int count, int recordings, unsigned int row0,
    int n_tr, float dt_tr, float sq_tr, int stride, int n_frames, int pitch, unsigned int k0, unsigned int k1,
    unsigned int m0, unsigned int m1"""


def _one_recording(compiled: CompiledUserModel, n_channels: int, components: int) -> str:
    """What an entry point does for the call's recording ``t``, on every target: its row ``t / recordings`` and its
    slot ``t % recordings``, its column of the outputs, and ``prism_record`` run with its global index, which the
    counter takes, its own inputs and its places in the outputs."""
    nv, ne, npar = len(compiled.var_names), len(compiled.entry_points), len(compiled.param_names)
    nk = _components(compiled, components)
    drive = f"drive + col * {ne * (1 + nk * _WIDTH)}" if nk else "drive"      # a spontaneous layout reads none
    return f"""\
    const int row = t / recordings;
    const int slot = t % recordings;
    const long long col = (long long)row * recordings + slot;
    prism_record((row0 + (unsigned int)row) * (unsigned int)recordings + (unsigned int)slot, col, pitch,
                 params + (long long)row * {npar}, starts + col * {nv}, {drive},
                 scale + (long long)row * {n_channels}, offset + (long long)row * {n_channels}, noise, normals, n_tr,
                 dt_tr, sq_tr, steps[2 * row], steps[2 * row + 1], stride, n_frames, k0, k1, m0, m1, out, drive_out,
                 final_state);
"""


def _card_entry(compiled: CompiledUserModel, n_channels: int, components: int) -> str:
    """The card's entry point: thread ``t`` of a call's one launch runs the call's recording ``t``."""
    return f"""\
extern "C" __global__ void {_NAME}(
{_ENTRY_PARAMETERS}) {{
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t < count) {{
{_one_recording(compiled, n_channels, components)}  }}
}}
"""


#: The parameters of the mixed-clock entry, in their order: today's (``_ENTRY_PARAMETERS``), but that a recording is a
#: row, so there is no count of recordings a row, and each recording's stride and frames are read from two arrays of
#: 32-bit whole numbers beside its step, in place of the call's one stride and count of frames.
_MIXED_ENTRY_PARAMETERS = """\
    const float* __restrict__ params, const float* __restrict__ starts, const float* __restrict__ steps,
    const int* __restrict__ strides, const int* __restrict__ frames, const float* __restrict__ drive,
    const float* __restrict__ scale, const float* __restrict__ offset, const float* __restrict__ noise,
    const float* __restrict__ normals, float* __restrict__ out, float* __restrict__ drive_out,
    float* __restrict__ final_state, int count, unsigned int row0, int n_tr, float dt_tr, float sq_tr, int pitch,
    unsigned int k0, unsigned int k1, unsigned int m0, unsigned int m1"""


def _mixed_entry(compiled: CompiledUserModel, n_channels: int, components: int) -> str:
    """The card's mixed-clock entry: thread ``t`` of a call's one launch runs the call's recording ``t``, a row of its
    own, at global index ``row0 + t``, on its own step, stride and count of frames, with what today's entry hands
    ``prism_record`` for a recording at that place: its row's parameters, its start, its drive's settings, its channels'
    scales and offsets, and its column of the outputs."""
    nv, ne, npar = len(compiled.var_names), len(compiled.entry_points), len(compiled.param_names)
    nk = _components(compiled, components)
    drive = f"drive + (long long)t * {ne * (1 + nk * _WIDTH)}" if nk else "drive"      # a spontaneous layout reads none
    return f"""\
extern "C" __global__ void {_NAME}(
{_MIXED_ENTRY_PARAMETERS}) {{
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t < count) {{
    prism_record(row0 + (unsigned int)t, (long long)t, pitch, params + (long long)t * {npar},
                 starts + (long long)t * {nv}, {drive}, scale + (long long)t * {n_channels},
                 offset + (long long)t * {n_channels}, noise, normals, n_tr, dt_tr, sq_tr, steps[2 * (long long)t],
                 steps[2 * (long long)t + 1], strides[t], frames[t], k0, k1, m0, m1, out, drive_out, final_state);
  }}
}}
"""


@dataclass(frozen=True)
class Kernel:
    """A typed model's simulation kernel, loaded on the card: its generated ``source`` and its ``ptx``, the
    ``function`` launched and the ``device`` it runs on; the step it takes (``corrected``), whether it was compiled
    with fused multiply-adds (``fmad``), whether it reads its unit normals from a buffer (``normals_from_buffer``),
    whether it runs the mixed-clock entry (``mixed``, launched by ``simulate_mixed``) or today's (launched by
    ``simulate``), and its drive layout: ``components`` places at each entry point a recording, none for spontaneous
    recordings; its sizes, the model's variables, parameters and entry points and the channels it records; and what it
    was built from, the model and the channels, from which its other layouts are built."""
    source: str
    ptx: bytes
    function: nvrtc.Function
    device: torch.device
    corrected: bool
    fmad: bool
    normals_from_buffer: bool
    mixed: bool
    components: int
    n_vars: int
    n_params: int
    n_entries: int
    n_channels: int
    compiled: CompiledUserModel = field(repr=False, compare=False)
    channels: tuple = field(repr=False, compare=False)


# Every kernel built in this process, by its source, its contraction and its card: one kernel is compiled once. And
# each kernel's other drive layouts, by the kernel's own source, contraction and card and the layout's components, so
# that a call finds its layout without generating a source.
_BUILT: dict[tuple[str, bool, int], Kernel] = {}
_LAYOUTS: dict[tuple[str, bool, int, int], Kernel] = {}


def _kernel(compiled: CompiledUserModel, channels: list[tuple[str, str]], *, corrected: bool, fmad: bool,
            normals_from_buffer: bool, components: int, device: torch.device, mixed: bool = False) -> Kernel:
    """The kernel of this recipe on ``device``, compiled and loaded the first time it is asked for in the process, its
    entry today's or, with ``mixed``, the mixed-clock one. Its PTX is scanned as it is compiled, before it is loaded or
    kept: a line computing in double precision but those inside NVIDIA's own sin, cos and tan
    (``nvrtc.unexpected_double_precision``) raises ``nvrtc.CompileError``, naming it."""
    components = _components(compiled, components)
    entry = _mixed_entry if mixed else _card_entry
    source = (CARD_PRELUDE
              + template(compiled, channels, corrected=corrected, normals_from_buffer=normals_from_buffer,
                         components=components)
              + entry(compiled, len(channels), components))
    key = (source, bool(fmad), device.index)
    kernel = _BUILT.get(key)
    if kernel is None:
        with torch.cuda.device(device):
            ptx = nvrtc.compile_ptx(source, _NAME, fmad=fmad)
            doubles = nvrtc.unexpected_double_precision(ptx)
            if doubles:
                more = f"; and {len(doubles) - 5:,} more" if len(doubles) > 5 else ""
                lines = f"{len(doubles):,} line{'' if len(doubles) == 1 else 's'}"
                raise nvrtc.CompileError(f"NVRTC compiled {_NAME} to PTX that computes in double precision, which no "
                                         f"kernel of the fused simulator may, at {lines}: "
                                         f"{'; '.join(doubles[:5])}{more}.")
            function = nvrtc.load(ptx, _NAME)
        kernel = Kernel(source=source, ptx=ptx, function=function, device=device, corrected=bool(corrected),
                        fmad=bool(fmad), normals_from_buffer=bool(normals_from_buffer), mixed=bool(mixed),
                        components=components, n_vars=len(compiled.var_names), n_params=len(compiled.param_names),
                        n_entries=len(compiled.entry_points), n_channels=len(channels), compiled=compiled,
                        channels=tuple(channels))
        _BUILT[key] = kernel
    return kernel


def with_components(kernel: Kernel, components: int) -> Kernel:
    """``kernel``'s drive layout for recordings of ``components`` places at each entry point: the same model,
    channels, step, noise and entry, built once in the process, the first time a call asks for it."""
    components = _components(kernel.compiled, components)
    if components == kernel.components:
        return kernel
    key = (kernel.source, kernel.fmad, kernel.device.index, components)
    layout = _LAYOUTS.get(key)
    if layout is None:
        layout = _kernel(kernel.compiled, list(kernel.channels), corrected=kernel.corrected, fmad=kernel.fmad,
                         normals_from_buffer=kernel.normals_from_buffer, components=components, device=kernel.device,
                         mixed=kernel.mixed)
        _LAYOUTS[key] = layout
    return layout


def build(compiled: CompiledUserModel, channels: list[tuple[str, str]], *, corrected: bool, fmad: bool = True,
          normals_from_buffer: bool = False, mixed: bool = False) -> Kernel:
    """The simulation kernel of ``compiled`` recording ``channels`` ((name, expression) pairs, in their order), on the
    corrected step or the plain one, compiled for torch's current card (with fused multiply-adds unless ``fmad`` is
    off) and loaded there; its unit normals drawn, or read from a buffer with ``normals_from_buffer``, a check's mode.
    Its entry is today's, which ``simulate`` launches, or with ``mixed`` the mixed-clock one, which ``simulate_mixed``
    launches, each recording at a stride and a length of its own; today's prints the source it always has, byte for
    byte. Kept for the process: a second call with the same generated source returns the same kernel. The kernel
    returned is its spontaneous layout; a call driven by a packed drive launches the layout of its components
    (``with_components``), built from it the first time a call asks for it.

    A ValueError for ``corrected`` on a model that keeps the plain step (``_check_step``), and for a mixed-clock kernel
    that reads its unit normals from a buffer, which none does. What the printer refuses (a constant with no value in
    single precision) is refused under the model before anything is compiled, or under the experiment when it stands in
    a recorded channel. ``nvrtc.CompileError`` when NVRTC cannot compile the source, or compiles it to PTX that computes
    in double precision but inside NVIDIA's own sin, cos and tan, which is found as each kernel and each of its layouts
    is built, before it is loaded."""
    _check_step(compiled, corrected)
    if mixed and normals_from_buffer:
        raise ValueError("The mixed-clock entry draws its own unit normals: it is built without normals_from_buffer.")
    return _kernel(compiled, [(str(name), str(text)) for name, text in channels], corrected=corrected, fmad=fmad,
                   normals_from_buffer=normals_from_buffer, components=0,
                   device=torch.device("cuda", torch.cuda.current_device()), mixed=mixed)


def _check_step(compiled: CompiledUserModel, corrected: bool) -> None:
    """A ValueError, on either target, for ``corrected`` on a model that keeps the plain step: one whose noise names
    its own variable, which averaging over a step would integrate as another equation than the one typed."""
    if corrected and compiled.self_dependent_noise:
        raise ValueError("This model keeps the plain step: some variable's noise names that variable, and averaging such "
                         "a noise over a step integrates another equation than the one typed. Build it with "
                         "corrected=False.")


# ── keys ──────────────────────────────────────────────────────────────────────────────────────────────────────────────
def draw_key() -> Key:
    """A call's key: two 32-bit words drawn from torch's processor generator, so that two calls draw different noise and
    restoring that generator's state reproduces a call. The words reach the kernel by value: the card waits for
    nothing."""
    words = torch.randint(0, 2 ** 32, (2,), dtype=torch.int64)
    return int(words[0]), int(words[1])


def key_from_seed(seed: int) -> Key:
    """The key a fixed set of simulations is made from: the two words a generator of its own, seeded at ``seed``, draws
    as ``draw_key`` draws them. torch's own generators are left as they were."""
    generator = torch.Generator().manual_seed(int(seed))
    words = torch.randint(0, 2 ** 32, (2,), generator=generator, dtype=torch.int64)
    return int(words[0]), int(words[1])


# ── the drive ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def _per_row(value, rows: int) -> torch.Tensor:
    """A setting or a clock's value as one double for each of ``rows`` rows, on the processor: a number shared by every
    row, or a tensor of one value or of one value a row. A ValueError for a tensor of another length."""
    column = (value.detach().to(device="cpu", dtype=torch.float64) if torch.is_tensor(value)
              else torch.tensor(float(value), dtype=torch.float64)).reshape(-1)
    if column.numel() == 1:
        return column.expand(rows)
    if column.numel() != rows:
        raise ValueError(f"A value for each row is one value, or {rows} for {rows} rows; got {column.numel()}.")
    return column


def _split(value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``value``, in double, as its nearest float32 and the float32 of what is left, both held as doubles: the two the
    kernel reads, whose sum is ``value`` to about 2^-48 of it."""
    high = value.to(torch.float32).to(torch.float64)
    return high, (value - high).to(torch.float32).to(torch.float64)


def _first_at_or_after(onset: torch.Tensor, clk: FrameClock, t_scale: torch.Tensor) -> torch.Tensor:
    """For each row, the first fine step, counted from the first kept frame, whose time is at or after ``onset``, with
    the times formed in double exactly as ``FrameClock.drive_times`` forms them: the settling's first step,
    ``-n_transient``, when every step's is; one past the last frame's step when none is (an onset past the run, or one
    that is not a number). A whole number, as a double."""
    first, last = -int(clk.n_transient), int(clk.stride) * (int(clk.n_points) - 1)
    recorded = clk.dt_exp / clk.stride

    def time(n: torch.Tensor) -> torch.Tensor:
        return torch.where(n > 0, n * recorded, (n * clk.transient_step) * t_scale)

    guess = torch.where(onset > 0, torch.ceil(onset / recorded), torch.ceil(onset / (clk.transient_step * t_scale)))
    guess = torch.nan_to_num(guess, nan=last + 1.0, posinf=last + 1.0, neginf=float(first)).clamp(first, last + 1)
    # The quotient is off the first step by one at most, at an onset the steps' times straddle by their rounding.
    for _ in range(4):
        earlier = (guess > first) & (time(guess - 1) >= onset)
        later = (guess <= last) & (time(guess) < onset)
        guess = guess - earlier.to(torch.float64) + later.to(torch.float64)
    return guess


def _settings(component: drives.Component, clk: FrameClock, t_scale: torch.Tensor, rows: int) -> torch.Tensor:
    """One component's settings for the kernel, ``(rows, 9)`` in double, each the float32 the kernel reads (the layout
    of ``prism_component``): its kind and amplitude; a tone's offset, its phase in cycles, and its cycles a recorded and
    a settling step, each split in two; a step's or an exponential's first fine step at or after its onset; and an
    exponential's onset, recorded step and settling step over its time constant, times its sign, each split in two."""
    value = {name: _per_row(component.settings[name], rows) for name in experiments.SETTINGS[component.kind]}
    out = torch.zeros((rows, _WIDTH), dtype=torch.float64)
    out[:, 0] = float(_KINDS[component.kind])
    out[:, 1] = value["amp"]
    recorded = clk.dt_exp / clk.stride               # the drive's time a recorded fine step, as drive_times takes it
    settling = clk.transient_step * t_scale          # and a settling step's, for each row
    if component.kind in ("sin", "triangular"):
        out[:, 2] = value["offset"]
        out[:, 3] = torch.remainder(value["phase"] / (2.0 * math.pi), 1.0)
        out[:, 5], out[:, 6] = _split(value["freq"] * recorded)
        out[:, 7], out[:, 8] = _split(value["freq"] * settling)
        return out
    out[:, 2] = _first_at_or_after(value["onset"], clk, t_scale)
    if component.kind == "exponential":
        sign = float(component.sign)
        out[:, 3], out[:, 4] = _split(sign * value["onset"] / value["tau"])
        out[:, 5], out[:, 6] = _split(sign * recorded / value["tau"])
        out[:, 7], out[:, 8] = _split(sign * settling / value["tau"])
    return out


def pack_drive(compiled: CompiledUserModel, conditions: list[list[drives.Component] | None], scales: torch.Tensor,
               clk: FrameClock, rows: int, recordings_per_row: int) -> torch.Tensor:
    """Each recording's drive, packed for the kernel: ``(rows * recordings_per_row, entry points, 1 + K * 9)``,
    float32 on ``scales``' device, the recordings in the order of their global index (row-major, slot within row).

    ``conditions`` holds one condition for each recording slot of a row, the same for every row: a list of
    ``drives.Component`` in the cell's units (``drives.component_in_cell_units``), sin, triangular, step or
    exponential, each setting a number shared by every row or a tensor of one value a row; or None, a spontaneous
    recording. ``scales`` is ``(rows, entry points)``, each entry point's scale for each row, as ``drives.entry_scales``
    gives them; ``clk`` is the record clock the recordings run on. At each entry point a recording holds its scale and
    then its components there, in their order: K, the most components any recording has at one entry point, a place
    each, an empty place of kind 0. An entry point no component drives holds the scale 1, which its sum of 0 is divided
    by. A tone holds its cycles a fine step, recorded and settling, computed in double and split into a float and the
    float of the rest; a step and an exponential the first fine step at or after their onset, found in double on the
    clock's times; an exponential its onset and its steps over its time constant, times its sign, split likewise.

    A ValueError for conditions that are not one for each slot, scales that are not one for each row and entry point,
    a component on an entry point the model does not declare (any component, on a model that declares none, whose
    drive is the one channel per variable that chi mode fills), or one whose settings are not its kind's."""
    rows, recordings = int(rows), int(recordings_per_row)
    entries = compiled.entry_names
    if len(conditions) != recordings:
        raise ValueError(f"A packed drive takes one condition for each of the {recordings} recordings of a row; got "
                         f"{len(conditions)}.")
    if tuple(scales.shape) != (rows, len(entries)):
        raise ValueError(f"The scales are one for each row and entry point, {(rows, len(entries))}; got "
                         f"{tuple(scales.shape)}.")
    for condition in conditions:
        for component in condition or ():
            if component.entry not in entries:
                raise ValueError(f"No entry point of this model is named '{component.entry}': its entry points are "
                                 f"{entries}.")
            if component.kind not in _KINDS or set(component.settings) != set(experiments.SETTINGS[component.kind]):
                raise ValueError(f"A component of the kind '{component.kind}' has the settings "
                                 f"{list(experiments.SETTINGS.get(component.kind, ()))}; got "
                                 f"{sorted(component.settings)}.")
    on = [[[c for c in (condition or ()) if c.entry == name] for name in entries] for condition in conditions]
    most = max((len(mine) for slot in on for mine in slot), default=0)
    width = 1 + most * _WIDTH
    pack = torch.zeros((rows, recordings, len(entries), width), dtype=torch.float64)
    pack[..., 0] = 1.0
    scale = scales.detach().to(device="cpu", dtype=torch.float64)
    t_scale = _per_row(clk.t_scale, rows)
    for s, slot in enumerate(on):
        for e, mine in enumerate(slot):
            if mine:
                pack[:, s, e, 0] = scale[:, e]
            for k, component in enumerate(mine):
                pack[:, s, e, 1 + k * _WIDTH:1 + (k + 1) * _WIDTH] = _settings(component, clk, t_scale, rows)
    return pack.reshape(rows * recordings, len(entries), width).to(device=scales.device, dtype=torch.float32)


# ── memory ────────────────────────────────────────────────────────────────────────────────────────────────────────────
def peak_elements(rows: int, recordings: int, channels: int, entries: int, frames: int, n_vars: int, *,
                  components: int = 0) -> int:
    """The elements a call of ``rows`` rows of ``recordings`` recordings holds on its kernel's device: for each
    recording its channels and its drive at every frame, its start and its final state, and, for a call driven by a
    packed drive of ``components`` places at each entry point (``pack_drive``), its drive's settings, at each entry
    point its scale and nine numbers a place, which outweigh a short recording's frames. The parameters and the
    channels' scales and offsets, a few numbers a row, are left out."""
    packed = int(entries) * (1 + int(components) * _WIDTH) if components else 0
    return int(rows) * int(recordings) * ((int(channels) + int(entries)) * int(frames) + 2 * int(n_vars) + packed)


def rows_that_fit(rows: int, recordings: int, channels: int, entries: int, frames: int, n_vars: int,
                  device: torch.device | str, dtype: torch.dtype = torch.float32, *, components: int = 0) -> int:
    """The most of ``rows`` rows whose ``peak_elements``, ``components`` the places of their packed drive at an entry
    point (0 for a call that packs none), fit the budget the memory planner plans against on ``device``
    (``memory.sim_memory_budget_elements``: on the card the free memory reported, less its headroom, on the processor
    a fixed budget, either within the learned cap and the memory limit), the budget ``simulate`` checks a call against
    before it allocates anything, on the card as on the processor; 0 when not even one row fits. This is how a caller
    sizes its calls: a batch split by rows into calls of at most this many, each at its rows' global place (``row0``),
    is the batch run whole, bit for bit."""
    return _fitting(int(rows), peak_elements(1, recordings, channels, entries, frames, n_vars, components=components),
                    memory.sim_memory_budget_elements(torch.device(device), dtype))


def _fitting(rows: int, per_row: int, budget: int) -> int:
    """The most of ``rows`` rows, ``per_row`` elements each, that ``budget`` elements hold."""
    return max(0, min(int(rows), int(budget) // int(per_row)))


# ── a call ────────────────────────────────────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Result:
    """A call's recordings, float32 on its kernel's device (the card, or the processor for the processor's copy), in
    the order of their global index. ``channels``, (recordings,
    channels, frames): each recorded channel, ``scale * value + offset`` for its row plus its measurement noise.
    ``drive``, (recordings, entry points, frames): the drive the model read at each frame, each entry point's sum of
    components over its scale, 0 for a spontaneous recording. ``final``, (recordings, variables): the state at the last
    frame."""
    channels: torch.Tensor
    drive: torch.Tensor
    final: torch.Tensor


def refuse_past_the_guard(clk: FrameClock) -> None:
    """Refuse under the experiment a recording whose fine steps reach ``MAX_FINE_STEPS`` on either side of its first
    frame: past it a count of them in single precision is not exact, and neither is the drive's phase. A ValueError for
    a clock of no frame."""
    if int(clk.n_points) < 1:
        raise ValueError(f"A recording holds one frame at least; this clock holds {clk.n_points}.")
    after, before = int(clk.stride) * (int(clk.n_points) - 1), int(clk.n_transient)
    if after < MAX_FINE_STEPS and before < MAX_FINE_STEPS:
        return
    if after >= MAX_FINE_STEPS:
        raise Refusal(f"This recording would take {after:,} fine steps after its first frame ({clk.n_points:,} frames, "
                      f"{clk.stride} fine steps apart), and the simulator takes fewer than {MAX_FINE_STEPS:,} (2^24): "
                      f"past that, a single-precision count of its steps is not exact, nor is its drive's phase. "
                      f"Shorten the recording, or narrow the box's time scales: a row whose time scale is short against "
                      f"the box's longest takes more fine steps a frame.", field="experiment")
    raise Refusal(f"This recording would settle for {before:,} fine steps before its first frame, and the simulator "
                  f"takes fewer than {MAX_FINE_STEPS:,} (2^24): past that, a single-precision count of its steps is not "
                  f"exact, nor is its drive's phase. Lengthen the frame interval, or shorten the box's longest time "
                  f"scale.", field="experiment")


@dataclass(frozen=True)
class MixedClock:
    """The record clock of a mixed call (``simulate_mixed``), each recording at a stride and a length of its own: for
    each of its recordings, in their order, ``strides`` (n,) int64, its fine steps a frame; ``frames`` (n,) int64, its
    count of frames; ``step`` (n,) float64, its recorded step in model time (the frame interval over its time scale,
    over its stride); and ``t_scale`` (n,) float64, its time scale in the cell's time unit, which its settling's drive
    times are counted at; and, shared by every recording, the settling's ``n_transient`` steps of ``transient_step``, in
    model time, and the frame interval ``dt_exp``, in the cell's time unit. A ValueError, when it is made, for tensors
    that are not these, or a stride or a count of frames below 1."""
    strides: torch.Tensor
    frames: torch.Tensor
    step: torch.Tensor
    t_scale: torch.Tensor
    n_transient: int
    transient_step: float
    dt_exp: float

    def __post_init__(self):
        n = self.strides.shape[0] if torch.is_tensor(self.strides) and self.strides.dim() == 1 else -1
        kinds = (("strides", torch.int64), ("frames", torch.int64), ("step", torch.float64),
                 ("t_scale", torch.float64))
        for name, dtype in kinds:
            value = getattr(self, name)
            if not torch.is_tensor(value) or value.dim() != 1 or value.dtype != dtype or value.shape[0] != n or n < 1:
                given = (f"{tuple(value.shape)} {value.dtype}" if torch.is_tensor(value) else type(value).__name__)
                raise ValueError(f"A mixed clock holds one value for each of its recordings, at least one, in "
                                 f"strides and frames (int64) and in step and t_scale (float64); got {name} {given} "
                                 f"for {max(n, 0)} recordings.")
        if not bool((self.strides >= 1).all() & (self.frames >= 1).all()):
            raise ValueError("A recording of a mixed clock takes one fine step a frame at least, and holds one frame "
                             "at least.")
        if int(self.n_transient) < 0:
            raise ValueError(f"A settling takes 0 fine steps or more; got {self.n_transient}.")

    @property
    def count(self) -> int:
        """Its recordings."""
        return int(self.strides.shape[0])

    def run(self, i: int, j: int) -> FrameClock:
        """The ``FrameClock`` of recordings ``i`` to ``j`` (``j`` excluded), when they share a stride and a count of
        frames: that stride and count, their steps and time scales, the shared settling and frame interval, and the
        whole of its fine steps in one segment, as the fused simulator integrates it. A ValueError for recordings that
        do not share them, or a range that holds none of the clock's."""
        i, j = int(i), int(j)
        if not 0 <= i < j <= self.count:
            raise ValueError(f"A run is one recording at least of the clock's {self.count}; got {i} to {j}.")
        stride, frames = int(self.strides[i]), int(self.frames[i])
        if not bool((self.strides[i:j] == stride).all() & (self.frames[i:j] == frames).all()):
            raise ValueError(f"Recordings {i} to {j} of a mixed clock do not share a stride and a count of frames, "
                             f"which a run's clock is one of.")
        return FrameClock(stride=stride, step=self.step[i:j], t_scale=self.t_scale[i:j],
                          n_transient=int(self.n_transient), transient_step=float(self.transient_step),
                          n_points=frames, dt_exp=float(self.dt_exp), chunk_len=stride * frames)


def refuse_mixed_past_the_guard(clk: MixedClock) -> None:
    """``refuse_past_the_guard`` for each recording of a mixed clock: the first, in their order, whose fine steps after
    its first frame reach ``MAX_FINE_STEPS``, then the shared settling, refused under the experiment as that function
    refuses them, naming that recording's own steps. Read with no product of a stride by a count of frames, which a
    64-bit whole number need not hold: a recording's steps after its first frame reach the guard exactly when its
    stride reaches the guard over its frames less one, rounded up."""
    gaps = clk.frames - 1
    reach = (MAX_FINE_STEPS + gaps - 1) // gaps.clamp(min=1)
    past = (gaps > 0) & (clk.strides >= reach)
    if bool(past.any()):
        first = int(past.nonzero()[0, 0])
        refuse_past_the_guard(clk.run(first, first + 1))
    if int(clk.n_transient) >= MAX_FINE_STEPS:
        refuse_past_the_guard(clk.run(0, 1))


def _check(kernel: Kernel, *, rows: int, recordings: int, given: dict, drive, normals, n_steps: int, row0: int) -> None:
    """A ValueError, before anything is launched, for what the kernel would read out of bounds or misread."""
    if rows < 1 or recordings < 1:
        raise ValueError(f"A call simulates one row of one recording at least; got {rows} rows of {recordings}.")
    n = rows * recordings
    if n >= 2 ** 31:
        raise ValueError(f"A call holds fewer than 2^31 recordings, the kernel's count of them; got {n:,}.")
    if row0 < 0 or (row0 + rows) * recordings > 2 ** 32:
        raise ValueError(f"The recordings' global indices, (row0 + row) * recordings_per_row + slot, must stay below "
                         f"2^32, or two recordings would draw the same normals; rows {row0} to {row0 + rows - 1} of "
                         f"{recordings} recordings pass it.")
    want = {"params": (rows, kernel.n_params), "inits": (n, kernel.n_vars), "channel_scale": (rows, kernel.n_channels),
            "channel_offset": (rows, kernel.n_channels), "measurement_noise": (kernel.n_channels,)}
    for name, shape in want.items():
        if tuple(given[name].shape) != shape:
            raise ValueError(f"{name} is {shape} for {rows} rows of {recordings} recordings of this kernel; got "
                             f"{tuple(given[name].shape)}.")
    if drive is not None and (drive.dim() != 3 or tuple(drive.shape[:2]) != (n, kernel.n_entries)
                              or (drive.shape[2] - 1) % _WIDTH != 0):
        raise ValueError(f"The drive is packed for {n} recordings and {kernel.n_entries} entry points "
                         f"(pack_drive); got {tuple(drive.shape)}.")
    if kernel.normals_from_buffer != (normals is not None):
        raise ValueError("A kernel built to read its unit normals from a buffer is handed them, and only such a kernel: "
                         f"this one {'reads' if kernel.normals_from_buffer else 'draws'} its own.")
    if normals is not None and tuple(normals.shape) != (n_steps, n, kernel.n_vars):
        raise ValueError(f"The unit normals are one for each fine step, recording and variable, "
                         f"{(n_steps, n, kernel.n_vars)}; got {tuple(normals.shape)}.")


def _refuse_past_the_budget(kernel: Kernel, rows: int, recordings: int, n_frames: int, components: int) -> int:
    """The elements a call holds (``peak_elements``, its packed drive of ``components`` places at an entry point
    counted), once they are within the budget a call is checked against on the kernel's device
    (``memory.sim_memory_budget_elements``). Over it, an out-of-memory error, ``torch.OutOfMemoryError``, which
    ``memory.is_oom`` recognises, so that a caller's halving retry treats it as today's halving treats a batch that
    did not fit; it names the rows asked for and the rows that fit, and nothing has been allocated."""
    per_row = peak_elements(1, recordings, kernel.n_channels, kernel.n_entries, n_frames, kernel.n_vars,
                            components=components)
    budget = memory.sim_memory_budget_elements(kernel.device, torch.float32)
    if per_row * rows <= budget:
        return per_row * rows
    fit = _fitting(rows, per_row, budget)
    where, reading = (("on the card", "the free memory reported, less its headroom") if kernel.device.type == "cuda"
                      else ("in the processor's memory", "the processor's fixed budget"))
    raise torch.OutOfMemoryError(
        f"Out of memory: a call of {rows:,} rows of {recordings} recordings would hold {per_row * rows:,} elements "
        f"{where} ({per_row * rows * 4 / 2 ** 30:.2f} GiB), past its memory budget of {budget:,} elements ({reading}, "
        f"within the learned cap and the memory limit), which holds {fit:,} rows of them. Simulate the rows in calls "
        f"of at most that many (rows_that_fit), each at its rows' global place (row0).")


def simulate(kernel: Kernel, *, params: torch.Tensor, inits: torch.Tensor, clk: FrameClock, recordings_per_row: int,
             drive: torch.Tensor | None, channel_scale: torch.Tensor, channel_offset: torch.Tensor,
             measurement_noise: torch.Tensor, key: Key, noise_key: Key, row0: int = 0,
             normals: torch.Tensor | None = None) -> Result:
    """Simulate ``params.shape[0]`` rows of ``recordings_per_row`` recordings each on the record clock ``clk``: a
    ``Result``, float32 on the kernel's card.

    ``params`` is (rows, the model's parameters), one row's for each row; ``inits`` (rows * recordings, variables),
    each recording's start, the recordings of a row together; ``drive`` the recordings' packed drive (``pack_drive``),
    or None for every recording spontaneous; ``channel_scale`` and ``channel_offset`` (rows, channels), each channel's
    scale and offset for each row; ``measurement_noise`` (channels,), each channel's standard deviation, 0 for none, a
    channel at 0 never touched by it. ``key`` keys the dynamics' noise and ``noise_key`` the measurement noise's;
    ``row0`` is the global place of the first row; ``normals``, (fine steps, recordings, variables), are the unit
    normals a kernel built with ``normals_from_buffer`` reads in place of drawing its own. ``clk``'s step is one, or
    one for each row. The call is held whole, in one launch: its outputs are its result.

    Refused under the experiment, before anything is allocated or launched: a clock whose fine steps reach
    ``MAX_FINE_STEPS`` on either side of its first frame. A ValueError, before anything is allocated, for inputs the
    kernel would read out of bounds or misread (``_check``), or a key that is not two unsigned 32-bit words. An
    out-of-memory error (``torch.OutOfMemoryError``), before anything is allocated, for a call whose ``peak_elements``
    pass the budget ``rows_that_fit`` reads, naming the rows that fit, for the caller to split or halve the call; and
    an out-of-memory in allocating the call is noted in the planner's learned cap (``memory.budget_note_oom``), the
    call's elements the ones that failed, and raised. A ValueError for a kernel of the mixed-clock entry, which
    ``simulate_mixed`` launches."""
    if getattr(kernel, "mixed", False):
        raise ValueError("This kernel runs the mixed-clock entry, each recording at a stride and a length of its own: "
                         "simulate_mixed launches it.")
    return _simulated(kernel, with_components, _launch, params=params, inits=inits, clk=clk,
                      recordings_per_row=recordings_per_row, drive=drive, channel_scale=channel_scale,
                      channel_offset=channel_offset, measurement_noise=measurement_noise, key=key, noise_key=noise_key,
                      row0=row0, normals=normals)


def _launch(layout: Kernel, count: int, args: list) -> None:
    """The card's launch of a call's ``count`` recordings: one thread a recording, in blocks of ``_BLOCK``, queued on
    torch's current stream."""
    layout.function(((count + _BLOCK - 1) // _BLOCK, 1, 1), (_BLOCK, 1, 1), args)


def simulate_mixed(kernel: Kernel, *, params: torch.Tensor, inits: torch.Tensor, clk: MixedClock,
                   drive: torch.Tensor | None, channel_scale: torch.Tensor, channel_offset: torch.Tensor,
                   measurement_noise: torch.Tensor, key: Key, noise_key: Key, row0: int = 0) -> Result:
    """Simulate ``params.shape[0]`` recordings, one a row, each on its own stride, count of frames and step of the mixed
    clock ``clk``, in one launch of a kernel built with ``mixed`` (the module's THE MIXED CLOCK): a ``Result``, float32
    on the kernel's card, its outputs over the call's longest recording's frames, a recording's frames past its own
    never written. Recording ``t`` is at global index ``row0 + t``, and is, bit for bit, what ``simulate`` gives it in a
    launch of its own stride and length at that place.

    ``params`` is (recordings, the model's parameters); ``inits`` (recordings, variables); ``drive`` the recordings'
    packed drive (``pack_drive``, a run of recordings that share a stride and frames packed on ``clk.run``), or None for
    every recording spontaneous; ``channel_scale`` and ``channel_offset`` (recordings, channels); ``measurement_noise``
    (channels,); ``key`` and ``noise_key`` as ``simulate`` takes them.

    Refused under the experiment, before anything is allocated or launched: a recording whose fine steps reach
    ``MAX_FINE_STEPS`` after its first frame, or a settling that does (``refuse_mixed_past_the_guard``). A ValueError,
    before anything is allocated, for a kernel of today's entry, a clock of another count of recordings, inputs the
    kernel would read out of bounds or misread, or keys that are not two unsigned 32-bit words. The call is held whole,
    in one launch, against the budget ``simulate`` reads, its memory ``peak_elements(recordings, 1, channels, entry
    points, its longest recording's frames, variables, components=K)``: past it an out-of-memory error before anything
    is allocated, and an out-of-memory in allocating it noted in the learned cap and raised, as ``simulate`` does."""
    if not getattr(kernel, "mixed", False):
        raise ValueError("This kernel runs today's entry, one stride and length a call: simulate launches it, and "
                         "simulate_mixed a kernel built with mixed=True.")
    refuse_mixed_past_the_guard(clk)
    device = kernel.device
    n, row0 = int(params.shape[0]), int(row0)
    if clk.count != n:
        raise ValueError(f"A mixed clock holds one stride, length and step for each of the call's {n} recordings; "
                         f"this one holds {clk.count}.")
    longest = int(clk.frames.max())
    given = {"params": params, "inits": inits, "channel_scale": channel_scale, "channel_offset": channel_offset,
             "measurement_noise": measurement_noise}
    _check(kernel, rows=n, recordings=1, given=given, drive=drive, normals=None, n_steps=0, row0=row0)
    words = [nvrtc.U32(int(word)) for word in (*key, *noise_key)]
    if len(words) != 4:
        raise ValueError(f"A key is two unsigned 32-bit words; got {key!r} and {noise_key!r}.")
    components = 0 if drive is None else (int(drive.shape[2]) - 1) // _WIDTH
    held = _refuse_past_the_budget(kernel, n, 1, longest, components)
    layout = with_components(kernel, components)

    def on_device(tensor: torch.Tensor) -> torch.Tensor:
        return tensor.to(device=device, dtype=torch.float32).contiguous()

    try:
        placeholder = torch.zeros(1, dtype=torch.float32, device=device)
        step = clk.step.detach().to(device="cpu", dtype=torch.float64)
        steps = torch.stack([step, torch.sqrt(step)], dim=1).to(torch.float32).to(device).contiguous()
        # A recording of one frame takes no step after it, so its stride is never read: it is handed as 1, which a
        # 32-bit whole number holds whatever the stride. Every other stride is below the guard, and so is every count.
        strides = torch.where(clk.frames > 1, clk.strides, 1).to(device=device, dtype=torch.int32).contiguous()
        frames = clk.frames.to(device=device, dtype=torch.int32).contiguous()
        inputs = {name: on_device(tensor) for name, tensor in given.items()}
        packed = placeholder if drive is None else on_device(drive)
        out = torch.empty((longest, kernel.n_channels, n), dtype=torch.float32, device=device)
        drive_out = torch.empty((longest, kernel.n_entries, n), dtype=torch.float32, device=device)
        final = torch.empty((n, kernel.n_vars), dtype=torch.float32, device=device)
    except RuntimeError as err:
        # As in simulate: the free memory was read too high, and the learned cap is what makes the next plan lower.
        if memory.is_oom(err):
            memory.budget_note_oom(held)
        raise

    def pointer(tensor: torch.Tensor) -> torch.Tensor:
        # As in simulate: an empty tensor has no storage, and the kernel never reads where it would be.
        return tensor if tensor.numel() else placeholder

    layout.function(((n + _BLOCK - 1) // _BLOCK, 1, 1), (_BLOCK, 1, 1),
                    [pointer(inputs["params"]), pointer(inputs["inits"]), steps, strides, frames, pointer(packed),
                     pointer(inputs["channel_scale"]), pointer(inputs["channel_offset"]),
                     pointer(inputs["measurement_noise"]), placeholder, pointer(out), pointer(drive_out),
                     pointer(final), n, nvrtc.U32(row0), int(clk.n_transient), float(clk.transient_step),
                     math.sqrt(float(clk.transient_step)), n, *words])
    return Result(channels=out.permute(2, 1, 0), drive=drive_out.permute(2, 1, 0), final=final)


def _simulated(kernel, layout_of, launch, *, params: torch.Tensor, inits: torch.Tensor, clk: FrameClock,
               recordings_per_row: int, drive: torch.Tensor | None, channel_scale: torch.Tensor,
               channel_offset: torch.Tensor, measurement_noise: torch.Tensor, key: Key, noise_key: Key, row0: int,
               normals: torch.Tensor | None) -> Result:
    """``simulate`` on either target, everything but the launch, for a kernel of the card (``Kernel``) or of the
    processor (core/Solvers/cpu_kernel.py): the call refused, checked and held against the budget of the kernel's
    device before anything is allocated, as ``simulate`` describes; the kernel of its drive layout built,
    ``layout_of(kernel, components)``; its inputs and outputs allocated on the kernel's device, contiguous float32 (an
    allocation that fails raised as the module docstring's MEMORY says for each target); and then
    ``launch(layout, count, args)``, ``count`` its recordings and ``args`` the arguments of the entry point in the order
    of ``_ENTRY_PARAMETERS``, an empty tensor's place taken by a placeholder the kernel never reads. The result's
    outputs are on the kernel's device."""
    refuse_past_the_guard(clk)
    device = kernel.device
    rows, recordings, row0 = int(params.shape[0]), int(recordings_per_row), int(row0)
    n, n_frames = rows * recordings, int(clk.n_points)
    n_steps = int(clk.n_transient) + int(clk.stride) * (n_frames - 1)
    given = {"params": params, "inits": inits, "channel_scale": channel_scale, "channel_offset": channel_offset,
             "measurement_noise": measurement_noise}
    _check(kernel, rows=rows, recordings=recordings, given=given, drive=drive, normals=normals, n_steps=n_steps,
           row0=row0)
    words = [nvrtc.U32(int(word)) for word in (*key, *noise_key)]
    if len(words) != 4:
        raise ValueError(f"A key is two unsigned 32-bit words; got {key!r} and {noise_key!r}.")
    step = _per_row(clk.step, rows)
    components = 0 if drive is None else (int(drive.shape[2]) - 1) // _WIDTH
    held = _refuse_past_the_budget(kernel, rows, recordings, n_frames, components)
    layout = layout_of(kernel, components)

    def on_device(tensor: torch.Tensor) -> torch.Tensor:
        return tensor.to(device=device, dtype=torch.float32).contiguous()

    try:
        placeholder = torch.zeros(1, dtype=torch.float32, device=device)
        steps = torch.stack([step, torch.sqrt(step)], dim=1).to(torch.float32).to(device).contiguous()
        inputs = {name: on_device(tensor) for name, tensor in given.items()}
        packed = placeholder if drive is None else on_device(drive)
        unit_normals = placeholder if normals is None else on_device(normals)
        out = torch.empty((n_frames, kernel.n_channels, n), dtype=torch.float32, device=device)
        drive_out = torch.empty((n_frames, kernel.n_entries, n), dtype=torch.float32, device=device)
        final = torch.empty((n, kernel.n_vars), dtype=torch.float32, device=device)
    except RuntimeError as err:
        if device.type == "cuda":
            # The free memory was read too high (on a card that drives a desktop it counts the desktop's as free): the
            # learned cap is what makes the next plan, this caller's and today's planner's, lower.
            if memory.is_oom(err):
                memory.budget_note_oom(held)
            raise
        if memory.is_oom(err) or _PROCESSOR_ALLOCATOR in str(err):
            # The processor's memory held less than its fixed budget, which torch's processor allocator says in a plain
            # RuntimeError. Raised as an out-of-memory error, a caller halves the call as on the card. The learned cap
            # is the card's, and a refusal of the processor's memory says nothing about the card's: it is left as it
            # was.
            raise torch.OutOfMemoryError(
                f"Out of memory: a call of {rows:,} rows of {recordings} recordings, {held:,} elements "
                f"({held * 4 / 2 ** 30:.2f} GiB), could not be allocated in the processor's memory, though within its "
                f"fixed budget. Simulate the rows in smaller calls, each at its rows' global place (row0). The "
                f"processor's allocator: {err}") from err
        raise

    def pointer(tensor: torch.Tensor) -> torch.Tensor:
        # An empty tensor has no storage to point to; the kernel never reads where it would be. Every empty tensor, and
        # a drive or unit normals not handed, takes the placeholder's place, so several parameters the entry point
        # declares __restrict__ may share its one pointer: sound, since the kernel reads none of them and never writes
        # an output that is empty (a model without entry points writes no drive).
        return tensor if tensor.numel() else placeholder

    launch(layout, n, [pointer(inputs["params"]), pointer(inputs["inits"]), steps, pointer(packed),
                       pointer(inputs["channel_scale"]), pointer(inputs["channel_offset"]),
                       pointer(inputs["measurement_noise"]), unit_normals, pointer(out), pointer(drive_out),
                       pointer(final), n, recordings, nvrtc.U32(row0), int(clk.n_transient),
                       float(clk.transient_step), math.sqrt(float(clk.transient_step)), int(clk.stride), n_frames, n,
                       *words])
    return Result(channels=out.permute(2, 1, 0), drive=drive_out.permute(2, 1, 0), final=final)

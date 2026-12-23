"""The prior of a model of one's own, screened on its own kernel (``build_set_prior``): the prior a training on sets of
recordings draws from.

WHAT IT BUILDS. The stability-screened prior (``core.SBI.Priors.prior.Prior``'s ``construct_prior``): a scrambled Sobol
sweep of the box in rounds, a random walk inside the box that densifies what the sweep kept, HDBSCAN in the box's latent
coordinates for the number of the mixture's components, and a Gaussian mixture fitted there and pushed through the box's
bijection, so that its support is the box. Each knob is an argument, its default the configuration's constant.

THE SCREEN (``KernelScreen``). Each candidate is simulated by the model's own kernel, the fused simulator on a card and
its processor copy otherwise (core/Solvers/fused.py, core/Solvers/cpu_kernel.py), on the plain step, with no drive, one
recording a candidate, from a start drawn as the model declares its starts (``user_prior.drawn_inits``: the sweep's
drawn once for all its rounds, the walk's anew), over the screen's horizon, at its fine step (``horizon``): every
interval of the screen's grid (``screen_grid``), ``STABILITY_SWEEP_ND_UNITS`` of model time by default, each the first
segment's step as read from the grid. A candidate is kept when every one of its variables is finite at the end of the
horizon, which it is exactly when it was finite at every fine step: the plain step adds the drift's and the noise's
increments to the state, so a state that is not finite stays so. Every variable is looked at because one that no other
reads can grow alone, and an experiment may record it. The noise is the kernel's own, keyed by a key drawn from torch's
processor generator for each call; a build given a seed draws its Sobol points, its starts, its keys and its walk under
it (``rng.seeded``), so that one seed builds one prior.

ITS OWN ORDER. The box is the model's own bounds file, in the model's own folder, in whatever order it lists the
parameters: the prior is built, drawn and recorded in that order, and the screen hands each candidate's columns to the
kernel in the model's order, by name (``UserPrior.columns``). A bounds file of another model's folder is refused; so is
a box that does not name the model's parameters.

THE RECORD. A ``prior`` record: the mixture (``file_manager.save_mix_dist``), its figure, its fingerprint, the box and
its log mask, and the knobs, each under the name the front ends give it, the walk's batch and the seed beside them; its
body's ``stability`` marks the screen (``"screen": "kernel"``), the simulator that ran it and the frame interval, in
seconds, whose step it took, which is the configuration's: a training at frames of another interval takes another step
(core/SBI/frame_steps.py, which reads a record that says none). It counts the sets the sweep kept and the sets the
mixture was fitted to. It is read back by ``store.load_prior``, as ``set_records.load_training_prior`` reads a prior
made for the model itself.
"""
from __future__ import annotations

import contextlib
import logging
import math
from pathlib import Path

import torch

from core import config, registry
from core.artifacts import LoadedPrior, resolve_store
from core.artifacts.store import check_if_name_taken
from core.Helpers import file_manager, helpers, visualizers
from core.refusals import Refusal, require_at_least, require_positive
from core.rng import require_seed, seeded
from core.runs import public_entry
from core.SBI import derived, frame_steps, prior_parts
from core.SBI.clock import FrameClock
from core.SBI.Priors.user_prior import UserPrior
from core.SBI.reparam import nd_log_mask
from core.Solvers import cpu_kernel, fused

log = logging.getLogger(__name__)

#: What a prior record built here says screened it (``body["stability"]["screen"]``).
SCREEN = "kernel"


# ── the horizon ──────────────────────────────────────────────────────────────────────────────────────────────────────
def screen_grid(cfg, n_fine: int) -> torch.Tensor:
    """The ``n_fine`` times of a screen of ``cfg``'s model, its fine step apart from 0: the first of the configuration's
    own grid ``cfg.t``, bit for bit, made without it, since that one reaches the longest recording at the box's shortest
    time scale and can be thousands of times as long as the screen. A time is computed as ``torch.linspace`` computes
    that grid's: its place times the step, the step divided in the grid's own precision, and from the grid's middle on
    counted back from its end, in two roundings on the processor and in one on a card. Past that grid's end, where a
    slow model's is shorter than the screen, a grid of the same step."""
    dtype, device, n_grid = cfg.hw.dtype, torch.device(cfg.hw.device), cfg.n_grid
    if n_fine > n_grid:
        return torch.linspace(0, (n_fine - 1) * cfg.dt_nd_min, n_fine, dtype=dtype, device=device)
    end = torch.tensor(cfg.t_nd_max, dtype=dtype)
    step = (end / (n_grid - 1)).item()                 # divided on the processor: a card divides by a number otherwise
    places, middle = torch.arange(n_fine, device=device), n_grid // 2
    grid = places.to(dtype) * step
    if n_fine > middle:
        back, end = (n_grid - 1 - places[middle:]).to(dtype), end.to(device)
        grid[middle:] = torch.sub(end, back, alpha=step) if device.type == "cuda" else end - back * step
    return grid


def horizon(t: torch.Tensor, segs: int) -> tuple[int, float]:
    """The fine steps and the step a screen integrates over the grid ``t`` cut into ``segs`` segments: every interval of
    the grid, ``len(t) - 1`` steps, each of the first segment's step, read from the first segment's single-precision
    linspace over its end points on ``t``'s device (the segments' bounds ``helpers.get_even_ids`` places). A ValueError
    for a grid of fewer than two points."""
    n = int(t.shape[0])
    if n < 2:
        raise ValueError(f"A screen's grid holds two points at least, one fine step; got {n}.")
    ids = helpers.get_even_ids(n, max(1, int(segs)) + 1)
    bounds = [0]
    for b in ids[1:-1] + [n - 1]:
        if b > bounds[-1]:
            bounds.append(b)
    first = t[bounds[0]:bounds[1] + (1 if len(bounds) == 2 else 0)]
    grid = torch.linspace(first[0], first[-1], first.shape[0], device=t.device)
    return n - 1, grid[1].item() - grid[0].item()


# ── the screen ───────────────────────────────────────────────────────────────────────────────────────────────────────
class KernelScreen:
    """The stability screen of the typed model ``compiled`` on its own kernel, as ``UserPrior`` takes a screen.

    Called with candidates' parameters in the model's order, (rows, parameters), their starts, (rows, variables), the
    screen's grid ``t`` and its ``segs``, it simulates each candidate as one recording on the plain step with no drive,
    on the parameters' device (the fused simulator on a card, its processor copy otherwise), in single precision, over
    ``horizon(t, segs)``, and returns (rows,) booleans on that device: whether every variable of each is finite at
    the horizon's end, which it is exactly when it was finite at every fine step. A call draws one key for its noise
    (``fused.draw_key``) and is split by rows into calls the memory budget holds (``fused.rows_that_fit``), each at its
    rows' global place, which is the call run whole. Each device's kernel is built the first time it is asked for and
    kept."""

    def __init__(self, compiled):
        self.compiled = compiled
        self._kernels: dict = {}

    def kernel(self, device: torch.device):
        """The kernel this screen runs on ``device``: built on its card, or the processor copy for the processor."""
        device = torch.device(device)
        key = (device.type, device.index)
        if key not in self._kernels:
            first = str(self.compiled.var_names[0])
            if device.type == "cuda":
                with torch.cuda.device(device):
                    self._kernels[key] = fused.build(self.compiled, [(first, first)], corrected=False)
            else:
                self._kernels[key] = cpu_kernel.build(self.compiled, [(first, first)], corrected=False)
        return self._kernels[key]

    def __call__(self, params: torch.Tensor, starts: torch.Tensor, t: torch.Tensor, segs: int) -> torch.Tensor:
        n_steps, dt = horizon(t, segs)
        device = params.device
        kernel = self.kernel(device)
        simulate = fused.simulate if device.type == "cuda" else cpu_kernel.simulate
        rows = int(params.shape[0])
        if rows == 0:
            return torch.zeros(0, dtype=torch.bool, device=device)
        clk = FrameClock(stride=n_steps, step=dt, t_scale=1.0, n_transient=0, transient_step=dt, n_points=2,
                         dt_exp=dt)
        fit = fused.rows_that_fit(rows, 1, kernel.n_channels, kernel.n_entries, clk.n_points, kernel.n_vars, device)
        if fit < 1:
            raise torch.OutOfMemoryError(f"Out of memory: not one candidate of the stability screen fits the memory "
                                         f"budget on {device}.")
        params = params.to(dtype=torch.float32).contiguous()
        starts = starts.to(dtype=torch.float32, device=device).contiguous()
        key = fused.draw_key()
        kept = []
        on_card = torch.cuda.device(device) if device.type == "cuda" else contextlib.nullcontext()
        with on_card:
            for row0 in range(0, rows, fit):
                part = params[row0:row0 + fit]
                n = int(part.shape[0])
                result = simulate(kernel, params=part, inits=starts[row0:row0 + n], clk=clk, recordings_per_row=1,
                                  drive=None, channel_scale=torch.ones(n, 1, device=device),
                                  channel_offset=torch.zeros(n, 1, device=device),
                                  measurement_noise=torch.zeros(1, device=device), key=key, noise_key=(0, 0),
                                  row0=row0)
                kept.append(torch.isfinite(result.final).all(dim=1))
        return torch.cat(kept).to(device=device)


# ── the stage ────────────────────────────────────────────────────────────────────────────────────────────────────────
def _typed(cfg):
    """The registry's entry of ``cfg``'s model, refused under the model unless it is typed: a model of one's own with
    at least one parameter, which its kernel can simulate."""
    spec = registry.get(cfg.model)
    if spec is None or not spec.is_user_model or spec.compiled is None or not spec.compiled.param_names:
        raise Refusal(f"{cfg.model} is not a typed model, a model of your own with a parameter to infer: this prior is "
                      f"screened on a typed model's own simulation kernel.", field="model")
    return spec


def _own_order(cfg, spec) -> list:
    """The box's non-dimensional parameters, in the bounds file's order: refused under the bounds for a file in
    another model's folder of bounds files, and for a box that does not name the model's parameters."""
    source = (cfg.sources or {}).get("bounds")
    if source:
        path = Path(source).resolve()
        folder = path.parent
        if folder.name.lower() == "bounds" and folder.parent.name.lower() != str(cfg.model).lower():
            raise Refusal(f"{path} is a bounds file of the {folder.parent.name} model's folder: {cfg.model}'s prior is "
                          f"built over the model's own bounds files, each parameter screened under its own name.",
                          field="bounds")
    keys = [str(key) for key in cfg.params_dict]
    names = [str(name) for name in spec.compiled.param_names]
    if sorted(keys) != sorted(names):
        raise Refusal(f"The box's non-dimensional parameters are {keys}; {cfg.model}'s are {names}. Its prior is "
                      f"built over a bounds file that names the model's own parameters.", field="bounds")
    return keys


def _refuse_units_with_no_force(cfg) -> None:
    """Refuse, under the units, a box that declares a temperature in place of a scale the model works out from it, the
    hair bundle's force scale say, when its units cannot give that scale: Boltzmann's constant needs a force and a
    length."""
    lost = derived.without_a_unit(cfg.rescale_idx, cfg.entry_points, registry.get(cfg.model).compiled.constants,
                                  cfg.units_dict)
    if lost:
        units = " ".join(str(unit) for unit in cfg.units_dict)
        raise Refusal(f"The units must name a force unit and a length unit, such as pN and nm, for a bounds file that "
                      f"declares the temperature {lost[0]} in place of "
                      f"{derived.scale_words(lost[0], cfg.rescale_idx, cfg.entry_points)}, which is derived from it with "
                      f"Boltzmann's constant in those units; got '{units}'.", field="units")


def _labels(cfg, spec, keys: list) -> list:
    """The figure's labels in the box's order: the configuration's, which follow the model's order, put in the box's
    by name when there is one for each parameter."""
    labels = list(cfg.labels)
    names = [str(name) for name in spec.compiled.param_names]
    if len(labels) != len(names):
        return labels
    return [labels[names.index(key)] for key in keys]


@public_entry
def build_set_prior(cfg, *, global_batch_size: int | None = None, local_batch_size: int | None = None,
                    num_iterations: int | None = None, n_max: int | None = None, step: float | None = None,
                    min_cluster_size: int | None = None, min_samples: int | None = None,
                    stability_units: float | None = None, seed: int | None = None, name: str | None = None,
                    note: str = "", fig_sink=None, if_name_taken: str = "refuse", store=None) -> LoadedPrior:
    """Build the stability-screened prior of ``cfg``'s typed model over its own bounds file, each candidate screened on
    the model's own kernel, write it as a ``prior`` record and return it loaded (``store.load_prior``). The record keeps
    the file of the experiment the configuration's frame interval was read from, where one was (``cfg.framed_by``).

    The knobs, each None for the configuration's constant: ``global_batch_size`` the sweep's candidates a round (0 for
    the hardware's batch), ``num_iterations`` its rounds, ``local_batch_size`` the walk's steps a round (half the
    sweep's), ``n_max`` the sets that stop the walk, ``step`` the walk's step in each parameter's own units,
    ``stability_units`` the screen's horizon in model time, ``min_cluster_size`` and ``min_samples`` HDBSCAN's two.
    ``seed`` seeds the whole build (None: unseeded); ``name``, ``note`` and ``if_name_taken`` the record's, as the
    store takes them; ``fig_sink`` receives the prior's figure.

    Refused before anything is screened: a name taken; a model that is not typed (``model``); a bounds file of another
    model's folder, a box that does not name the model's parameters, or one whose time scale is too long to simulate at
    the configuration's frame interval (``bounds``); each knob out of its rule, under
    its own key (the sweep's and the walk's batches under ``sweep_batch``, the sets under ``max_sets``, the step under
    ``walk_step``); a horizon of no fine step, or of as many as the kernel's count cannot hold
    (``stability_units``); a tier-1 box whose units name no force (``units``)."""
    store = resolve_store(store)
    name = name or ""
    store.assert_name_free("prior", name)
    check_if_name_taken(if_name_taken)
    spec = _typed(cfg)
    keys = _own_order(cfg, spec)
    n_iter = require_at_least("num_iterations",
                              config.PRIOR_SWEEP_ITERATIONS if num_iterations is None else num_iterations, 1)
    sweep_batch = require_at_least("sweep_batch",
                                   config.PRIOR_SWEEP_BATCH if global_batch_size is None else global_batch_size, 0)
    sweep_batch = sweep_batch or int(cfg.hw.batch_size)            # 0 follows the hardware's batch
    walk_batch = require_at_least("sweep_batch",
                                  max(1, sweep_batch // 2) if local_batch_size is None else local_batch_size, 1)
    max_sets = require_at_least("max_sets", config.PRIOR_SWEEP_MAX_SETS if n_max is None else n_max, 1)
    walk_step = require_positive("walk_step", config.PRIOR_SWEEP_STEP if step is None else step)
    units = require_positive("stability_units",
                             config.STABILITY_SWEEP_ND_UNITS if stability_units is None else stability_units)
    cluster = require_at_least("min_cluster_size",
                               config.PRIOR_CLUSTER_MIN_SIZE if min_cluster_size is None else min_cluster_size, 2)
    samples = require_at_least("min_samples",
                               config.PRIOR_CLUSTER_MIN_SAMPLES if min_samples is None else min_samples, 1)
    seed = None if seed is None else require_seed(seed)
    n_fine = int(units / cfg.dt_nd_min)
    if n_fine < 2:
        raise Refusal(f"A screen of {units:g} model time units at the fine step {cfg.dt_nd_min:g} takes not one fine "
                      f"step: lengthen it to {2 * cfg.dt_nd_min:g} at least.", field="stability_units")
    if n_fine - 1 >= fused.MAX_FINE_STEPS:
        raise Refusal(f"A screen of {units:g} model time units takes {n_fine - 1:,} fine steps, and the kernel takes "
                      f"fewer than {fused.MAX_FINE_STEPS:,} (2^24): past that, its single-precision count of them is "
                      f"not exact. Shorten it.", field="stability_units")
    frame_steps.refuse_too_slow(cfg.t_scale_bounds[1] / cfg.get_unit_conversion_factor("s"), cfg.frame_interval)
    _refuse_units_with_no_force(cfg)
    log.info("Constructing the prior from scratch, each candidate screened on the model's own kernel.")

    t_stab = screen_grid(cfg, n_fine)
    segs = max(1, math.ceil(n_fine / config.CHUNK_LEN))
    nd_log = nd_log_mask(cfg, log_params=prior_parts.log_params_for(cfg))
    prior = UserPrior(spec, cfg.hw.dtype, cfg.hw.device, screen=KernelScreen(spec.compiled), param_keys=keys)
    with seeded(seed, cfg.hw.device) if seed is not None else contextlib.nullcontext():
        nd_prior = prior.construct_prior(t_stab, len(keys), sweep_batch, walk_batch, segs, cfg.nd_params_bounds,
                                         num_iterations=n_iter, steady=False, n_max=max_sets, step=walk_step,
                                         state_dep_drift=cfg.state_dep_drift, log_mask=nd_log,
                                         min_cluster_size=cluster, min_samples=samples)

    with store.create("prior", cfg.keeping(cfg.framed_by), name=name, note=note, if_name_taken=if_name_taken) as w:
        file_manager.save_mix_dist(nd_prior, str(w.payload("prior.pt")), model=cfg.model, param_keys=keys)
        visualizers.visualize_dist(nd_prior, labels=_labels(cfg, spec, keys), title="Prior",
                                   sink=w.fig_sink(fig_sink))
        gmm = prior_parts.find_nd_gmm(nd_prior)
        w.fingerprints["gmm"] = prior_parts.gmm_fingerprint(nd_prior)
        knobs = {"num_iterations": n_iter, "sweep_batch": sweep_batch, "walk_batch": walk_batch, "max_sets": max_sets,
                 "walk_step": walk_step, "stability_units": units, "min_cluster_size": cluster,
                 "min_samples": samples, "seed": seed}
        w.config.update(knobs)
        w.body = {
            "gmm": {"n_components": int(gmm.mixture_distribution.probs.numel()) if gmm is not None else None,
                    "param_keys": keys,
                    "box": {"nd_lows": [float(b[0]) for _, b in cfg.params_dict.values()],
                            "nd_highs": [float(b[1]) for _, b in cfg.params_dict.values()],
                            "log_mask": [bool(v) for v in nd_log.tolist()]}},
            "sweep": dict(knobs),
            "stability": {"screen": SCREEN, "simulator": fused.SIMULATOR_VERSION,
                          "frame_interval": cfg.frame_interval, "iterations": n_iter,
                          "swept_kept": getattr(prior, "swept_kept", None),
                          "accepted_sets": getattr(prior, "accepted_sets", None)},
        }
    return store.load_prior(cfg, w.id)

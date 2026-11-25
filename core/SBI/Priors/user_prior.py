"""Stability-screened prior for user-defined models (SBI v2).

The three built-in priors (nadrowski/hopf/bp) are ~95% identical: only the concrete Simulator class,
the initial-condition shape, and the force-channel count differ. This ONE generic prior parametrizes
those over a registry.ModelSpec, reusing ``prior.Prior.construct_prior`` (the model-agnostic Sobol
stability screen -> HDBSCAN cluster -> GMM fit -> box bijection) unchanged.

Differences from the built-ins, by design:
  * The Simulator comes from ``registry.make_user_simulator`` (a UserSimulator around the compiled
    torch model), not a hardcoded class.
  * Initial conditions are the model's DECLARED starts, not a fixed ``randint(0, 10)`` -- a
    nondimensional user model can live on a unit scale that random 0..9 inits would blow straight past
    the divergence guard. A start declared as a number is broadcast across the batch; one declared as a
    range is drawn for each batch member from numpy's global RNG, where and as the built-ins draw theirs
    (``drawn_inits``). A model whose starts are all numbers screens every batch member from the same
    start, so with less diversity of starts; acceptable because stability is a parameter property and
    the transient washes the start out, except where the dynamics are slow enough to keep it.
  * The drive is a zero ``(batch, channels, T)`` tensor as wide as the model reads its drive
    (``CompiledUserModel.n_drive_channels``: one channel per entry point, or one per state variable for
    a model that declares none) -- SBI-eligible user models declare no entry point (spontaneous
    dynamics; see registry.is_sbi_user_model).
  * The dead ``BoxUniform`` list and the (never-taken) ``steady`` branch from the built-ins are dropped.

``_local_map`` implements the base's abstract INSTANCE method, reading ``self.spec`` and
``self.sweep_device``; ``construct_prior`` calls it as ``self._local_map(...)``. Like the built-ins, it
hands its simulation to the base's shared walk (``prior.Prior._walk``), which returns the kept points
sorted, so a user model's prior is reproducible from its points as a built-in's is.
"""

import numpy as np
import torch
from tqdm import tqdm

from core import registry
from core.Helpers.model_store import is_random_start
from core.SBI.Priors import prior


def declared_inits(spec) -> torch.Tensor:
    """The user model's declared initial conditions as a (1, n_vars) tensor (variable order), in single precision, for
    a model whose starts are all numbers. A start drawn at random has no one value: ``drawn_inits`` draws it."""
    drawn = [v.get("name") for v in spec.variables if is_random_start(v["init"])]
    if drawn:
        raise ValueError(f"The start of {drawn[0]!r} is drawn at random for each simulation, so it has no one value; "
                         f"drawn_inits draws it.")
    return torch.tensor([[float(v["init"]) for v in spec.variables]], dtype=torch.float32)


def drawn_inits(spec, n: int, rng, *, dtype: torch.dtype = torch.float32,
                device: torch.device = torch.device("cpu")) -> torch.Tensor:
    """The starts of ``n`` simulations of the user model ``spec``, an ``(n, n_vars)`` tensor in ``dtype`` on ``device``:
    each start declared as a number broadcast, and each declared as a range drawn for each of the ``n`` from ``rng`` --
    numpy's global RNG (the ``numpy.random`` module) or a ``numpy.random.RandomState``, whichever the built-ins' code
    draws from in the caller's place. Torch's generator is never drawn from.

    Variables whose starts share one form and one range are drawn together, in variable order, in one call, and the
    groups in the order of their first variable. That is how the built-in Nadrowski model draws its two positions,
    ``randint(0, 10, size=(n, 2))``, so a model declaring x and xa each a whole number from 0 to 9 and c at 0 starts,
    under one numpy seed, exactly as the built-in does: a whole draw from lo to hi is ``randint(lo, hi + 1)``, and a
    uniform one ``uniform(lo, hi)``.

    A model whose starts are all numbers draws nothing: ``rng`` is never called, and the starts are what every place
    made before a start could be drawn, the declared ones in single precision (``declared_inits``) moved to ``dtype``
    and broadcast as a view, so its runs, and everything seeded after them, are as they were. A number beside a range
    is that same single-precision value, so a fixed start does not change with its neighbours; a whole draw is exact."""
    variables = spec.variables
    if not any(is_random_start(v["init"]) for v in variables):
        return declared_inits(spec).to(dtype=dtype, device=device).expand(n, -1)
    starts = np.empty((n, len(variables)))
    groups = {}                                        # (draw, lo, hi) -> its variables' columns, in variable order
    for column, v in enumerate(variables):
        init = v["init"]
        if is_random_start(init):
            groups.setdefault((init["draw"], init["lo"], init["hi"]), []).append(column)
        else:
            starts[:, column] = np.float32(float(init))
    for (draw, lo, hi), columns in groups.items():
        size = (n, len(columns))
        starts[:, columns] = (rng.randint(int(lo), int(hi) + 1, size=size) if draw == "whole"
                              else rng.uniform(lo, hi, size=size))
    return torch.tensor(starts, dtype=dtype, device=device)


class UserPrior(prior.Prior):
    def __init__(self, spec, dtype: torch.dtype = torch.float32,
                 device: torch.device = torch.device('cpu')):
        super().__init__(dtype, device)
        self.spec = spec

    def _global_map(self, t: torch.Tensor, n_params: int, prior_bounds: list, segs: int,
                    batch_size: int, num_iterations: int, steady: bool, state_dep_drift: bool) -> list:
        t = t.to(dtype=self.dtype, device=self.device)
        if batch_size % num_iterations != 0:
            raise ValueError('batch_size must be divisible by num_iterations')
        curr_batch_size = batch_size // num_iterations

        lows = torch.tensor([b[0] for b in prior_bounds], dtype=self.dtype, device=self.device)
        highs = torch.tensor([b[1] for b in prior_bounds], dtype=self.dtype, device=self.device)
        engine = torch.quasirandom.SobolEngine(dimension=len(prior_bounds), scramble=True)
        unit_samples = engine.draw(batch_size).to(dtype=self.dtype, device=self.device)
        thetas = lows + unit_samples * (highs - lows)

        # Drawn once for the sweep, after the Sobol points, from numpy's global RNG: where and as
        # nadrowski_prior draws its own, so every round of the sweep screens from the same starts.
        inits_tensor = drawn_inits(self.spec, curr_batch_size, np.random, dtype=self.dtype, device=self.device)
        force = torch.zeros((curr_batch_size, self.spec.compiled.n_drive_channels, t.shape[0]),
                            dtype=self.dtype, device=self.device)

        stable_params, num_added = [], 0
        bar = tqdm(total=num_iterations, leave=False,
                   desc=f"Added {num_added} sets during global sweep")
        with torch.no_grad():
            for i in range(num_iterations):
                curr_thetas = thetas[i * curr_batch_size:(i + 1) * curr_batch_size]
                sim = registry.make_user_simulator(
                    self.spec, curr_thetas, force, inits_tensor, t,
                    segs=segs, batch_size=curr_batch_size, device=self.device)
                x = sim.simulate(state_dep_drift=state_dep_drift)[0, 0, :, :]   # (curr_batch, len(t))
                is_valid = torch.isfinite(x).all(dim=1)
                valid_params = curr_thetas[is_valid]
                num_added += int(valid_params.shape[0])
                bar.update()
                bar.set_description(f"Added {num_added} sets during global sweep")
                del x
                stable_params.extend(valid_params.detach().cpu().tolist())
        bar.close()
        return stable_params

    def _local_map(self, t: torch.Tensor, stable_params: list, batch_size: int, n_params: int,
                   n_max: int, step: float, segs: int, steady: bool, state_dep_drift: bool,
                   prior_bounds: list[tuple]) -> list:
        # self.sweep_device, not a hardcoded CPU. This method used to be a @staticmethod pinned to
        # torch.device('cpu'); measured 6.32 s per iteration there against 0.357 s on CUDA (17.7x),
        # and the walk is the larger share of a prior build's simulation. construct_prior resolves
        # the device once and falls back to the CPU when there is no accelerator.
        dtype, device = self.dtype, self.sweep_device
        t = t.to(dtype=dtype, device=device)

        # Drawn anew for the walk, once, from numpy's global RNG, as nadrowski_prior draws its own.
        inits = drawn_inits(self.spec, batch_size, np.random, dtype=dtype, device=device)
        force = torch.zeros((batch_size, self.spec.compiled.n_drive_channels, t.shape[0]), dtype=dtype,
                            device=device)

        def finite(thetas: torch.Tensor) -> torch.Tensor:
            sim = registry.make_user_simulator(
                self.spec, thetas, force, inits, t,
                segs=segs, batch_size=batch_size, device=device)
            x = sim.simulate(state_dep_drift=state_dep_drift)[0, 0, :, :]
            return torch.isfinite(x).all(dim=1)

        return self._walk(stable_params, prior_bounds, batch_size, n_params, n_max, step, finite)

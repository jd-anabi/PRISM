"""The identifiability report's arithmetic (core/SBI/identifiability.py): the coordinates a parameter is read in, the
covariance of a reader's replicates and its whitening, the derivatives by differences and by a cloud, and the Fisher
matrix read as eigenvalues, directions and angles. Everything here is numpy in double precision on the processor.

WHAT THESE LOCK DOWN.
    * A parameter is read in its log where its box's low end is above 0 and as it is where the box reaches 0 (for the
      typed 3D model's tier-1 box, s and delta_E), and the physical values come back from the coordinates.
    * The covariance of replicates is the sample covariance where they outnumber the numbers read, and Schafer and
      Strimmer's shrinkage towards its diagonal where they do not, the weight their analytic one, checked against the
      test's own float64 reference, the result positive definite.
    * Differences of a reader linear in the parameters, taken under common numbers, give its whitened Jacobian and
      its Fisher matrix exactly, with no noise; with independent replicates the noise is their differences' spread
      over the replicates, and it corrects the Fisher matrix, each against the test's own reference.
    * A cloud of offsets fitted with an intercept for each replicate recovers a linear reader's whitened Jacobian with
      no residual.
    * The weakest direction is the smallest eigenvalue's, read as powers of the parameters, the largest +1; angles
      between spans are 0 for one span and 90 degrees for orthogonal ones.

Nothing here simulates, touches the card or writes a file.
"""
import math

import numpy as np
import pytest

from core.SBI import identifiability
from tests._fixtures import typed_cfg

#: The cell master_spont_tier1's values, the typed 3D model's spontaneous cell on its tier-1 box.
CELL = {"k": 0.8, "n": 50.0, "beta": 14.1, "f_max": 1.32, "s": 0.95, "lam": 3.57, "temp": 1.5, "tau": 0.027,
        "tau_c": 0.268, "delta_E": 10.0, "x_scale": 62.14, "t_scale": 3.73, "T": 300.0}


def _schafer_strimmer(x: np.ndarray) -> float:
    """Schafer and Strimmer's analytic weight towards the diagonal, written from their own terms in float64: each column
    standardised with one degree of freedom taken, ``w_kij = z_ki z_kj``, the correlation ``r_ij = n / (n - 1)`` times
    the mean of ``w_kij`` over the rows and its variance's estimate ``n / (n - 1)^3`` times the sum over the rows of
    ``(w_kij - mean)^2``; the weight the sum of those variances over the sum of the squared correlations, both off the
    diagonal, clipped to [0, 1]."""
    n, p = x.shape
    z = (x - x.mean(axis=0)) / x.std(axis=0, ddof=1)
    w = z[:, :, None] * z[:, None, :]
    mean = w.mean(axis=0)
    r = n / (n - 1) * mean
    variance = n / (n - 1) ** 3 * ((w - mean) ** 2).sum(axis=0)
    off = ~np.eye(p, dtype=bool)
    return min(1.0, max(0.0, float(variance[off].sum() / (r[off] ** 2).sum())))


def test_log_coordinates_are_taken_above_0_and_a_box_reaching_0_stays_linear():
    """Each of the box's parameters, in its order, is read in its log where its low end is above 0, and as it is where
    the box reaches 0; the physical values come back from the coordinates."""
    cfg = typed_cfg("master_tier1.txt")
    names = list(cfg.params_dict) + list(cfg.rescale_params)
    flags = identifiability.logged(cfg)
    assert [n for n, f in zip(names, flags) if not f] == ["s", "delta_E"]
    x = np.array([[CELL[n] for n in names]])        # master_spont_tier1's values
    u = identifiability.coordinates(x, flags)
    assert u[0, names.index("s")] == 0.95 and u[0, names.index("k")] == math.log(0.8)
    assert np.allclose(identifiability.physical_from(u, flags), x, rtol=1e-12, atol=0)


def test_a_parameter_read_in_its_log_is_refused_at_or_below_0():
    """A parameter read in its log has no coordinate at 0 or below: refused, naming it by its place; one read as it is
    takes any finite value."""
    for value in (0.0, -0.5):
        with pytest.raises(ValueError, match="above 0"):
            identifiability.coordinates(np.array([[1.0, value]]), (True, True))
    assert identifiability.coordinates(np.array([[1.0, -0.5]]), (True, False)).tolist() == [[0.0, -0.5]]


def test_the_covariance_is_shrunk_towards_its_diagonal_only_where_replicates_are_not_more_than_numbers():
    """Replicates that outnumber the numbers give their sample covariance and no shrinkage; replicates that do not are
    shrunk towards the diagonal by the analytic weight, the variances kept and the covariances scaled, the result
    positive definite."""
    rng = np.random.default_rng(1)
    many = rng.normal(size=(64, 8))
    cov, weight = identifiability.shrunk_covariance(many)
    assert weight == 0.0 and np.array_equal(cov, np.cov(many, rowvar=False, ddof=1))
    few = rng.normal(size=(16, 40))      # _schafer_strimmer: the test's own float64 reference of the analytic weight
    cov, weight = identifiability.shrunk_covariance(few)
    s = np.cov(few, rowvar=False, ddof=1)
    assert 0.0 < weight <= 1.0 and weight == pytest.approx(_schafer_strimmer(few), abs=1e-12)
    assert np.allclose(cov, weight * np.diag(np.diag(s)) + (1 - weight) * s, rtol=0, atol=1e-12)
    assert np.linalg.eigvalsh(cov).min() > 0


def test_the_whitening_drops_the_columns_that_do_not_vary_and_whitens_the_rest():
    """A column whose variance over the replicates is at most the floor is dropped and counted; the rest are whitened
    by the inverse of the Cholesky factor of their covariance, so that their covariance after it is the identity."""
    rng = np.random.default_rng(3)
    samples = np.concatenate([rng.normal(size=(64, 3)) @ rng.normal(size=(3, 3)), np.full((64, 1), 2.5),
                              rng.normal(size=(64, 1))], axis=1)
    white = identifiability.whitening(samples)
    assert white.columns.tolist() == [0, 1, 2, 4] and white.dropped == 1 and white.shrinkage == 0.0
    kept = samples[:, white.columns] @ white.matrix.T
    assert np.allclose(np.cov(kept, rowvar=False, ddof=1), np.eye(4), rtol=0, atol=1e-12)
    assert np.allclose(np.tril(white.matrix), white.matrix, rtol=0, atol=0)


def test_differences_of_a_linear_reader_under_common_numbers_give_its_jacobian_and_fisher_exactly():
    """A reader linear in the parameters, ``y_r(u) = noise_r + A u``, with a column that never moves beside it: its
    differences at +h and -h under the same ``noise_r`` give the whitened Jacobian as their mean, no noise, and the
    Fisher matrix ``J.T @ J``."""
    rng = np.random.default_rng(2)
    a = rng.normal(size=(4, 3))
    h, replicates = 0.03, 32
    noise = rng.normal(size=(replicates, 4))
    u = rng.normal(size=3)

    def reader(at: np.ndarray) -> np.ndarray:
        return np.concatenate([noise + a @ at, np.zeros((replicates, 1))], axis=1)

    white = identifiability.whitening(reader(u))
    assert white.columns.tolist() == [0, 1, 2, 3] and white.dropped == 1
    steps = np.eye(3) * h
    plus = np.stack([reader(u + step) for step in steps])
    minus = np.stack([reader(u - step) for step in steps])
    got = identifiability.difference_reading(plus, minus, h, white)
    jacobian = white.matrix @ a[white.columns]
    assert got.step == h and got.replicates == replicates
    assert np.allclose(got.mean, jacobian.T, rtol=0, atol=1e-12)
    assert np.allclose(got.noise, 0.0, rtol=0, atol=1e-20)
    assert np.allclose(got.fisher, jacobian.T @ jacobian, rtol=0, atol=1e-12)
    assert np.allclose(got.signal, (jacobian ** 2).sum(axis=0), rtol=0, atol=1e-12)


def test_the_noise_of_independent_replicates_is_their_differences_trace_over_r_and_corrects_the_fisher():
    """With independent noise at +h and -h, each parameter's noise is the trace of its whitened differences' covariance
    over the replicates divided by their count, and the Fisher matrix is the mean differences' products less those
    traces of each pair's cross-covariance, each against the test's own float64 reference."""
    rng = np.random.default_rng(4)
    parameters, replicates, width, h = 3, 64, 4, 0.03
    a = rng.normal(size=(width, parameters))
    u = rng.normal(size=parameters)
    white = identifiability.whitening(rng.normal(size=(replicates, width)) + a @ u)
    steps = np.eye(parameters) * h
    plus = np.stack([0.05 * rng.normal(size=(replicates, width)) + a @ (u + step) for step in steps])
    minus = np.stack([0.05 * rng.normal(size=(replicates, width)) + a @ (u - step) for step in steps])
    got = identifiability.difference_reading(plus, minus, h, white)
    d = ((plus - minus) / (2 * h)) @ white.matrix.T
    mean = d.mean(axis=1)
    for j in range(parameters):
        assert got.noise[j] == pytest.approx(np.trace(np.cov(d[j], rowvar=False)) / replicates, abs=1e-12)
    crossed = np.zeros((parameters, parameters))
    for i in range(parameters):
        for j in range(parameters):
            total = 0.0
            for r in range(replicates):
                for w in range(width):
                    total += (d[i, r, w] - mean[i, w]) * (d[j, r, w] - mean[j, w])
            crossed[i, j] = total / (replicates - 1) / replicates
    assert np.allclose(got.fisher, mean @ mean.T - crossed, rtol=0, atol=1e-12)
    assert np.allclose(got.signal, (mean ** 2).sum(axis=1) - got.noise, rtol=0, atol=1e-12)
    assert np.allclose(got.mean, mean, rtol=0, atol=1e-12)


def test_the_cloud_with_an_intercept_for_each_replicate_recovers_a_linear_jacobian():
    """Values ``c_r + A delta`` at offsets ``delta`` about a point, ``c_r`` each replicate's own: the line fitted with an
    intercept for each replicate gives the whitened Jacobian, with no residual."""
    rng = np.random.default_rng(5)
    calls, replicates, parameters, width = 32, 16, 3, 4
    a = rng.normal(size=(width, parameters))
    intercepts = 10.0 * rng.normal(size=(replicates, width))
    offsets = 0.05 * rng.normal(size=(calls, replicates, parameters))
    values = intercepts[None] + offsets @ a.T
    white = identifiability.whitening(rng.normal(size=(64, width)) @ rng.normal(size=(width, width)))
    got = identifiability.cloud_reading(values, offsets, white)
    jacobian = white.matrix @ a[white.columns]
    assert got.replicates == replicates and got.sets == calls
    assert np.allclose(got.jacobian, jacobian, rtol=0, atol=1e-10)
    assert got.residual == pytest.approx(0.0, abs=1e-18)
    assert np.allclose(got.fisher, jacobian.T @ jacobian, rtol=0, atol=1e-8)


def test_the_weakest_direction_is_the_smallest_eigenvalues_read_as_powers():
    """The directions come weakest first, each its eigenvalue and its eigenvector read as powers of the parameters, each
    component over its parameter's spread, scaled so that the largest in size is +1, the largest first."""
    out = identifiability.directions(np.diag([4.0, 0.01, 1.0]), ["a", "b", "c"], np.array([1.0, 2.0, 0.5]))
    assert [d["eigenvalue"] for d in out] == [0.01, 1.0, 4.0]
    assert out[0]["loadings"][0] == {"name": "b", "power": 1.0}
    assert identifiability.eigenvalues(np.diag([4.0, 0.01, 1.0])) == [0.01, 1.0, 4.0]


def test_angles_are_0_for_one_span_and_90_for_orthogonal_spans():
    """The principal angles between two spans, in degrees: 0 for two bases of one span, 90 for orthogonal spans."""
    rng = np.random.default_rng(7)
    a = rng.normal(size=(6, 2))
    assert np.allclose(identifiability.angles(a, a @ rng.normal(size=(2, 2))), 0.0, rtol=0, atol=1e-6)
    eye = np.eye(4)
    assert np.allclose(identifiability.angles(eye[:, :2], eye[:, 2:]), 90.0, rtol=0, atol=1e-12)

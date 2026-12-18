"""The identifiability report's arithmetic (core/SBI/identifiability.py): the coordinates a parameter is read in, the
covariance of a reader's replicates and its whitening, the derivatives by differences and by a cloud, and the Fisher
matrix read as eigenvalues, directions and angles. Everything here is numpy in double precision on the processor.

WHAT THESE LOCK DOWN.
    * A parameter is read in its log where its box's low end is above 0 and as it is where the box reaches 0 (for the
      typed 3D model's tier-1 box, s and delta_E), and the physical values come back from the coordinates.
    * The covariance of replicates is the sample covariance where they outnumber the numbers read by three or more, and
      Schafer and Strimmer's shrinkage towards its diagonal where they do not, the weight their analytic one, checked
      against the test's own float64 reference, the result positive definite.
    * Where the sample covariance is taken as it is, the whitening scales the precision by the inverse-Wishart factor,
      so that the whitened squared length of a fixed vector is unbiased over Gaussian replicates of known covariance,
      within a few standard errors of a seeded mean, and records its own relative error, sqrt(2 / (R - W - 4)),
      unbounded where R - W is 4 or less; where it is shrunk, no factor is applied and no error recorded.
    * Differences of a reader linear in the parameters, taken under common numbers, give its whitened Jacobian and
      its Fisher matrix exactly, with no noise; with independent replicates the noise is their differences' spread
      over the replicates, and it corrects the Fisher matrix, each against the test's own reference.
    * Each diagonal entry's standard error is its formula's, against the test's own loops, and over seeded simulations
      it covers the entry at two errors nine times in ten or more, neither too narrow nor too wide, for a parameter
      learned, one learned weakly and one that moves only the replicates' spread; the noise taken off is not it.
    * A cloud of offsets fitted with an intercept for each replicate recovers a linear reader's whitened Jacobian with
      no residual; its Fisher matrix, corrected by the slopes' covariance clustered by replicate, is unbiased under
      common numbers, whether the replicates' residuals are independent or each replicate keeps a slope of its own, a
      parameter the reader does not see read at 0 and no pair of parameters read as tied, and is the clustered
      correction to the bit, its R/(R - 1) among it; and offsets that do not span every parameter are refused.
    * The weakest direction is the smallest eigenvalue's, each component over its parameter's spread (a power where
      the coordinate is a log), the largest +1, off the axes as on them; angles between spans are 0 for one span and
      90 degrees for orthogonal ones, and between two Fisher matrices' weakest one, two and three directions the
      largest of them; a step and a count given as numpy's numbers are taken.
    * The principal directions of a posterior covariance against a prior's are the generalised eigenvectors, narrowest
      first, each narrowing the square root of its eigenvalue and its loadings the eigenvector's powers, the largest
      +1: the axes for a diagonal pair, and for a mixed pair a functional whose spread falls by its narrowing.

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
    takes any finite value; and a value that is not finite is refused wherever it stands, NaN among them, which no
    comparison with 0 catches."""
    for value in (0.0, -0.5):
        with pytest.raises(ValueError, match="above 0"):
            identifiability.coordinates(np.array([[1.0, value]]), (True, True))
    assert identifiability.coordinates(np.array([[1.0, -0.5]]), (True, False)).tolist() == [[0.0, -0.5]]
    for value in (math.nan, math.inf, -math.inf):
        for flags in ((True, True), (True, False)):
            with pytest.raises(ValueError, match="finite"):
                identifiability.coordinates(np.array([[1.0, value]]), flags)


def test_the_covariance_is_shrunk_towards_its_diagonal_only_where_replicates_do_not_outnumber_the_numbers_by_three():
    """Replicates that outnumber the numbers by three or more give their sample covariance and no shrinkage, eleven
    replicates of eight numbers among them; replicates that do not (sixteen of forty, and ten of eight, where the factor
    that unbiases the inverse is not above 0) are shrunk towards the diagonal by the analytic weight, the variances
    kept and the covariances scaled, the result positive definite."""
    rng = np.random.default_rng(1)
    for many in (rng.normal(size=(64, 8)), rng.normal(size=(11, 8))):
        cov, weight = identifiability.shrunk_covariance(many)
        assert weight == 0.0 and np.array_equal(cov, np.cov(many, rowvar=False, ddof=1)), many.shape
    for few in (rng.normal(size=(16, 40)), rng.normal(size=(10, 8))):
        # _schafer_strimmer: the test's own float64 reference of the analytic weight
        cov, weight = identifiability.shrunk_covariance(few)
        s = np.cov(few, rowvar=False, ddof=1)
        assert 0.0 < weight <= 1.0 and weight == pytest.approx(_schafer_strimmer(few), abs=1e-12), few.shape
        assert np.allclose(cov, weight * np.diag(np.diag(s)) + (1 - weight) * s, rtol=0, atol=1e-12), few.shape
        assert np.linalg.eigvalsh(cov).min() > 0, few.shape


def test_the_whitening_drops_the_columns_that_do_not_vary_and_whitens_the_rest():
    """A column whose variance over the replicates is at most the floor is dropped and counted; the rest are whitened
    by the inverse of the Cholesky factor of their covariance scaled by the square root of the inverse-Wishart factor,
    (64 - 4 - 2) / (64 - 1) for 64 replicates of the four numbers kept, so that their covariance after it is that
    factor times the identity."""
    rng = np.random.default_rng(3)
    samples = np.concatenate([rng.normal(size=(64, 3)) @ rng.normal(size=(3, 3)), np.full((64, 1), 2.5),
                              rng.normal(size=(64, 1))], axis=1)
    white = identifiability.whitening(samples)
    assert white.columns.tolist() == [0, 1, 2, 4] and white.dropped == 1 and white.shrinkage == 0.0
    assert white.factor == 58 / 63
    assert white.relative_error == math.sqrt(2 / (64 - 4 - 4))
    kept = samples[:, white.columns] @ white.matrix.T
    assert np.allclose(np.cov(kept, rowvar=False, ddof=1), white.factor * np.eye(4), rtol=0, atol=1e-12)
    assert np.allclose(np.tril(white.matrix), white.matrix, rtol=0, atol=0)


def test_the_whitened_squared_length_of_a_fixed_vector_is_unbiased_for_gaussian_replicates_of_known_covariance():
    """Over 4,000 sets of 24 Gaussian replicates of eight numbers of one known covariance, the whitened squared length
    of one fixed vector averages its true value, ``d^T Sigma^-1 d``, within four standard errors of the mean; without
    the inverse-Wishart factor, (24 - 8 - 2) / (24 - 1), the mean would be 23/14 of it, more than ten standard errors
    above. Where the replicates do not outnumber the numbers by three or more the covariance is shrunk and no factor is
    applied."""
    rng = np.random.default_rng(5)
    width, replicates, trials = 8, 24, 4000
    a = rng.normal(size=(width, width))
    sigma = a @ a.T + 0.5 * np.eye(width)
    cholesky = np.linalg.cholesky(sigma)
    d = rng.normal(size=width)
    truth = float(d @ np.linalg.solve(sigma, d))
    lengths = np.empty(trials)
    for trial in range(trials):
        white = identifiability.whitening(rng.normal(size=(replicates, width)) @ cholesky.T)
        assert white.shrinkage == 0.0 and white.factor == (replicates - width - 2) / (replicates - 1)
        lengths[trial] = float(np.sum(white.apply(d) ** 2))
    mean, error = float(lengths.mean()), float(lengths.std(ddof=1) / math.sqrt(trials))
    assert abs(mean - truth) < 4 * error, (mean, truth, error)
    assert mean / white.factor - truth > 10 * error, (mean / white.factor, truth, error)
    for few in (width + 1, width + 2):
        white = identifiability.whitening(rng.normal(size=(few, width)) @ cholesky.T)
        assert white.shrinkage > 0.0 and white.factor == 1.0, few


def test_a_number_that_repeats_another_or_sums_others_is_refused_whatever_the_rounding():
    """Eight replicates of three numbers and a fourth that repeats the first, or is the sum of the first two, taken as
    they are: their covariance is not positive definite, refused at every one of 50 seeds, however the rounding of its
    Cholesky factor falls (left to the factor alone, some of them pass with a pivot of rounding)."""
    for seed in range(50):
        rng = np.random.default_rng(seed)
        three = rng.normal(size=(8, 3))
        for fourth in (three[:, :1], three[:, :1] + three[:, 1:2]):
            with pytest.raises(ValueError, match="not positive definite"):
                identifiability.whitening(np.concatenate([three, fourth], axis=1))


def test_the_whitenings_relative_error_is_recorded_where_its_covariance_is_taken_as_it_is():
    """The relative error the whitening's own sampling leaves a whitened squared length, sqrt(2 / (R - W - 4)) for R
    replicates of the W numbers kept, is recorded where the sample covariance is taken as it is; where the replicates
    outnumber the numbers by three or four it has no bound (infinite); where the covariance is shrunk, or nothing is
    kept, none is recorded."""
    rng = np.random.default_rng(19)
    for rows, want in ((40, math.sqrt(2 / (40 - 8 - 4))), (13, math.sqrt(2 / 1)), (12, math.inf), (11, math.inf)):
        white = identifiability.whitening(rng.normal(size=(rows, 8)))
        assert white.shrinkage == 0.0 and white.relative_error == want, rows
    assert identifiability.whitening(rng.normal(size=(10, 8))).relative_error is None
    assert identifiability.whitening(np.ones((12, 3))).relative_error is None


def _reader_at(rng, a, b, sigma_root, replicates: int, h: float):
    """Each parameter's replicates at +h and -h of a reader ``y_r(u) = A u + (1 + B u) eps_r``, ``eps_r`` of covariance
    ``sigma_root sigma_root^T`` and common to every step, and a whitening from replicates of their own: (plus, minus,
    white)."""
    width, parameters = a.shape
    eps = rng.normal(size=(replicates, width)) @ sigma_root.T
    white = identifiability.whitening(rng.normal(size=(replicates, width)) @ sigma_root.T)
    plus, minus = np.empty((parameters, replicates, width)), np.empty((parameters, replicates, width))
    for j in range(parameters):
        u = np.zeros(parameters)
        u[j] = h
        plus[j] = (a @ u)[None] + (1.0 + b @ u)[None] * eps
        minus[j] = (a @ -u)[None] + (1.0 + b @ -u)[None] * eps
    return plus, minus, white


def test_each_diagonal_entrys_error_is_the_formulas_over_the_replicates_and_the_whitening():
    """Each diagonal entry's standard error is the square root of the larger of ``4 D^T C D / R - 2 tr(C^2) / R^2`` and
    ``2 tr(C^2) / R^2`` (``C`` the covariance of the parameter's whitened differences over the R replicates, ``D``
    their mean), plus the whitening's relative error times the entry, squared, where the entry is above 0: each against
    the test's own float64 loops; and where the whitening counts no error (as a shrunk one), the first term alone."""
    rng = np.random.default_rng(23)
    a, b = rng.normal(size=(5, 3)), np.array([[0.0, 1.0, 0.3]] * 5)
    plus, minus, white = _reader_at(rng, a, b, np.eye(5), 24, 0.03)
    got = identifiability.difference_reading(plus, minus, 0.03, white)
    d = white.apply(plus - minus) / 0.06
    for plain in (False, True):
        reading = got if not plain else identifiability.difference_reading(
            plus, minus, 0.03, identifiability.Whitening(columns=white.columns, matrix=white.matrix,
                                                         shrinkage=0.0, dropped=0, factor=white.factor))
        for j in range(3):
            mean = d[j].mean(axis=0)
            c = np.zeros((5, 5))
            for r in range(24):
                c += np.outer(d[j, r] - mean, d[j, r] - mean) / 23
            squares = float(np.trace(c @ c)) / 24 ** 2
            variance = max(4 * float(mean @ c @ mean) / 24 - 2 * squares, 2 * squares)
            information = reading.fisher[j, j]
            if not plain and information > 0:
                variance += (white.relative_error * information) ** 2
            assert reading.error[j] == pytest.approx(math.sqrt(variance), rel=1e-12), (plain, j)


def test_each_diagonal_entrys_error_covers_it_for_a_learned_a_weakly_learned_and_a_noise_only_parameter():
    """Over 300 seeded points of a reader of 16 numbers read over 256 replicates, ``y_r(u) = A u + (1 + B u) eps_r``,
    the noise common to every step and the whitening from replicates of its own: a parameter the reader learns (its
    information about 110), one it learns weakly (about 0.04, some three errors above 0) and one that moves only the
    replicates' spread (0): each diagonal entry lies within two of its errors of its truth in 90 % of the points or
    more, and its mean error is within a third of the entries' own spread, so that the error neither fails to cover
    nor covers by being wide. The noise taken off is not that error: for the parameter that moves only the spread it
    is more than twice the entries' spread (the square root of half the numbers kept, for a spread alike in each), and
    for the one learned it is far below it."""
    rng = np.random.default_rng(29)
    width, replicates, trials, h = 16, 256, 300, 0.03
    root = np.linalg.cholesky(np.eye(width) + 0.3 * np.ones((width, width)) / width)
    a = np.zeros((width, 3))
    a[:, 0] = 3.0 * rng.normal(size=width)
    a[:, 2] = 0.05 * rng.normal(size=width)
    b = np.zeros((width, 3))
    b[:, 1], b[:, 2] = 2.0, 0.5
    truth = np.diag(a.T @ np.linalg.solve(root @ root.T, a))
    fisher, error, noise = np.empty((trials, 3)), np.empty((trials, 3)), np.empty((trials, 3))
    for trial in range(trials):
        plus, minus, white = _reader_at(rng, a, b, root, replicates, h)
        got = identifiability.difference_reading(plus, minus, h, white)
        fisher[trial], error[trial], noise[trial] = np.diag(got.fisher), got.error, got.noise
    assert truth[0] > 50 and 0.02 < truth[2] < 0.1 and truth[1] == 0.0, truth
    spread = fisher.std(axis=0, ddof=1)
    for j, what in enumerate(("learned", "moves only the spread", "learned weakly")):
        covered = float(np.mean(np.abs(fisher[:, j] - truth[j]) <= 2 * error[:, j]))
        assert covered >= 0.90, (what, covered)
        assert 0.75 < float(error[:, j].mean()) / spread[j] < 4 / 3, (what, error[:, j].mean(), spread[j])
    assert noise[:, 1].mean() > 2 * spread[1] and noise[:, 0].mean() < 0.01 * spread[0], (noise.mean(axis=0), spread)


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
    """Values ``c_r + A delta`` at offsets ``delta`` about a point, ``c_r`` each replicate's own: the line fitted with
    an intercept for each replicate gives the whitened Jacobian, with no residual."""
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


def _plain(width: int) -> "identifiability.Whitening":
    """A whitening that keeps every number as it is."""
    return identifiability.Whitening(columns=np.arange(width), matrix=np.eye(width), shrinkage=0.0, dropped=0)


def test_the_clouds_fisher_matrix_is_unbiased_under_common_numbers_in_both_models_of_its_residuals():
    """Over 300 seeded clouds of 16 sets of 32 replicates, three parameters and four numbers, the first parameter one
    the reader does not see: in a model of independent residuals and in one where each replicate keeps a slope of its
    own (so that its residuals are tied through it, as common numbers tie them), the mean Fisher matrix is the true one
    within four standard errors in every entry, the unseen parameter's at 0 and every pair's off the diagonal; and the
    slopes' own product, uncorrected, reads the unseen parameter far above 0 in the second model, the bias the
    correction takes off."""
    rng = np.random.default_rng(11)
    calls, replicates, parameters, width, trials = 16, 32, 3, 4, 300
    a = 0.3 * rng.normal(size=(width, parameters))
    a[:, 0] = 0.0
    true = a.T @ a
    for model in ("independent", "a slope of its own"):
        fisher, product = [], []
        for _ in range(trials):
            intercepts = 3.0 * rng.normal(size=(replicates, width))
            offsets = 0.05 * rng.normal(size=(calls, replicates, parameters))
            values = intercepts[None] + offsets @ a.T
            if model == "independent":
                values = values + 0.05 * rng.normal(size=(calls, replicates, width))
            else:
                own = 0.5 * rng.normal(size=(replicates, width, parameters))
                values = values + np.einsum("rwp,krp->krw", own, offsets)
            got = identifiability.cloud_reading(values, offsets, _plain(width))
            fisher.append(got.fisher)
            product.append(got.jacobian.T @ got.jacobian)
        fisher, product = np.array(fisher), np.array(product)
        bias = fisher.mean(axis=0) - true
        error = fisher.std(axis=0, ddof=1) / math.sqrt(trials)
        assert abs(bias[0, 0]) < 4 * error[0, 0], (model, bias, error)
        assert (np.abs(bias) < 4 * error).all(), (model, bias, error)
        if model != "independent":
            lifted = product[:, 0, 0].mean()
            assert lifted > 10 * product[:, 0, 0].std(ddof=1) / math.sqrt(trials), lifted


def test_the_clouds_correction_is_the_slopes_covariance_clustered_by_replicate_to_the_bit():
    """Five replicates read at six sets of offsets in two parameters, two numbers each, the values no line: the Fisher
    matrix is ``J^T J`` less, summed over the numbers,
    ``(X^T X)^-1 [sum_r X_r^T e_rw e_rw^T X_r] (X^T X)^-1 R/(R - 1)``,
    each replicate's offsets and residuals centred over its sets, by the test's own float64 loops, to 1e-12: a dropped
    ``R/(R - 1)`` or a transposed inverse fails it."""
    rng = np.random.default_rng(37)
    sets, replicates, parameters, width = 6, 5, 2, 2
    offsets = rng.normal(size=(sets, replicates, parameters))
    values = rng.normal(size=(sets, replicates, width))
    got = identifiability.cloud_reading(values, offsets, _plain(width))
    x = offsets - offsets.mean(axis=0)
    y = values - values.mean(axis=0)
    flat_x, flat_y = x.reshape(-1, parameters), y.reshape(-1, width)
    slopes = np.linalg.solve(flat_x.T @ flat_x, flat_x.T @ flat_y)
    residuals = y - np.einsum("krp,pw->krw", x, slopes)
    inverse = np.linalg.inv(flat_x.T @ flat_x)
    taken = np.zeros((parameters, parameters))
    for w in range(width):
        middle = np.zeros((parameters, parameters))
        for r in range(replicates):
            score = x[:, r, :].T @ residuals[:, r, w]
            middle += np.outer(score, score)
        taken += inverse @ middle @ inverse * replicates / (replicates - 1)
    assert np.allclose(got.jacobian, slopes.T, rtol=0, atol=1e-12)
    assert np.allclose(got.fisher, slopes @ slopes.T - taken, rtol=0, atol=1e-12)


def test_a_cloud_whose_offsets_do_not_span_every_parameter_is_refused():
    """Offsets that leave a parameter unmoved, or move two parameters together, give no slope for each: refused before
    anything is fitted, as the module refuses its other degenerate inputs."""
    rng = np.random.default_rng(13)
    values = rng.normal(size=(8, 4, 3))
    for how in ("still", "together"):
        offsets = rng.normal(size=(8, 4, 3))
        offsets[..., 2] = 0.0 if how == "still" else offsets[..., 1]
        with pytest.raises(ValueError, match="span"):
            identifiability.cloud_reading(values, offsets, _plain(3))


def test_numpys_numbers_are_taken_for_the_step_and_the_count_and_a_truth_value_is_not():
    """A step given as numpy's float32 and a count as its int64 are taken as Python's numbers are; True is refused for
    either, numpy's or Python's."""
    rng = np.random.default_rng(17)
    plus, minus = rng.normal(size=(2, 8, 3)), rng.normal(size=(2, 8, 3))
    got = identifiability.difference_reading(plus, minus, np.float32(0.03), _plain(3))
    assert got.step == float(np.float32(0.03))
    assert len(identifiability.directions(np.eye(3), ["a", "b", "c"], np.ones(3), count=np.int64(2))) == 2
    for truth in (True, np.bool_(True)):
        with pytest.raises(ValueError, match="step"):
            identifiability.difference_reading(plus, minus, truth, _plain(3))
        with pytest.raises(ValueError, match="whole number"):
            identifiability.directions(np.eye(3), ["a", "b", "c"], np.ones(3), count=truth)


def test_the_weakest_direction_is_the_smallest_eigenvalues_read_as_powers():
    """The directions come weakest first, each its eigenvalue and its eigenvector read as powers of the parameters, each
    component over its parameter's spread, scaled so that the largest in size is +1, the largest first."""
    out = identifiability.directions(np.diag([4.0, 0.01, 1.0]), ["a", "b", "c"], np.array([1.0, 2.0, 0.5]))
    assert [d["eigenvalue"] for d in out] == [0.01, 1.0, 4.0]
    assert out[0]["loadings"][0] == {"name": "b", "power": 1.0}
    assert identifiability.eigenvalues(np.diag([4.0, 0.01, 1.0])) == [0.01, 1.0, 4.0]


def test_a_weakest_direction_off_the_axes_is_its_eigenvector_over_the_spreads():
    """The Fisher matrix ``[[2, 1], [1, 2]]``, whose weakest eigenvector, of eigenvalue 1, is along (1, -1): over the
    spreads (1, 2) its components read (1, -1/2), the first the largest; over the spreads (2, 1), (1/2, -1), scaled by
    the second, the largest, and listed first. Multiplying by the spreads, or leaving them out, gives other numbers in
    one of the two at least."""
    fisher = np.array([[2.0, 1.0], [1.0, 2.0]])
    for spread, want in (((1.0, 2.0), [("a", 1.0), ("b", -0.5)]), ((2.0, 1.0), [("b", 1.0), ("a", -0.5)])):
        (weakest,) = identifiability.directions(fisher, ["a", "b"], np.array(spread), count=1)
        assert weakest["eigenvalue"] == pytest.approx(1.0, abs=1e-12)
        got = [(one["name"], one["power"]) for one in weakest["loadings"]]
        assert [name for name, _power in got] == [name for name, _power in want], spread
        assert [power for _name, power in got] == pytest.approx([power for _name, power in want], abs=1e-12), spread


def test_the_weakest_angles_are_between_the_spans_of_each_matrixs_weakest_directions():
    """The largest principal angle between the spans of two Fisher matrices' weakest one, two and three eigenvectors:
    0 for a matrix and itself; for diag(1, 2, 3, 4) against diag(2, 1, 3, 4), 90 degrees between their weakest
    directions (the first axis against the second) and 0 between their weakest two and three, which span the same
    axes; and for any pair the angles ``angles`` gives between the eigenvectors as numpy reads them."""
    rng = np.random.default_rng(31)
    a = rng.normal(size=(5, 5))
    fisher = a @ a.T
    assert identifiability.weakest_angles(fisher, fisher) == pytest.approx([0.0, 0.0, 0.0], abs=1e-6)
    got = identifiability.weakest_angles(np.diag([1.0, 2.0, 3.0, 4.0]), np.diag([2.0, 1.0, 3.0, 4.0]))
    assert got == pytest.approx([90.0, 0.0, 0.0], abs=1e-9)
    other = rng.normal(size=(5, 5))
    other = other @ other.T
    one, two = np.linalg.eigh(fisher)[1], np.linalg.eigh(other)[1]
    want = [float(np.max(identifiability.angles(one[:, :k], two[:, :k]))) for k in (1, 2, 3)]
    assert identifiability.weakest_angles(fisher, other) == pytest.approx(want, abs=1e-12)
    assert len(identifiability.weakest_angles(np.eye(2), np.eye(2))) == 2


def test_the_generalised_directions_of_a_diagonal_pair_are_the_axes():
    """A posterior covariance of diag(0.25, 1, 0.01) against a prior of the identity has the axes as its principal
    directions, narrowest first: the third parameter's, narrowed to 0.1 of the prior's spread, then the first's, to
    0.5, then the second's, not narrowed; each direction's loadings the parameters' powers, the largest +1 and the
    others 0, the largest first and ties in the box's order. A pair of other shapes is refused."""
    read = identifiability.generalised_directions(np.diag([0.25, 1.0, 0.01]), np.eye(3), ["a", "b", "c"])
    assert [entry["narrowing"] for entry in read] == pytest.approx([0.1, 0.5, 1.0], rel=1e-12)
    assert [entry["loadings"] for entry in read] == [
        [{"name": "c", "power": 1.0}, {"name": "a", "power": 0.0}, {"name": "b", "power": 0.0}],
        [{"name": "a", "power": 1.0}, {"name": "b", "power": 0.0}, {"name": "c", "power": 0.0}],
        [{"name": "b", "power": 1.0}, {"name": "a", "power": 0.0}, {"name": "c", "power": 0.0}]]
    # a direction that mixes two parameters reads as a product of their powers, against a prior that is not the
    # identity: the functional's posterior spread over its prior spread is its narrowing
    prior = np.array([[2.0, 0.3], [0.3, 1.0]])
    posterior = np.array([[0.5, 0.1], [0.1, 0.4]])
    (narrowest, widest) = identifiability.generalised_directions(posterior, prior, ["k", "tau"])
    for entry in (narrowest, widest):
        power = np.array([next(one["power"] for one in entry["loadings"] if one["name"] == name)
                          for name in ("k", "tau")])
        assert max(abs(power)) == 1.0
        assert math.sqrt((power @ posterior @ power) / (power @ prior @ power)) == pytest.approx(entry["narrowing"])
    assert narrowest["narrowing"] < widest["narrowing"]
    for bad in ((np.eye(2), np.eye(3), ["a", "b"]), (np.eye(2), np.eye(2), ["a"]),
                (np.full((2, 2), np.nan), np.eye(2), ["a", "b"])):
        with pytest.raises(ValueError):
            identifiability.generalised_directions(*bad)


def test_angles_are_0_for_one_span_and_90_for_orthogonal_spans():
    """The principal angles between two spans, in degrees: 0 for two bases of one span, 90 for orthogonal spans."""
    rng = np.random.default_rng(7)
    a = rng.normal(size=(6, 2))
    assert np.allclose(identifiability.angles(a, a @ rng.normal(size=(2, 2))), 0.0, rtol=0, atol=1e-6)
    eye = np.eye(4)
    assert np.allclose(identifiability.angles(eye[:, :2], eye[:, 2:]), 90.0, rtol=0, atol=1e-12)

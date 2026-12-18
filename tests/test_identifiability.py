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
      unbounded where R - W is 4 or less; where it is shrunk, no factor is applied and no error recorded. It keeps a
      whitening of each half of the replicates where each half outnumbers the numbers by five or more.
    * A number that repeats another, or sums others, is left out of the whitening and counted apart from the numbers
      dropped, whatever the rounding, and a reader with it reads what the reader without it reads.
    * Differences of a reader linear in the parameters, taken under common numbers, give its whitened Jacobian and
      its Fisher matrix exactly, with no noise and nothing from the scatter; with independent replicates the noise is
      their differences' spread over the replicates, and it corrects the mean's Fisher matrix, each against the test's
      own reference.
    * A parameter that moves the replicates' covariance reads the normal reader's information of it: 2W for a scale of
      the noise and W/2 for its log variance, on W numbers, off the diagonal as on it, beside the mean's information
      where the parameter moves both, over seeded simulations.
    * Each diagonal entry is the mean over pairs of distinct replicates of one kernel, the mean's and the scatter's,
      and its standard error over the replicates Hoeffding's unbiased estimate of that mean's variance, against the
      test's own loops; with the halves' whitenings the scatter's whitening error is the inverse Wishart's, against
      the test's own arithmetic; and over seeded simulations the error covers the entry at two errors nine times in
      ten or more, neither too narrow nor too wide, for parameters learned through the mean, through a scale of the
      noise, through its spread along one direction, through both, weakly through both, and one that only turns the
      noise.
    * Under a whitening with no halves, taken as it is, shrunk or made by hand, the scatter is not read and says why:
      the reading is the mean's part alone with its error, against the test's own loops, and over seeded simulations
      that error is finite and covers the mean's part nine times in ten or more.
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
import itertools
import math

import numpy as np
import pytest
import scipy.linalg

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


def test_a_number_that_repeats_another_or_sums_others_is_left_out_counted_and_reads_as_without_it():
    """Eight replicates of three numbers and a fourth that repeats the first, or is the sum of the first two, taken as
    they are: at every one of 50 seeds, however the rounding of a Cholesky factor falls (left to the factor alone, some
    pass with a pivot of rounding), the fourth is left out and counted as repeating others, apart from the numbers
    dropped, the width four, and the three are whitened as they are alone, the inverse-Wishart factor and its error
    those of the three kept; a copy put first is kept and the number it copies left out. A reader of three numbers in
    two parameters read by differences over 40 replicates, its whitening from 40 of its own, with such a fourth number
    beside them reads the same information, each part and each error, as without it, to rounding."""
    for seed in range(50):
        rng = np.random.default_rng(seed)
        three = rng.normal(size=(8, 3))
        alone = identifiability.whitening(three)
        for fourth in (three[:, :1], three[:, :1] + three[:, 1:2]):
            white = identifiability.whitening(np.concatenate([three, fourth], axis=1))
            assert white.columns.tolist() == [0, 1, 2] and (white.repeated, white.dropped, white.width) == (1, 0, 4)
            assert white.factor == alone.factor == 3 / 7 and white.relative_error == alone.relative_error, seed
            assert np.allclose(white.matrix, alone.matrix, rtol=1e-10, atol=1e-12), seed
        first = identifiability.whitening(np.concatenate([three[:, 2:], three], axis=1))
        assert first.columns.tolist() == [0, 1, 2] and first.repeated == 1, seed
    rng = np.random.default_rng(53)
    a, b = rng.normal(size=(3, 2)), np.array([[0.4, 0.0]] * 3)
    eps, own = rng.normal(size=(40, 3)), rng.normal(size=(40, 3))
    plus = np.stack([a @ (0.03 * e) + (1.0 + b @ (0.03 * e)) * eps for e in np.eye(2)])
    minus = np.stack([a @ (-0.03 * e) + (1.0 - b @ (0.03 * e)) * eps for e in np.eye(2)])
    want = identifiability.difference_reading(plus, minus, 0.03, identifiability.whitening(own))
    for extra in (lambda x: x[..., :1], lambda x: x[..., :1] + x[..., 1:2]):
        white = identifiability.whitening(np.concatenate([own, extra(own)], axis=1))
        assert white.repeated == 1 and len(white.halves) == 2
        got = identifiability.difference_reading(np.concatenate([plus, extra(plus)], axis=-1),
                                                 np.concatenate([minus, extra(minus)], axis=-1), 0.03, white)
        for field in ("fisher", "fisher_mean", "scatter", "error"):
            assert np.allclose(getattr(got, field), getattr(want, field), rtol=1e-9, atol=1e-12), field
    assert want.scatter[0, 0] > 0.0 and np.allclose(want.fisher, want.fisher_mean + want.scatter, rtol=0, atol=1e-12)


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


def test_the_whitening_keeps_one_of_each_half_where_each_half_outnumbers_the_numbers_by_five():
    """Thirty replicates of eight numbers, taken as they are, freedom 30 - 1 - 8 = 21: the first fifteen and the last
    fifteen each give a whitening of their own, freedom 6, each whitening its own half's sample covariance to its own
    inverse-Wishart factor, (15 - 8 - 2) / 14, times the identity. Twenty-six replicates (halves of thirteen, freedom
    4) still give them; twenty-four (halves of twelve, freedom 3) do not, nor does a covariance shrunk, which has no
    freedom."""
    rng = np.random.default_rng(43)
    samples = rng.normal(size=(30, 8)) @ rng.normal(size=(8, 8))
    white = identifiability.whitening(samples)
    assert white.freedom == 21 and [half.freedom for half in white.halves] == [6, 6]
    for half, rows in zip(white.halves, (samples[:15], samples[15:])):
        whitened = rows @ half.matrix.T
        assert np.allclose(np.cov(whitened, rowvar=False, ddof=1), (15 - 8 - 2) / 14 * np.eye(8), rtol=0, atol=1e-10)
        assert np.allclose(np.tril(half.matrix), half.matrix, rtol=0, atol=0)
    assert [half.freedom for half in identifiability.whitening(rng.normal(size=(26, 8))).halves] == [4, 4]
    assert identifiability.whitening(rng.normal(size=(24, 8))).halves == ()
    shrunk = identifiability.whitening(rng.normal(size=(9, 8)))
    assert shrunk.shrinkage > 0.0 and shrunk.halves == () and shrunk.freedom is None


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


def _kernel(plus: np.ndarray, minus: np.ndarray, h: float, white, first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """One parameter's kernel over pairs of its R replicates, by the test's own loops: ``plus`` and ``minus`` (R,
    numbers) its readings at +h and -h, ``d_r`` their difference over 2h whitened by ``white``, ``K_r`` the replicate's
    ``(a a^T - b b^T) / 2h`` times R / (R - 1), ``a`` and ``b`` the readings of the numbers kept about their means;
    ``d_r . d_s + trace(P_1 K_r P_2 K_s) / 2``, ``P_1`` and ``P_2`` the precisions of the whitening matrices ``first``
    and ``second`` (zero matrices for the mean's kernel alone)."""
    replicates = plus.shape[0]
    d = (plus - minus)[:, white.columns] @ white.matrix.T / (2 * h)
    a = plus[:, white.columns] - plus[:, white.columns].mean(axis=0)
    b = minus[:, white.columns] - minus[:, white.columns].mean(axis=0)
    k = [replicates / (replicates - 1) * (np.outer(a[r], a[r]) - np.outer(b[r], b[r])) / (2 * h)
         for r in range(replicates)]
    p1, p2 = first.T @ first, second.T @ second
    out = np.empty((replicates, replicates))
    for r in range(replicates):
        for s in range(replicates):
            out[r, s] = float(d[r] @ d[s]) + np.trace(p1 @ k[r] @ p2 @ k[s]) / 2
    return out


def _pairs(kernel: np.ndarray) -> tuple[float, float]:
    """The mean of ``kernel`` over ordered pairs of distinct replicates, and Hoeffding's unbiased estimate of that
    mean's variance, by the test's own loops over distinct pairs, triples and quadruples: z2 the mean of ``h_rs^2``
    less the mean of ``h_rs h_tu``, z1 the mean of ``h_rs h_rt`` less the same, ``(4 (R - 2) z1 + 2 z2) / (R (R - 1))``
    floored at ``2 z2 / (R (R - 1))`` and at 0; the products taken of the kernel less its mean, which changes neither
    z, so that a kernel of one value reads 0 and not its rounding."""
    n = kernel.shape[0]
    pairs = list(itertools.permutations(range(n), 2))
    mean = sum(kernel[r, s] for r, s in pairs) / len(pairs)
    centred = kernel - mean
    squares = sum(centred[r, s] ** 2 for r, s in pairs) / len(pairs)
    shared = [centred[r, s] * centred[r, t] for r, s, t in itertools.permutations(range(n), 3)]
    apart = [centred[r, s] * centred[t, u] for r, s, t, u in itertools.permutations(range(n), 4)]
    z2 = squares - sum(apart) / len(apart)
    z1 = sum(shared) / len(shared) - sum(apart) / len(apart)
    return mean, max((4 * (n - 2) * z1 + 2 * z2) / (n * (n - 1)), 2 * z2 / (n * (n - 1)), 0.0)


def test_with_no_halves_the_mean_part_alone_is_read_with_its_error_whether_taken_as_it_is_shrunk_or_made_by_hand():
    """Nine replicates of a reader of four numbers in three parameters that move its mean and its scatter, read under
    three whitenings with no halves: taken as it is from nine replicates of its own (freedom 4, halves of four and
    five, freedom -1 and 0), shrunk from five, and made by hand. Under each the scatter is not read (its part and its
    noise None, the reason given in words), the Fisher matrix is the mean's part alone, each diagonal entry the mean
    over the pairs of distinct replicates of ``d_r . d_s`` (``_kernel`` with no scatter), and its error the square root
    of Hoeffding's unbiased estimate of that mean's variance (``_pairs``), each by the test's own loops, finite, with
    the whitening's ``(e_w F^m+)^2`` beside it where it was taken as it is and nothing where it was shrunk or made by
    hand; with three replicates no error is read."""
    rng = np.random.default_rng(23)
    a, b = rng.normal(size=(4, 3)), np.array([[0.0, 1.0, 0.3]] * 4)
    plus, minus, taken = _reader_at(rng, a, b, np.eye(4) + 0.2, 9, 0.03)
    shrunk = identifiability.whitening(rng.normal(size=(5, 4)) @ (np.eye(4) + 0.2).T)
    assert taken.freedom == 4 and taken.halves == () and taken.relative_error == math.sqrt(2 / (9 - 4 - 4))
    assert shrunk.shrinkage > 0.0 and shrunk.freedom is None and shrunk.relative_error is None
    reasons = {"taken": "the halves of the whitening's 9 replicates leave freedoms of -1 and 0 over the 4 numbers "
                        "kept, and the scatter's whitening takes 4 at least in each",
               "shrunk": "the whitening's covariance was shrunk, its 5 replicates too few for its 4 numbers, so that "
                         "no half of them whitens the scatter",
               "plain": "the whitening has no halves of replicates of its own to whiten the scatter"}
    for what, white in (("taken", taken), ("shrunk", shrunk), ("plain", _plain(4))):
        got = identifiability.difference_reading(plus, minus, 0.03, white)
        assert got.scatter is None and got.scatter_noise is None and got.scatter_unread == reasons[what], what
        assert identifiability.scatter_unread(white) == reasons[what] and np.array_equal(got.fisher, got.fisher_mean)
        for j in range(3):
            mean, variance = _pairs(_kernel(plus[j], minus[j], 0.03, white, np.zeros((4, 4)), np.zeros((4, 4))))
            assert got.fisher[j, j] == pytest.approx(mean, rel=1e-10, abs=1e-12), (what, j)
            if white.relative_error is not None:
                variance += (white.relative_error * max(float(got.fisher_mean[j, j]), 0.0)) ** 2
            assert math.isfinite(got.error[j]) and got.error[j] == pytest.approx(math.sqrt(variance), rel=1e-9)
    few = identifiability.difference_reading(plus[:, :3], minus[:, :3], 0.03, _plain(4))
    assert np.isinf(few.error).all() and np.isfinite(few.fisher).all()


def test_with_no_halves_the_mean_part_read_alone_keeps_an_error_that_covers_it():
    """Over 400 seeded points each of a reader of 8 numbers over 16 replicates and of 32 over 48, ``y_r(u) = A u + (1 +
    s . u) eps_r``, the noise common to every step and the whitening from as many replicates of its own, taken as it
    is with no halves: parameters learned through the mean, through a scale of the noise alone (its mean's part 0) and
    through both. Every reading reads the mean's part alone, its scatter None and the reason given, and every error is
    finite; each diagonal entry's mean lies within four standard errors of the mean's part's truth, within two of its
    errors of it in 90 % of the points or more, and its mean error within a half of the entries' own spread and a
    quarter under it (the whitening's error, large at so few replicates, read from an inverse chi-square's skew)."""
    for width, replicates, seed in ((8, 16, 61), (32, 48, 67)):
        rng = np.random.default_rng(seed)
        h, trials = 0.03, 400
        root = np.linalg.cholesky(np.eye(width) + 0.3 * np.ones((width, width)) / width)
        a = np.zeros((width, 3))
        a[:, 0], a[:, 2] = 3.0 * rng.normal(size=width), 0.5 * rng.normal(size=width)
        scale = np.array([0.0, 2.0, 0.3])
        truth = np.diag(a.T @ np.linalg.solve(root @ root.T, a))
        fisher, error = np.empty((trials, 3)), np.empty((trials, 3))
        for trial in range(trials):
            eps = rng.normal(size=(replicates, width)) @ root.T
            white = identifiability.whitening(rng.normal(size=(replicates, width)) @ root.T)
            plus = np.stack([a @ (h * e) + (1.0 + scale @ (h * e)) * eps for e in np.eye(3)])
            minus = np.stack([a @ (-h * e) + (1.0 - scale @ (h * e)) * eps for e in np.eye(3)])
            got = identifiability.difference_reading(plus, minus, h, white)
            assert got.scatter is None and "freedoms of" in got.scatter_unread, (width, got.scatter_unread)
            assert np.array_equal(got.fisher, got.fisher_mean)
            fisher[trial], error[trial] = np.diag(got.fisher), got.error
        assert np.isfinite(error).all(), width
        spread = fisher.std(axis=0, ddof=1)
        for j, what in enumerate(("the mean", "a scale", "both")):
            assert abs(fisher[:, j].mean() - truth[j]) < 4 * spread[j] / math.sqrt(trials), (width, what)
            covered = float(np.mean(np.abs(fisher[:, j] - truth[j]) <= 2 * error[:, j]))
            assert covered >= 0.90, (width, what, covered)
            assert 0.75 < float(error[:, j].mean()) / spread[j] < 1.5, (width, what, error[:, j].mean(), spread[j])


def test_with_the_halves_the_scatter_reads_both_and_its_whitening_error_is_the_inverse_wisharts():
    """Sixteen replicates of four numbers in three parameters, whitened from forty of their own, halves of twenty,
    freedom 15 each: each scatter entry is the pairs' mean of ``trace(P_1 K_r P_2 K_s) / 2``, ``P_1`` and ``P_2`` the
    halves' precisions, its noise taken off what the mean over every pair, each replicate with itself among them,
    adds; each error's square the replicates' variance of the whole kernel (``_pairs``) plus the
    whitening's: the mean part's ``(e_w F^m+)^2``; where the scatter part is above 0, its own,
    ``((a1 + a2 + a1 a2 + 2 b1 b2) T_2^2 + (2 b1 + 2 b2 + 2 a1 b2 + 2 a2 b1 + 2 b1 b2) T_4) / 4``, ``a`` and ``b`` each
    half's inverse-Wishart moments, ``T_2`` twice the part and ``T_4`` read from the four quarters of the replicates,
    the whitenings' bias taken off and held between ``T_2^2 / W`` and ``T_2^2``; and, where the mean part is above 0
    too, twice their covariance to first order, ``((a1 + a2) F^m T_2 + 2 (b1 + b2) |K D|^2) / 4``, ``K D`` the
    scatter's slope times the mean's under the whole whitening, held between 0 and ``F^m sqrt(T_4)``: each by the
    test's own float64 arithmetic."""
    rng = np.random.default_rng(47)
    width, replicates, h = 4, 16, 0.03
    a, b = rng.normal(size=(width, 3)), np.array([[0.0, 1.0, 0.6]] * width)
    root = np.eye(width) + 0.2
    eps = rng.normal(size=(replicates, width)) @ root.T
    white = identifiability.whitening(rng.normal(size=(40, width)) @ root.T)
    plus = np.stack([a @ (h * e) + (1.0 + b @ (h * e)) * eps for e in np.eye(3)])
    minus = np.stack([a @ (-h * e) + (1.0 - b @ (h * e)) * eps for e in np.eye(3)])
    got = identifiability.difference_reading(plus, minus, h, white)
    one, two = white.halves
    assert (one.freedom, two.freedom) == (15, 15)

    def moments(m):
        return 2 / (m * (m - 3)), (m - 1) / (m * (m - 3))

    (a1, b1), (a2, b2) = moments(15), moments(15)
    c = replicates / ((replicates - 1) * 2 * h)
    assert got.scatter_unread is None and identifiability.scatter_unread(white) is None
    for j in range(3):
        kernel = _kernel(plus[j], minus[j], h, white, one.matrix, two.matrix)
        mean, variance = _pairs(kernel)
        fm, fs = float(got.fisher_mean[j, j]), float(got.scatter[j, j])
        assert got.fisher[j, j] == pytest.approx(mean, rel=1e-10) and fs == pytest.approx(mean - fm, rel=1e-9), j
        mean_only = _kernel(plus[j], minus[j], h, white, np.zeros((width, width)), np.zeros((width, width)))
        every = (float(np.sum(kernel)) - float(np.sum(mean_only))) / replicates ** 2
        assert got.scatter_noise[j] == pytest.approx(every - fs, rel=1e-9, abs=1e-12), j
        extra = (white.relative_error * max(fm, 0.0)) ** 2
        if fs > 0.0:
            ca = plus[j] - plus[j].mean(axis=0)
            cb = minus[j] - minus[j].mean(axis=0)
            quarters = []
            for k in range(4):
                rows = slice(4 * k, 4 * k + 4)
                quarters.append(c / 4 * (one.matrix @ (ca[rows].T @ ca[rows] - cb[rows].T @ cb[rows]) @ two.matrix.T))
            plug = float(np.trace(quarters[0] @ quarters[1].T @ quarters[2] @ quarters[3].T))
            t2 = 2 * fs
            t4 = (plug - ((1 + a1 + b1) * b2 + b1 * (1 + a2)) * t2 ** 2) / ((1 + a1 + b1) * (1 + a2 + b2) + 2 * b1 * b2)
            t4 = min(max(t4, t2 ** 2 / width), t2 ** 2)
            extra += ((a1 + a2 + a1 * a2 + 2 * b1 * b2) * t2 ** 2
                      + (2 * b1 + 2 * b2 + 2 * a1 * b2 + 2 * a2 * b1 + 2 * b1 * b2) * t4) / 4
            if fm > 0.0:
                xa, xb = ca @ white.matrix.T, cb @ white.matrix.T
                slope = c / replicates * (xa.T @ xa - xb.T @ xb)
                along = float(np.sum((slope @ got.mean[j]) ** 2))
                along = min(max(along, 0.0), fm * math.sqrt(t4))
                extra += 2 * ((a1 + a2) * fm * t2 + 2 * (b1 + b2) * along) / 4
        assert got.error[j] == pytest.approx(math.sqrt(variance + extra), rel=1e-9), j
    assert (np.diag(got.scatter) > 0.0).sum() >= 2 and got.fisher_mean[0, 0] > 0.0


def _six(rng, a, scale, root, turn, along, replicates: int, h: float):
    """Each of six parameters' replicates at +h and -h of a reader of W numbers and the whitening from replicates of
    its own: ``y_r(u) = A u + (1 + s . u) root (Q(u_3) eps_r + 3 u_5 (v . eps_r) v)``, ``eps_r`` standard and common to
    every step, ``Q(t) = exp(t G)`` a turn of the noise by the antisymmetric ``turn`` (G) and ``v`` the unit vector
    ``along``; ``A`` and ``s`` the columns of ``a`` and ``scale``. (plus, minus, white)."""
    width = root.shape[0]
    eps = rng.normal(size=(replicates, width))
    white = identifiability.whitening(rng.normal(size=(replicates, width)) @ root.T)
    plus, minus = np.empty((6, replicates, width)), np.empty((6, replicates, width))
    for j in range(6):
        for sign, out in ((1.0, plus), (-1.0, minus)):
            u = np.zeros(6)
            u[j] = sign * h
            noise = eps @ scipy.linalg.expm(turn * u[3]).T + 3.0 * u[5] * np.outer(eps @ along, along)
            out[j] = (a @ u)[None] + (1.0 + scale @ u) * (noise @ root.T)
    return plus, minus, white


def test_each_diagonal_entrys_error_covers_it_through_the_mean_the_scatter_both_and_neither():
    """Over 300 seeded points of a reader of 16 numbers read over 256 replicates (``_six``), the noise common to every
    step and the whitening from 256 replicates of its own, with halves: parameters learned through the mean (its
    information about 88), through a scale of the noise (``2 s^2 W``, 128), weakly through both (about 0.16), not at
    all (the noise turned, 0), through both (about 8) and through the noise's spread along one direction (``2 * 3^2``,
    18). Each diagonal entry's mean over the points lies within four standard errors of its truth; it lies within two
    of its errors of its truth in 90 % of the points or more; and its mean error is within a third of the entries' own
    spread, so that the error neither fails to cover nor covers by being wide."""
    rng = np.random.default_rng(29)
    width, replicates, trials, h = 16, 256, 300, 0.03
    root = np.linalg.cholesky(np.eye(width) + 0.3 * np.ones((width, width)) / width)
    a = np.zeros((width, 6))
    a[:, 0] = 3.0 * rng.normal(size=width)
    a[:, 2] = 0.05 * rng.normal(size=width)
    a[:, 4] = 0.5 * rng.normal(size=width)
    scale = np.array([0.0, 2.0, 0.05, 0.0, 0.3, 0.0])
    turn = rng.normal(size=(width, width))
    turn = (turn - turn.T) / 4.0
    along = rng.normal(size=width)
    along /= np.linalg.norm(along)
    truth = np.diag(a.T @ np.linalg.solve(root @ root.T, a)) + 2 * scale ** 2 * width + np.array([0, 0, 0, 0, 0, 18.0])
    fisher, error = np.empty((trials, 6)), np.empty((trials, 6))
    for trial in range(trials):
        plus, minus, white = _six(rng, a, scale, root, turn, along, replicates, h)
        got = identifiability.difference_reading(plus, minus, h, white)
        fisher[trial], error[trial] = np.diag(got.fisher), got.error
    assert len(white.halves) == 2 and truth[0] > 50 and 0.05 < truth[2] < 0.5 and truth[3] == 0.0, truth
    spread = fisher.std(axis=0, ddof=1)
    names = ("the mean", "a scale", "weakly both", "a turn", "both", "one direction")
    for j, what in enumerate(names):
        assert abs(fisher[:, j].mean() - truth[j]) < 4 * spread[j] / math.sqrt(trials), (what, fisher[:, j].mean())
        covered = float(np.mean(np.abs(fisher[:, j] - truth[j]) <= 2 * error[:, j]))
        assert covered >= 0.90, (what, covered)
        assert 0.75 < float(error[:, j].mean()) / spread[j] < 4 / 3, (what, error[:, j].mean(), spread[j])


def test_a_parameter_that_moves_the_covariance_reads_a_normal_readers_information_of_it():
    """Over 200 seeded points of a reader of 8 numbers over 256 replicates, ``y_r(u) = A u + exp(u_0 + u_1 / 2 + u_3)
    eps_r``, the whitening from 256 of its own: the first parameter scales the noise and the second its log variance,
    neither moving the mean, and read ``2W`` and ``W/2`` (16 and 4, times ``(sinh(c h) / c h)^2`` for the step's own
    curvature, c 2 and 1); the third moves the mean alone, ``A^T S^-1 A``, nothing from the scatter; the fourth moves
    both and reads their sum; and off the diagonal the scatter's ``W g_i g_j / 2``, ``g`` each parameter's slope of
    the noise's variance over that variance, beside the mean's ``A^T S^-1 A``. Every entry of the mean Fisher matrix,
    and of each of its parts, lies within four standard errors of its truth."""
    rng = np.random.default_rng(59)
    width, replicates, trials, h = 8, 256, 200, 0.03
    root = np.linalg.cholesky(np.eye(width) + 0.4 * np.ones((width, width)) / width)
    a = np.zeros((width, 4))
    a[:, 2], a[:, 3] = rng.normal(size=width), 0.5 * rng.normal(size=width)
    rates = np.array([1.0, 0.5, 0.0, 1.0])
    slopes = np.array([math.sinh(2 * r * h) / h if r else 0.0 for r in rates])     # the noise's variance's slope
    mean_truth = a.T @ np.linalg.solve(root @ root.T, a)
    scatter_truth = width * np.outer(slopes, slopes) / 2
    got = {"fisher": [], "fisher_mean": [], "scatter": []}
    for _ in range(trials):
        eps = rng.normal(size=(replicates, width)) @ root.T
        white = identifiability.whitening(rng.normal(size=(replicates, width)) @ root.T)
        plus = np.stack([a @ (h * e) + math.exp(rates @ (h * e)) * eps for e in np.eye(4)])
        minus = np.stack([a @ (-h * e) + math.exp(-rates @ (h * e)) * eps for e in np.eye(4)])
        reading = identifiability.difference_reading(plus, minus, h, white)
        for field in got:
            got[field].append(getattr(reading, field))
    assert scatter_truth[0, 0] == pytest.approx(2 * width, rel=2e-3)
    assert scatter_truth[1, 1] == pytest.approx(width / 2, rel=1e-3)
    for field, truth in (("fisher", mean_truth + scatter_truth), ("fisher_mean", mean_truth),
                         ("scatter", scatter_truth)):
        values = np.array(got[field])
        error = values.std(axis=0, ddof=1) / math.sqrt(trials)
        assert (np.abs(values.mean(axis=0) - truth) <= 4 * error + 1e-12).all(), (field, values.mean(axis=0), truth)


def test_differences_of_a_linear_reader_under_common_numbers_give_its_jacobian_and_fisher_exactly():
    """A reader linear in the parameters, ``y_r(u) = noise_r + A u``, with a column that never moves beside it: its
    differences at +h and -h under the same ``noise_r`` give the whitened Jacobian as their mean, no noise, and the
    Fisher matrix ``J.T @ J``, all of it the mean's: the replicates' covariance does not move, and the scatter reads
    nothing of it, nor any noise."""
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
    assert np.allclose(got.fisher_mean, jacobian.T @ jacobian, rtol=0, atol=1e-12)
    assert np.allclose(got.scatter, 0.0, rtol=0, atol=1e-12) and np.allclose(got.scatter_noise, 0.0, rtol=0, atol=1e-12)
    assert np.allclose(got.signal, (jacobian ** 2).sum(axis=0), rtol=0, atol=1e-12)


def test_the_noise_of_independent_replicates_is_their_differences_trace_over_r_and_corrects_the_fisher():
    """With independent noise at +h and -h, each parameter's noise is the trace of its whitened differences' covariance
    over the replicates divided by their count, and the mean's Fisher matrix is the mean differences' products less
    those traces of each pair's cross-covariance, each against the test's own float64 reference; the Fisher matrix is
    that and the scatter's."""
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
    assert np.allclose(got.fisher_mean, mean @ mean.T - crossed, rtol=0, atol=1e-12)
    assert np.allclose(got.fisher, got.fisher_mean + got.scatter, rtol=0, atol=1e-12)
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

"""The identifiability report's arithmetic: what can be learned of each parameter near a point, read from how a reader
of simulated observations (a set posterior's representation, or the rough statistics) moves as the parameters move,
against how much it varies between replicate simulations at the point. Everything here is numpy in double precision on
the processor; nothing here simulates, imports torch or writes a file.

THE COORDINATES (``logged``, ``coordinates``, ``physical_from``). Each of the box's parameters, in its order (its
non-dimensional parameters, then its dimensional ones), is read in its log where the box's low end is above 0, and as
it is where the box reaches 0, so that a step reads as a relative change wherever one can. A caller divides the
coordinates by the prior's spread in each to put a step of 1 at one prior standard deviation.

THE WHITENING (``shrunk_covariance``, ``whitening``). A reader's numbers at a point vary over replicate simulations; a
number whose variance over them is at most ``FLOOR_VARIANCE`` tells nothing and is dropped, and the rest are whitened
by the inverse of the Cholesky factor of their covariance, so that the replicates' noise has unit covariance and a
squared length reads in units of it. The inverse of a sample covariance overstates the precision it estimates: over R
replicates of W numbers its expectation is (R - 1) / (R - W - 2) times the true precision (the inverse Wishart's
mean). So where the sample covariance is taken as it is, the precision is scaled by the factor (R - W - 2) / (R - 1),
the whitening matrix by its square root, and the whitened squared length of a vector the replicates do not move is
then unbiased. The factor is exact for Gaussian replicates: for replicates whose numbers share a heavy tail (one
amplitude drawn for all of a replicate's numbers) the whitened lengths read somewhat high, the more so the more
numbers are kept. That holds for a vector, and for a spread of other replicates, independent of the replicates the
whitening is made from: whitened by the very replicates whose spread it reads, a spread reads as the factor times
itself. So a caller whitens from replicates of their own (``core.SBI.local_map`` from a call of its own at the point,
under random numbers apart from its steps'). The whitening's own sampling leaves a whitened squared length a relative
error of ``sqrt(2 / (R - W - 4))`` (its inverse-chi-square's), recorded beside the factor; where the replicates
outnumber the numbers kept by four or fewer that error has no bound. Where they do not outnumber them by three or
more, that factor is not above 0 (and where they do not outnumber them at all the sample covariance is singular): the
covariance is shrunk towards its diagonal by Schäfer and Strimmer's analytic weight (its correlations towards the
identity, the variances kept), clipped to [0, 1], and taken with no factor, so that a reading whitened by it is biased
by a factor no reading here knows, above 1 along some directions and below it along others, and no relative error is
recorded for it.

THE DIFFERENCES (``difference_reading``). For each parameter j, each replicate's reading at the point stepped by +h
and by -h in coordinate j, simulated under the same random numbers, so that a replicate's noise cancels in the
difference as far as the reader is smooth: ``d_jr = L^-1 (y_r(u + h e_j) - y_r(u - h e_j)) / 2h``; their mean over the
replicates ``D_j``, the whitened derivative; the noise taken off, ``nu_j = trace(C_j) / R``, ``C_j = Cov_r d_jr``, the
squared length the replicates' spread adds to ``|D_j|^2`` in expectation; the signal ``|D_j|^2 - nu_j``; and the
Fisher matrix ``D D^T - B``, ``B_ij = trace(Cov_r(d_ir, d_jr)) / R``, so that its diagonal is the signal. ``nu_j`` is
what is taken off ``|D_j|^2``, not the error of what is left: each diagonal entry's standard error is read apart, as
``F_jj``'s spread over the replicates and over the whitening's own sampling, the square root of
``max(4 D_j^T C_j D_j / R - 2 trace(C_j^2) / R^2, 2 trace(C_j^2) / R^2) + (e_w F_jj+)^2``, ``F_jj+`` the entry where it
is above 0 (else 0) and ``e_w`` the whitening's relative error: the first term ``|D_j|^2``'s variance as a normal mean's
squared length, ``D_j^T C_j D_j`` corrected for the spread it holds itself, and floored at a mean of 0's; the second
the whitening's, left out where the covariance was shrunk (whose reading is biased by a factor unknown, above), and
with no bound where the whitening's error has none. Over seeded simulations of 16 to 488 numbers kept and 256 to 1,024
replicates, the whitening's covariance taken as it is, this error was 0.8 to 1.1 times ``F_jj``'s spread and covered it
at two errors 92 to 99 times in 100, for a parameter the reader learns, one it learns weakly, and one that moves only
its spread.

THE CLOUD (``cloud_reading``). Each replicate read at many offsets about the point, each set of offsets under the same
random numbers: a line fitted through them with an intercept for each replicate (the values and the offsets centred
over the sets within each replicate), whitened as above, by least squares over every set and replicate. Under common
numbers a replicate's residuals are not independent of one another: each replicate reads the line with a slope of its
own, its noise held fixed while the parameters move, so its residuals are tied through that slope. The slopes'
covariance is therefore taken clustered by replicate: for each whitened number w,
``V_w = (X^T X)^-1 [sum_r X_r^T e_rw e_rw^T X_r] (X^T X)^-1 R / (R - 1)``, ``X`` the centred offsets, ``X_r``
replicate r's and ``e_rw`` its residuals; and the Fisher matrix is ``J^T J - sum_w V_w``, the second term taking off
what the slopes' spread adds to ``J^T J`` in expectation, on the diagonal and off it, whether the residuals are
independent or tied within each replicate. The residuals' total variance about the line, ``tr(E)``, is reported beside
it.

THE READING (``eigenvalues``, ``directions``, ``angles``, ``weakest_angles``). The Fisher matrix read here,
``J^T Sigma^-1 J``, is the information in the reader's mean alone, the Fisher information of a normal reader whose
spread does not move: a lower bound on all the reader carries, since a parameter that moves the spread of its numbers
and not their mean reads 0 however much that spread tells. A Fisher matrix's eigenvalues, ascending; its weakest
directions, each eigenvector's components over their parameters' spreads, scaled so that the largest in size is +1:
for a parameter read in its log such a component is a power, so that across those parameters the direction reads as a
product of the parameters each raised to its power; for one read as it is (``s`` and ``delta_E`` on the typed 3D
model's tier-1 box) it is a linear coefficient of the parameter itself; and the principal angles between two spans of
directions, in degrees, which say whether a weak direction turns from one point to another. A direction among
eigenvalues within noise of one another is not determined: the noise turns it within their span at random, so two
readings of one Fisher matrix give their weakest directions apart by as much as two points that differ.

THE PRINCIPAL DIRECTIONS (``generalised_directions``). A posterior's covariance read against its prior's, both in the
coordinates above: the generalised eigenvectors ``w`` of ``Sigma_post w = lambda Sigma_prior w``, so that the
combination ``w . u`` of the coordinates has its spread narrowed by ``sqrt(lambda)``, the posterior's over the
prior's, and no combination is narrowed more than the first, nor less than the last. Each is read as the Fisher
matrix's directions are: its components scaled so that the largest in size is +1, a power of a parameter read in its
log and a linear coefficient of one read as it is.
"""
from __future__ import annotations

import math
import numbers
from dataclasses import dataclass

import numpy as np
import scipy.linalg

#: A number whose variance over a point's replicates is at most this is dropped before the whitening: it tells nothing.
FLOOR_VARIANCE: float = 1e-12
#: A number kept whose variance the numbers before it leave unexplained is at most this share of its own is read as a
#: combination of them, and their covariance as not positive definite, however the rounding of its factor falls.
UNEXPLAINED_FLOOR: float = 1e-10
#: The weakest directions read of a Fisher matrix when no count is given.
WEAKEST: int = 3


# ── the coordinates ──────────────────────────────────────────────────────────────────────────────────────────────────
def logged(cfg) -> tuple[bool, ...]:
    """For each of the box of ``cfg``'s parameters, in its order (its non-dimensional parameters, then its dimensional
    ones), whether it is read in its log: True where its low end is above 0."""
    boxes = list(cfg.params_dict.values()) + list(cfg.rescale_params.values())
    return tuple(bool(float(limits[0]) > 0.0) for _value, limits in boxes)


def _mask(values: np.ndarray, flags) -> np.ndarray:
    flags = np.asarray(flags, dtype=bool)
    if flags.ndim != 1 or values.shape[-1] != flags.shape[0]:
        raise ValueError(f"The values hold {values.shape[-1]} parameters on their last axis, and {flags.shape} flags "
                         f"say which are read in their log: one flag a parameter.")
    return flags


def coordinates(physical: np.ndarray, logged) -> np.ndarray:
    """The coordinates of ``physical`` (the box's parameters on the last axis, in its order, physical), float64: the
    log of each parameter ``logged`` marks, every other as it is. A ValueError for a value that is not finite and for
    a parameter read in its log at or below 0."""
    values = np.asarray(physical, dtype=np.float64)
    flags = _mask(values, logged)
    if not np.isfinite(values).all():
        raise ValueError("Every parameter's value is a finite number.")
    below = np.flatnonzero(flags & np.any(values.reshape(-1, values.shape[-1]) <= 0.0, axis=0))
    if below.size:
        raise ValueError(f"A parameter read in its log is a number above 0; the parameter at place "
                         f"{int(below[0])} of the box's is not.")
    out = values.copy()
    out[..., flags] = np.log(values[..., flags])
    return out


def physical_from(coords: np.ndarray, logged) -> np.ndarray:
    """The physical parameters of the coordinates ``coords``, float64: the exponential of each parameter ``logged``
    marks, every other as it is; ``coordinates``' inverse."""
    values = np.asarray(coords, dtype=np.float64)
    flags = _mask(values, logged)
    out = values.copy()
    out[..., flags] = np.exp(values[..., flags])
    return out


# ── the whitening ────────────────────────────────────────────────────────────────────────────────────────────────────
def _samples(samples, what: str = "samples") -> np.ndarray:
    values = np.asarray(samples, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] < 2:
        raise ValueError(f"The {what} are (replicates, numbers), two replicates at least; got {values.shape}.")
    if not np.isfinite(values).all():
        raise ValueError(f"Every one of the {what} is a finite number: a replicate a reader cannot use is left out "
                         f"before its numbers are read here.")
    return values


def _taken_as_it_is(rows: int, columns: int) -> bool:
    """Whether the sample covariance of ``rows`` replicates of ``columns`` numbers is taken as it is: where the
    inverse-Wishart factor that unbiases its inverse, (rows - columns - 2) / (rows - 1), is above 0."""
    return rows - columns - 2 > 0


def shrunk_covariance(samples: np.ndarray) -> tuple[np.ndarray, float]:
    """The covariance of ``samples`` (replicates, numbers), float64, and the weight it was shrunk by: the sample
    covariance, with one degree of freedom taken, and 0.0 where the replicates outnumber the numbers by three or more
    (where the factor that unbiases its inverse is above 0, the module's account); else Schäfer and Strimmer's
    shrinkage towards the diagonal, the correlations towards the identity and the variances kept, by their analytic
    weight (the sum of the correlations' estimated variances over the sum of their squares, both off the diagonal,
    each column standardised with one degree of freedom taken), clipped to [0, 1], and that weight. A ValueError for
    fewer than two replicates or a number that is not finite."""
    values = _samples(samples)
    rows, columns = values.shape
    sample = np.atleast_2d(np.cov(values, rowvar=False, ddof=1))
    if _taken_as_it_is(rows, columns):
        return sample, 0.0
    spread = np.sqrt(np.diag(sample))
    z = (values - values.mean(axis=0)) / np.where(spread > 0.0, spread, 1.0)
    products = z.T @ z / rows                          # each pair's mean product over the replicates
    squares = (z * z).T @ (z * z) / rows               # each pair's mean squared product
    off = ~np.eye(columns, dtype=bool)
    below = float(np.sum((products ** 2)[off]))
    weight = 0.0 if below <= 0.0 else float(np.sum((squares - products ** 2)[off])) / below / (rows - 1)
    weight = min(1.0, max(0.0, weight))
    shrunk = (1.0 - weight) * sample
    np.fill_diagonal(shrunk, np.diag(sample))
    return shrunk, weight


@dataclass(frozen=True, eq=False)
class Whitening:
    """What whitens a reader's numbers at a point (``whitening``): ``columns``, the places of the numbers kept, int64,
    ascending; ``matrix`` (kept, kept), lower triangular, the inverse of the Cholesky factor of their covariance times
    the square root of ``factor``; ``shrinkage``, the weight that covariance was shrunk towards its diagonal by (0.0
    for none); ``dropped``, the numbers dropped for varying at most ``FLOOR_VARIANCE`` over the replicates; and
    ``factor``, the inverse-Wishart factor (R - W - 2) / (R - 1) the precision was scaled by where the sample
    covariance of R replicates of the W numbers kept was taken as it is, 1.0 where it was shrunk or nothing was kept;
    and ``relative_error``, the relative error its own sampling leaves a whitened squared length where the sample
    covariance was taken as it is, ``sqrt(2 / (R - W - 4))``, infinite where R - W is 4 or less, None where it was
    shrunk or nothing was kept (the module's account)."""
    columns: np.ndarray
    matrix: np.ndarray
    shrinkage: float
    dropped: int
    factor: float = 1.0
    relative_error: "float | None" = None

    @property
    def width(self) -> int:
        """The numbers a reading whitened by this holds before any is dropped."""
        return int(self.columns.shape[0]) + int(self.dropped)

    def apply(self, values: np.ndarray) -> np.ndarray:
        """``values`` (..., numbers), the numbers kept whitened: ``matrix v`` for each vector ``v`` on the last axis,
        ``L^-1 v`` scaled by the square root of ``factor``."""
        return np.asarray(values, dtype=np.float64)[..., self.columns] @ self.matrix.T


def whitening(samples: np.ndarray) -> Whitening:
    """The whitening of a reader's numbers from ``samples`` (replicates, numbers), its replicates at a point: each
    number whose variance over them (one degree of freedom taken) is at most ``FLOOR_VARIANCE`` dropped; the rest
    whitened by the inverse of the Cholesky factor of their ``shrunk_covariance``, scaled by the square root of the
    inverse-Wishart factor where that covariance is the sample covariance as it is, its relative error beside it (the
    module's account). A ValueError for fewer than two replicates, a number that is not finite, and a covariance that
    is not positive definite, a number kept whose variance those before it leave unexplained at most
    ``UNEXPLAINED_FLOOR`` of its own among them."""
    values = _samples(samples)
    columns = np.flatnonzero(values.var(axis=0, ddof=1) > FLOOR_VARIANCE).astype(np.int64)
    dropped = int(values.shape[1] - columns.shape[0])
    if columns.shape[0] == 0:
        return Whitening(columns=columns, matrix=np.zeros((0, 0)), shrinkage=0.0, dropped=dropped)
    rows, kept = int(values.shape[0]), int(columns.shape[0])
    covariance, weight = shrunk_covariance(values[:, columns])
    try:
        cholesky = np.linalg.cholesky(covariance)
        if not (np.diag(cholesky) ** 2 > UNEXPLAINED_FLOOR * np.diag(covariance)).all():
            raise np.linalg.LinAlgError("a number kept is a combination of those before it")
    except np.linalg.LinAlgError:
        raise ValueError(f"The covariance of the {kept} numbers kept over {rows} replicates is not positive definite "
                         f"(shrunk by {weight:g}): some numbers are combinations of others.") from None
    taken = _taken_as_it_is(rows, kept)
    factor = (rows - kept - 2) / (rows - 1) if taken else 1.0
    error = (math.sqrt(2.0 / (rows - kept - 4)) if rows - kept - 4 > 0 else math.inf) if taken else None
    matrix = scipy.linalg.solve_triangular(cholesky, np.eye(kept), lower=True) * math.sqrt(factor)
    return Whitening(columns=columns, matrix=matrix, shrinkage=weight, dropped=dropped, factor=float(factor),
                     relative_error=error)


# ── the differences ──────────────────────────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True, eq=False)
class DifferenceReading:
    """The derivatives at a point by differences (``difference_reading``), for P parameters: ``step``, h, in the
    coordinates; ``mean`` (P, kept), each parameter's whitened mean difference ``D_j``; ``noise`` (P,), ``nu_j``, the
    noise taken off ``|D_j|^2``; ``signal`` (P,), ``|D_j|^2 - nu_j``; ``fisher`` (P, P), ``D D^T - B``; ``replicates``,
    R; and ``error`` (P,), each diagonal entry's standard error, infinite where the whitening's has no bound (the
    module's account)."""
    step: float
    mean: np.ndarray
    noise: np.ndarray
    signal: np.ndarray
    fisher: np.ndarray
    replicates: int
    error: np.ndarray


def _real(value) -> bool:
    """Whether ``value`` is a real number, Python's or numpy's, and not a truth value."""
    return isinstance(value, numbers.Real) and not isinstance(value, (bool, np.bool_))


def _whole(value) -> bool:
    """Whether ``value`` is a whole number, Python's or numpy's, and not a truth value."""
    return isinstance(value, numbers.Integral) and not isinstance(value, (bool, np.bool_))


def _readings(values, whitened: Whitening, what: str) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 3 or values.shape[1] < 2 or values.shape[2] != whitened.width:
        raise ValueError(f"The {what} are (sets, replicates, numbers), two replicates at least and the "
                         f"{whitened.width} numbers the whitening was made from; got {values.shape}.")
    if not np.isfinite(values).all():
        raise ValueError(f"Every one of the {what} is a finite number: a replicate a reader cannot use is left out "
                         f"before its numbers are read here.")
    return values


def difference_reading(plus: np.ndarray, minus: np.ndarray, step: float, white: Whitening) -> DifferenceReading:
    """The derivatives at a point by central differences (the module's account): ``plus`` and ``minus`` (P, R, numbers),
    each parameter's R replicates read at the point stepped by +``step`` and by -``step`` in its coordinate, replicate
    r under the same random numbers at both, whitened by ``white``. A ValueError for readings of other shapes, numbers
    that are not finite, and a step that is not a finite number above 0."""
    plus = _readings(plus, white, "readings at +h")
    minus = _readings(minus, white, "readings at -h")
    if plus.shape != minus.shape:
        raise ValueError(f"The readings at +h and at -h are of one shape; got {plus.shape} and {minus.shape}.")
    if not (_real(step) and math.isfinite(step) and step > 0):
        raise ValueError(f"The step is a finite number above 0; got {step!r}.")
    step = float(step)
    parameters, replicates = plus.shape[0], plus.shape[1]
    d = white.apply(plus - minus) / (2.0 * step)
    mean = d.mean(axis=1)
    each = d - mean[:, None, :]
    centred = each.reshape(parameters, -1)
    crossed = centred @ centred.T / ((replicates - 1) * replicates)
    crossed = (crossed + crossed.T) / 2.0
    noise = np.diag(crossed).copy()
    fisher = mean @ mean.T - crossed
    fisher = (fisher + fisher.T) / 2.0
    return DifferenceReading(step=step, mean=mean, noise=noise, signal=np.sum(mean ** 2, axis=1) - noise,
                             fisher=fisher, replicates=int(replicates),
                             error=_errors(each, mean, np.diag(fisher), white.relative_error))


def _errors(centred: np.ndarray, mean: np.ndarray, information: np.ndarray, whitening_error) -> np.ndarray:
    """Each parameter's standard error of its Fisher matrix's diagonal entry ``information`` (the module's account),
    from ``centred`` (P, R, kept), its whitened differences about their mean ``mean`` (P, kept), and the whitening's
    relative error, None where none is counted."""
    parameters, replicates, kept = centred.shape
    out = np.empty(parameters, dtype=np.float64)
    for j in range(parameters):
        x = centred[j]
        along = x @ mean[j]
        spread = float(along @ along) / ((replicates - 1) * replicates)          # D^T C D / R
        gram = x.T @ x if kept <= replicates else x @ x.T
        squares = float(np.sum(gram * gram)) / ((replicates - 1) * replicates) ** 2   # trace(C^2) / R^2
        variance = max(4.0 * spread - 2.0 * squares, 2.0 * squares)
        if whitening_error is not None and float(information[j]) > 0.0:
            variance += (float(whitening_error) * float(information[j])) ** 2
        out[j] = math.sqrt(variance)
    return out


# ── the cloud ────────────────────────────────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True, eq=False)
class CloudReading:
    """The derivatives at a point by a cloud (``cloud_reading``), for P parameters: ``jacobian`` (kept, P), the whitened
    line's slope; ``fisher`` (P, P), ``J^T J`` less the slopes' covariance clustered by replicate; ``residual``,
    ``tr(E)``, the whitened residuals' total variance about the line; ``replicates``, R; and ``sets``, K, the sets of
    offsets each replicate was read at."""
    jacobian: np.ndarray
    fisher: np.ndarray
    residual: float
    replicates: int
    sets: int


def cloud_reading(values: np.ndarray, offsets: np.ndarray, white: Whitening) -> CloudReading:
    """The derivatives at a point by a cloud (the module's account): ``values`` (K, R, numbers), replicate r read at
    the offset ``offsets[k, r]`` (K, R, P) from the point in the coordinates, every set k under the same random
    numbers, whitened by ``white``; the line fitted with an intercept for each replicate, its Fisher matrix corrected by
    the slopes' covariance clustered by replicate. The residuals' total variance is taken over ``K R - R - P`` degrees
    of freedom, the R intercepts and the P slopes fitted. A ValueError for values and offsets of other shapes, numbers
    that are not finite, sets too few to leave a degree of freedom, and offsets that do not span every parameter (one
    left unmoved, or two moved together), before anything is fitted."""
    values = _readings(values, white, "values of the cloud")
    offsets = np.asarray(offsets, dtype=np.float64)
    if offsets.ndim != 3 or offsets.shape[:2] != values.shape[:2] or not np.isfinite(offsets).all():
        raise ValueError(f"The offsets are (sets, replicates, parameters), finite, of the values' {values.shape[:2]}; "
                         f"got {offsets.shape}.")
    sets, replicates, parameters = offsets.shape
    freedom = sets * replicates - replicates - parameters
    if freedom < 1:
        raise ValueError(f"{sets} sets of {replicates} replicates leave no degree of freedom for the residuals of a "
                         f"line in {parameters} parameters with an intercept for each replicate.")
    whitened = white.apply(values)
    centred = offsets - offsets.mean(axis=0, keepdims=True)
    x = centred.reshape(sets * replicates, parameters)
    if np.linalg.matrix_rank(x) < parameters:
        raise ValueError(f"The offsets of the cloud do not span its {parameters} parameters: one is left unmoved, or "
                         f"two are moved together, and no line gives a slope for each.")
    y = (whitened - whitened.mean(axis=0, keepdims=True)).reshape(sets * replicates, -1)
    slopes, *_ = np.linalg.lstsq(x, y, rcond=None)     # (P, kept): the jacobian's transpose
    residuals = y - x @ slopes
    residual = float(np.sum(residuals ** 2)) / freedom
    # The slopes' covariance clustered by replicate, summed over the whitened numbers: each replicate's scores
    # X_r^T e_r, (P, kept), their outer products summed over the replicates and the numbers.
    inverse = np.linalg.inv(x.T @ x)
    scores = np.einsum("krp,krw->rpw", centred, residuals.reshape(sets, replicates, -1))
    middle = np.einsum("rpw,rqw->pq", scores, scores)
    spread = inverse @ middle @ inverse * (replicates / (replicates - 1))
    fisher = slopes @ slopes.T - (spread + spread.T) / 2.0
    fisher = (fisher + fisher.T) / 2.0
    return CloudReading(jacobian=slopes.T.copy(), fisher=fisher, residual=residual, replicates=int(replicates),
                        sets=int(sets))


# ── the reading ──────────────────────────────────────────────────────────────────────────────────────────────────────
def _symmetric(fisher) -> np.ndarray:
    matrix = np.asarray(fisher, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not np.isfinite(matrix).all():
        raise ValueError(f"A Fisher matrix is square and finite; got {matrix.shape}.")
    return (matrix + matrix.T) / 2.0


def eigenvalues(fisher) -> list[float]:
    """The eigenvalues of the Fisher matrix ``fisher``, its symmetric part's, ascending."""
    return [float(value) for value in scipy.linalg.eigh(_symmetric(fisher), eigvals_only=True)]


def directions(fisher, names, spread, *, count: int = WEAKEST) -> list[dict]:
    """The ``count`` weakest directions of the Fisher matrix ``fisher`` (the box's parameters ``names``, in its
    coordinates divided by each one's ``spread``), weakest first, each ``{"eigenvalue": float, "loadings":
    [{"name": str, "power": float}, ...]}``: its eigenvector ``e`` read as ``e_j / s_j``, scaled so that the largest in
    size is +1, every parameter's, the largest in size first (ties in the box's order). For a parameter read in its log
    the number is a power of the parameter; for one read as it is, a linear coefficient of it. A ValueError for names or
    spreads that are not one a parameter, a spread that is not a finite number above 0, and a count that is not a whole
    number of 1 or more (Python's or numpy's)."""
    matrix = _symmetric(fisher)
    names = [str(name) for name in names]
    spread = np.asarray(spread, dtype=np.float64)
    size = matrix.shape[0]
    if len(names) != size or spread.shape != (size,):
        raise ValueError(f"The names and the spreads are one a parameter, {size}; got {len(names)} and "
                         f"{spread.shape}.")
    if not (np.isfinite(spread).all() and (spread > 0.0).all()):
        raise ValueError(f"Each spread is a finite number above 0; got {spread.tolist()}.")
    if not _whole(count) or count < 1:
        raise ValueError(f"The directions read are a whole number, 1 or more; got {count!r}.")
    values, vectors = scipy.linalg.eigh(matrix)
    out = []
    for k in range(min(int(count), size)):
        powers = vectors[:, k] / spread
        largest = int(np.argmax(np.abs(powers)))
        powers = powers / powers[largest]
        order = sorted(range(size), key=lambda j: -abs(float(powers[j])))
        out.append({"eigenvalue": float(values[k]),
                    "loadings": [{"name": names[j], "power": float(powers[j]) + 0.0} for j in order]})
    return out


def generalised_directions(posterior_cov, prior_cov, names) -> list[dict]:
    """The principal directions of the covariance ``posterior_cov`` against ``prior_cov``, both of the parameters
    ``names`` in the coordinates of this module, the narrowest first, each ``{"narrowing": float, "loadings":
    [{"name": str, "power": float}, ...]}``: a generalised eigenvector ``w`` (``Sigma_post w = lambda Sigma_prior w``),
    the combination of the coordinates whose spread the posterior narrows to ``sqrt(lambda)`` of the prior's, its
    components scaled so that the largest in size is +1, every parameter's, the largest in size first (ties in the
    order of ``names``). A ValueError for matrices that are not square, finite and one row a name, and a prior's that
    is not positive definite."""
    posterior, prior = np.asarray(posterior_cov, dtype=np.float64), np.asarray(prior_cov, dtype=np.float64)
    names = [str(name) for name in names]
    size = len(names)
    if posterior.shape != (size, size) or prior.shape != (size, size):
        raise ValueError(f"The two covariances are one row and one column a parameter, {size}; got "
                         f"{posterior.shape} and {prior.shape}.")
    if not (np.isfinite(posterior).all() and np.isfinite(prior).all()):
        raise ValueError("The two covariances are finite.")
    posterior, prior = (posterior + posterior.T) / 2.0, (prior + prior.T) / 2.0
    values, vectors = scipy.linalg.eigh(posterior, prior)
    out = []
    for k in range(size):
        powers = vectors[:, k]
        largest = int(np.argmax(np.abs(powers)))
        powers = powers / powers[largest]
        order = sorted(range(size), key=lambda j: -abs(float(powers[j])))
        out.append({"narrowing": math.sqrt(max(float(values[k]), 0.0)),
                    "loadings": [{"name": names[j], "power": float(powers[j]) + 0.0} for j in order]})
    return out


def angles(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The principal angles between the span of ``a``'s columns and the span of ``b``'s, in degrees, as
    ``scipy.linalg.subspace_angles`` gives them (the largest first); a vector is read as one column."""
    first, second = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    first = first[:, None] if first.ndim == 1 else first
    second = second[:, None] if second.ndim == 1 else second
    return np.degrees(scipy.linalg.subspace_angles(first, second))


def weakest_angles(first, second, *, count: int = WEAKEST) -> list[float]:
    """For k from 1 to ``count`` (at most the parameters), the largest principal angle, in degrees, between the spans
    of the weakest k eigenvectors of the Fisher matrices ``first`` and ``second`` (each its symmetric part's, the
    weakest first): whether their weakest directions turn from one to the other (the module's account)."""
    one, two = np.linalg.eigh(_symmetric(first))[1], np.linalg.eigh(_symmetric(second))[1]
    if one.shape != two.shape:
        raise ValueError(f"Two Fisher matrices compared are of one size; got {one.shape} and {two.shape}.")
    return [float(np.max(angles(one[:, :k], two[:, :k]))) for k in range(1, min(int(count), one.shape[1]) + 1)]

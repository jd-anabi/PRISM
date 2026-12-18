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
recorded for it. Under the covariance used, each number, in its order, is left out where those kept before it explain
all but at most ``UNEXPLAINED_FLOOR`` of its variance: it repeats them (a copy of one, a sum of others), so that it
tells nothing they do not, and its count is recorded apart from the numbers dropped; the factor and its error are
those of the numbers kept. Where the covariance is taken as it is, each half of the replicates (the first half and the
rest) gives a whitening of its own of the numbers kept, its sample covariance taken as it is and its precision scaled
by its own factor, where its replicates outnumber the numbers by five or more and its covariance is positive definite:
the scatter's two factors, below.

THE DIFFERENCES (``difference_reading``). For each parameter j, each replicate's reading at the point stepped by +h
and by -h in coordinate j, simulated under the same random numbers, so that a replicate's noise cancels in the
difference as far as the reader is smooth: ``d_jr = L^-1 (y_r(u + h e_j) - y_r(u - h e_j)) / 2h``; their mean over the
replicates ``D_j``, the whitened derivative; the noise taken off, ``nu_j = trace(C_j) / R``, ``C_j = Cov_r d_jr``, the
squared length the replicates' spread adds to ``|D_j|^2`` in expectation; the signal ``|D_j|^2 - nu_j``; and the
mean's Fisher matrix ``D D^T - B``, ``B_ij = trace(Cov_r(d_ir, d_jr)) / R``, so that its diagonal is the signal. That
is the information in the reader's mean. A parameter that moves the spread of the reader's numbers, or how they vary
together, moves its scatter too, and a normal reader's information counts that: ``tr(S^-1 dS_i S^-1 dS_j) / 2`` beside
the mean's, ``S`` the numbers' covariance. It is read from the same replicates: each replicate's
``K_jr = (a_r a_r^T - b_r b_r^T) / 2h`` times R / (R - 1), ``a_r`` and ``b_r`` its readings at +h and at -h about their
means over the replicates, so that the mean of ``K_jr`` over the replicates is the difference of the two covariances;
the scatter's entry is ``trace(P_1 K_ir P_2 K_js) / 2`` averaged over the pairs of distinct replicates (r, s), so that
no replicate's own noise is squared, its noise taken off, ``nu^s_j``, what the average over every pair, each replicate
with itself among them, adds; and ``P_1`` and ``P_2`` are the precisions the halves' whitenings give, independent of
one another and each unbiased, so that their product is unbiased over the whitenings' sampling too. The average over
pairs is unbiased but for the readings' centring over the replicates, which leaves a bias of the order of sqrt(W) / R
of its error. The Fisher matrix is the sum of the two parts. Where the whitening has no halves (each half of its
replicates outnumbering the numbers kept by fewer than five, or its covariance shrunk), the scatter is not read
(``scatter_unread`` says why): one whitening serving both factors squares its own sampling into ``trace(P K P K)``,
by an amount that does not shrink with the reading (a term of the order of ``trace(G)^2``, ``G`` the whitened slope)
and has no second moment at all where its freedom is 3 or less, and a shrunk precision biases it by more than a
factor, unknown and possibly far above the truth; no reading of it then keeps an honest error. The reading is the
mean's part alone, its Fisher matrix and its error the mean's, a lower bound on what the reader carries where the
covariance was taken as it is, as a cloud's is (where it was shrunk, biased by a factor no reading knows, as the mean's
part always is under a shrunk covariance, above), and ``core.SBI.local_map`` says so among a record's limits.

``nu_j`` and ``nu^s_j`` are what is taken off, not the error of what is left: each diagonal entry's standard error is
read apart, over the replicates and over the whitening's own sampling. Over the replicates: the entry is the average,
over the pairs of distinct replicates, of one kernel, ``d_jr . d_js`` and the scatter's term together, whose variance
is estimated without bias from the kernel's entries (Hoeffding's, ``(4 (R - 2) z1 + 2 z2) / (R (R - 1))``, z2 an
entry's variance and z1 the covariance of two entries that share one replicate, each from the means of the entries'
products over distinct replicates), floored at its second term. Over the whitening: ``(e_w F^m+)^2`` for the mean's
part, ``F^m+`` that part where it is above 0 (else 0) and ``e_w`` the whitening's relative error (exact for a linear
form of the inverse Wishart); for the scatter's part where it is above 0, the inverse Wishart's exact variance of
``trace(P_1 G P_2 G)``, ``G`` the whitened covariance's slope: written in ``trace(G^2)``, twice that part, and
``trace(G^4)``, read from four quarters of the replicates, its whitenings' bias taken off and held between
``trace(G^2)^2 / W`` and ``trace(G^2)^2``; and the two parts' covariance over the whitenings, to first order. Where the
covariance was shrunk, no whitening error is counted (whose reading is biased by a factor unknown, above); with fewer
than four replicates no error is read (infinite). Over seeded simulations of 16 to 446 numbers kept and 128 to 1,024
replicates, the whitening from as many replicates of its own and taken as it is, with halves, this error was 0.91 to
1.18 times ``F_jj``'s spread and covered it at two errors 90 to 99 times in 100, for a parameter learned through the
mean, one through an overall scale of the noise, one through its spread along one direction, ones learned through
both, one learned weakly through both, and one that only turns the noise (its information 0). With no halves and the
covariance taken as it is (8 numbers over 16 replicates and 32 over 48, 400 seeded points each), the mean's part read
alone kept an error 0.90 to 1.27 times its spread, covering it at two errors 91 to 100 times in 100, for a parameter
learned through the mean, one through a scale of the noise (its mean's part 0) and one through both.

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
it. A cloud reads the mean's information alone: its scatter's slope would be a covariance's, fitted from calls whose
replicates share their noise through each replicate, and squared, and no correction of that square's noise is read
here as the differences' is; so a cloud's Fisher matrix is the mean's part, a lower bound on what the reader carries.

THE READING (``eigenvalues``, ``directions``, ``angles``, ``weakest_angles``). The Fisher matrix read here by
differences, ``J^T S^-1 J + tr(S^-1 dS_i S^-1 dS_j) / 2``, is the Fisher information of a normal reader whose
covariance is the one measured, its mean and its covariance both moving with the parameters: a parameter that moves
the spread of its numbers and not their mean reads what that spread tells. It is still a normal reader's: what the
reader's numbers carry beyond their mean and covariance (a skew, a tail that moves) is not counted, so that it is a
lower bound on all the reader carries where those move; and by a cloud, or under a whitening with no halves, it is the
mean's part alone, a lower bound again (but for a covariance shrunk, above). A Fisher matrix's eigenvalues,
ascending; its weakest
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
#: A number whose variance the numbers kept before it leave unexplained is at most this share of its own is read as a
#: combination of them, repeating them, and left out, however the rounding of a factor falls.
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
class Half:
    """The whitening of the numbers kept made from one half of the replicates alone (``Whitening.halves``):
    ``matrix`` (kept, kept), lower triangular, the inverse of the Cholesky factor of that half's sample covariance
    times the square root of its own inverse-Wishart factor; and ``freedom``, that half's replicates less one less the
    numbers kept, above 3."""
    matrix: np.ndarray
    freedom: int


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
    shrunk or nothing was kept; ``repeated``, the numbers left out for repeating others, those kept before each
    explaining all but at most ``UNEXPLAINED_FLOOR`` of its variance; ``freedom``, R - 1 - W where the sample
    covariance was taken as it is, else None; ``halves``, the whitenings of the two halves of the replicates
    (``Half``), each taken as it is, or empty where either half's replicates do not outnumber the numbers kept by five
    or more, or its covariance is not positive definite (the module's account); and ``rows``, the replicates it was
    made from (0 for a whitening made by hand)."""
    columns: np.ndarray
    matrix: np.ndarray
    shrinkage: float
    dropped: int
    factor: float = 1.0
    relative_error: "float | None" = None
    repeated: int = 0
    freedom: "int | None" = None
    halves: tuple = ()
    rows: int = 0

    @property
    def width(self) -> int:
        """The numbers a reading whitened by this holds before any is dropped or left out."""
        return int(self.columns.shape[0]) + int(self.dropped) + int(self.repeated)

    def apply(self, values: np.ndarray) -> np.ndarray:
        """``values`` (..., numbers), the numbers kept whitened: ``matrix v`` for each vector ``v`` on the last axis,
        ``L^-1 v`` scaled by the square root of ``factor``."""
        return np.asarray(values, dtype=np.float64)[..., self.columns] @ self.matrix.T


def _pivoted(covariance: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The Cholesky factor of ``covariance`` over the numbers kept, and their places in it: each number, in its order,
    kept unless those kept before it explain all but at most ``UNEXPLAINED_FLOOR`` of its variance, however the
    rounding of a factor falls; the factor is the whole one where every number is kept."""
    size = covariance.shape[0]
    diagonal = np.diag(covariance)
    try:
        cholesky = np.linalg.cholesky(covariance)
        if (np.diag(cholesky) ** 2 > UNEXPLAINED_FLOOR * diagonal).all():
            return cholesky, np.arange(size, dtype=np.int64)
    except np.linalg.LinAlgError:
        pass
    factor = np.zeros((size, size))
    kept: list[int] = []
    for i in range(size):
        count = len(kept)
        row = (scipy.linalg.solve_triangular(factor[:count, :count], covariance[kept, i], lower=True) if count
               else np.zeros(0))
        left = float(diagonal[i] - row @ row)          # the variance of number i those kept before it leave
        if left > UNEXPLAINED_FLOOR * float(diagonal[i]):
            factor[count, :count] = row
            factor[count, count] = math.sqrt(left)
            kept.append(i)
    count = len(kept)
    return factor[:count, :count].copy(), np.asarray(kept, dtype=np.int64)


def _halves(values: np.ndarray) -> tuple:
    """The whitenings of the first half of the replicates ``values`` (replicates, kept) and of the rest (``Half``),
    each its sample covariance taken as it is and scaled by its own inverse-Wishart factor; empty where either half's
    replicates do not outnumber the numbers by five or more, or its covariance is not positive definite."""
    rows, kept = values.shape
    out = []
    for part in (values[: rows // 2], values[rows // 2:]):
        count = int(part.shape[0])
        freedom = count - 1 - kept
        if freedom <= 3:
            return ()
        covariance = np.atleast_2d(np.cov(part, rowvar=False, ddof=1))
        try:
            cholesky = np.linalg.cholesky(covariance)
        except np.linalg.LinAlgError:
            return ()
        if not (np.diag(cholesky) ** 2 > UNEXPLAINED_FLOOR * np.diag(covariance)).all():
            return ()
        factor = (count - kept - 2) / (count - 1)
        out.append(Half(matrix=scipy.linalg.solve_triangular(cholesky, np.eye(kept), lower=True) * math.sqrt(factor),
                        freedom=int(freedom)))
    return tuple(out)


def whitening(samples: np.ndarray) -> Whitening:
    """The whitening of a reader's numbers from ``samples`` (replicates, numbers), its replicates at a point: each
    number whose variance over them (one degree of freedom taken) is at most ``FLOOR_VARIANCE`` dropped; the
    covariance of the rest the sample covariance or shrunk (``shrunk_covariance``, as the replicates outnumber them);
    each of the rest, in its order, left out where those kept before it explain all but at most ``UNEXPLAINED_FLOOR``
    of its variance under that covariance (it repeats them); and the numbers kept whitened by the inverse of the
    Cholesky factor of their covariance, scaled by the square root of the inverse-Wishart factor of the numbers kept
    where that covariance is the sample covariance as it is, its relative error beside it, and with it the whitenings
    of the two halves of the replicates (the module's account). A ValueError for fewer than two replicates and a number
    that is not finite."""
    values = _samples(samples)
    varying = np.flatnonzero(values.var(axis=0, ddof=1) > FLOOR_VARIANCE).astype(np.int64)
    dropped = int(values.shape[1] - varying.shape[0])
    rows = int(values.shape[0])
    if varying.shape[0] == 0:
        return Whitening(columns=varying, matrix=np.zeros((0, 0)), shrinkage=0.0, dropped=dropped, rows=rows)
    covariance, weight = shrunk_covariance(values[:, varying])
    cholesky, places = _pivoted(covariance)
    columns = varying[places]
    kept = int(columns.shape[0])
    taken = _taken_as_it_is(rows, int(varying.shape[0]))
    factor = (rows - kept - 2) / (rows - 1) if taken else 1.0
    error = (math.sqrt(2.0 / (rows - kept - 4)) if rows - kept - 4 > 0 else math.inf) if taken else None
    matrix = scipy.linalg.solve_triangular(cholesky, np.eye(kept), lower=True) * math.sqrt(factor)
    return Whitening(columns=columns, matrix=matrix, shrinkage=weight, dropped=dropped, factor=float(factor),
                     relative_error=error, repeated=int(varying.shape[0] - kept),
                     freedom=rows - 1 - kept if taken else None,
                     halves=_halves(values[:, columns]) if taken else (), rows=rows)


def scatter_unread(white: Whitening) -> "str | None":
    """Why the information in the reader's scatter is not read under ``white``, in words that follow "the scatter is
    not read: ", or None where it is: it is read under the two halves' whitenings alone (the module's account)."""
    if white.halves:
        return None
    kept = int(white.columns.shape[0])
    if kept == 0:
        return "the whitening keeps no number"
    if white.freedom is None and white.rows:
        return (f"the whitening's covariance was shrunk, its {white.rows:,} replicates too few for its "
                f"{kept + int(white.repeated):,} numbers, so that no half of them whitens the scatter")
    if white.freedom is None:
        return "the whitening has no halves of replicates of its own to whiten the scatter"
    first = white.rows // 2
    freedoms = (first - 1 - kept, white.rows - first - 1 - kept)
    if min(freedoms) <= 3:
        return (f"the halves of the whitening's {white.rows:,} replicates leave freedoms of {freedoms[0]:,} and "
                f"{freedoms[1]:,} over the {kept:,} numbers kept, and the scatter's whitening takes 4 at least in each")
    return "a half of the whitening's replicates gives a covariance that is not positive definite"


# ── the differences ──────────────────────────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True, eq=False)
class DifferenceReading:
    """The derivatives at a point by differences (``difference_reading``), for P parameters: ``step``, h, in the
    coordinates; ``mean`` (P, kept), each parameter's whitened mean difference ``D_j``; ``noise`` (P,), ``nu_j``, the
    noise taken off ``|D_j|^2``; ``signal`` (P,), ``|D_j|^2 - nu_j``; ``fisher_mean`` (P, P), ``D D^T - B``, the
    information in the reader's mean; ``scatter`` (P, P), the information in its scatter, and ``scatter_noise`` (P,),
    the noise taken off its diagonal, each None where the scatter is not read, and ``scatter_unread`` why
    (``scatter_unread``; None where it is read); ``fisher`` (P, P), the two parts' sum, the mean's part alone where the
    scatter is not read; ``replicates``, R; and ``error`` (P,), each diagonal entry of ``fisher``'s standard error,
    infinite where it has no bound (the module's account)."""
    step: float
    mean: np.ndarray
    noise: np.ndarray
    signal: np.ndarray
    fisher: np.ndarray
    replicates: int
    error: np.ndarray
    fisher_mean: np.ndarray
    scatter: "np.ndarray | None"
    scatter_noise: "np.ndarray | None"
    scatter_unread: "str | None" = None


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
    r under the same random numbers at both, whitened by ``white``; the information in the reader's mean and, where
    ``white`` has its halves, in its scatter, and their sum. A ValueError for readings of other shapes, numbers that
    are not finite, and a step that is not a finite number above 0."""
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
    fisher_mean = mean @ mean.T - crossed
    fisher_mean = (fisher_mean + fisher_mean.T) / 2.0
    unread = scatter_unread(white)
    if unread is None:
        sides = _sides(plus, minus, white)
        scatter, scatter_noise = _scatter(sides, step)
        fisher = fisher_mean + scatter
    else:
        sides, scatter, scatter_noise, fisher = None, None, None, fisher_mean
    error = _errors(plus, minus, d, mean, sides, step, white, np.diag(fisher_mean),
                    None if scatter is None else np.diag(scatter))
    return DifferenceReading(step=step, mean=mean, noise=noise, signal=np.sum(mean ** 2, axis=1) - noise,
                             fisher=fisher, replicates=int(replicates), error=error, fisher_mean=fisher_mean,
                             scatter=scatter, scatter_noise=scatter_noise, scatter_unread=unread)


#: The entries of the scatter's whitened mean matrices held at once, in blocks of their rows.
_BLOCK: int = 1 << 24


def _sides(plus: np.ndarray, minus: np.ndarray, white: Whitening) -> tuple:
    """The readings at +h and at -h about their means over the replicates, whitened for the scatter's first factor
    and for its second: ``(a1, b1, a2, b2)``, each (P, R, kept), by the two halves' whitenings of ``white``."""
    a = plus[..., white.columns]
    b = minus[..., white.columns]
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    one, two = white.halves
    return a @ one.matrix.T, b @ one.matrix.T, a @ two.matrix.T, b @ two.matrix.T


def _dots(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """(R, P, P): for each replicate r, ``x[j, r] . y[k, r]`` for every pair of parameters."""
    return np.swapaxes(x, 0, 1) @ np.transpose(y, (1, 2, 0))


def _scatter(sides: tuple, step: float) -> tuple[np.ndarray, np.ndarray]:
    """The information in the reader's scatter (P, P), and the noise taken off its diagonal (P,) (the module's
    account), from ``sides`` (``_sides``)."""
    a1, b1, a2, b2 = sides
    parameters, replicates, kept = a1.shape
    c = replicates / ((replicates - 1) * 2.0 * step)
    # trace(P_1 Kbar_j P_2 Kbar_k), from Y_j = c / R (A1_j^T A2_j - B1_j^T B2_j), its rows taken a block at a time
    between = np.zeros((parameters, parameters))
    rows = max(1, _BLOCK // max(1, parameters * kept))
    for start in range(0, kept, rows):
        part = slice(start, start + rows)
        y = (np.swapaxes(a1[:, :, part], 1, 2) @ a2 - np.swapaxes(b1[:, :, part], 1, 2) @ b2) * (c / replicates)
        flat = y.reshape(parameters, -1)
        between += flat @ flat.T
    # each replicate's own trace(P_1 K_jr P_2 K_kr), summed over the replicates
    first = (_dots(a1, a1), _dots(a1, b1), _dots(b1, b1))
    second = (_dots(a2, a2), _dots(a2, b2), _dots(b2, b2))
    crossed = first[1] * second[1]
    own = c * c * np.sum(first[0] * second[0] - crossed - np.swapaxes(crossed, 1, 2) + first[2] * second[2], axis=0)
    pairs = replicates * (replicates - 1)
    scatter = (replicates ** 2 * between - own) / pairs
    scatter = (scatter + scatter.T) / 4.0
    return scatter, np.diag(between) / 2.0 - np.diag(scatter)


def _spread_of(kernel: np.ndarray) -> float:
    """The variance of the mean of the symmetric ``kernel``'s entries off its diagonal (one a pair of distinct
    replicates), estimated without bias from them: ``(4 (R - 2) z1 + 2 z2) / (R (R - 1))``, z2 an entry's variance
    and z1 the covariance of two entries that share one replicate, each read from the means of the entries' products
    over distinct replicates; floored at its second term, and at 0."""
    n = kernel.shape[0]
    h = kernel - (float(kernel.sum()) - float(np.trace(kernel))) / (n * (n - 1))
    np.fill_diagonal(h, 0.0)
    total = float(h.sum())
    q2 = float(np.sum(h * h))
    rows = h.sum(axis=1)
    q3 = float(rows @ rows) - q2
    q4 = total * total - 2.0 * q2 - 4.0 * q3
    n2, n3, n4 = n * (n - 1), n * (n - 1) * (n - 2), n * (n - 1) * (n - 2) * (n - 3)
    z2 = q2 / n2 - q4 / n4
    z1 = q3 / n3 - q4 / n4
    return max((4.0 * (n - 2) * z1 + 2.0 * z2) / n2, 2.0 * z2 / n2, 0.0)


def _moments(freedom: int) -> tuple[float, float]:
    """``(a, b)``: the covariance of a whitening's precision, its expectation the identity, made from a sample
    covariance taken as it is of freedom m, ``Cov(P_ij, P_kl) = a d_ij d_kl + b (d_ik d_jl + d_il d_jk)``, the inverse
    Wishart's: ``a = 2 / (m (m - 3))``, ``b = (m - 1) / (m (m - 3))``."""
    m = float(freedom)
    return 2.0 / (m * (m - 3.0)), (m - 1.0) / (m * (m - 3.0))


def _halves_spread(j: int, sides: tuple, c: float, kept: int, scatter: float, information: float,
                   along: np.ndarray, white: Whitening) -> float:
    """The variance the two halves' whitenings' sampling gives parameter j's scatter entry, and twice its covariance
    with the mean's entry, to first order (the module's account): ``scatter`` and ``information`` the two entries,
    ``along`` the mean part's ``K D`` under the whole whitening."""
    a1, b1, a2, b2 = sides
    replicates = a1.shape[1]
    (p, q), (r, s) = _moments(white.halves[0].freedom), _moments(white.halves[1].freedom)
    t2 = 2.0 * scatter
    quarter = replicates // 4
    ys = [c / quarter * (a1[j, k * quarter:(k + 1) * quarter].T @ a2[j, k * quarter:(k + 1) * quarter]
                         - b1[j, k * quarter:(k + 1) * quarter].T @ b2[j, k * quarter:(k + 1) * quarter])
          for k in range(4)]
    plug = float(np.sum((ys[0] @ ys[1].T) * (ys[2] @ ys[3].T).T))     # trace(P_1 K_1 P_2 K_2 P_1 K_3 P_2 K_4)
    t4 = ((plug - ((1.0 + p + q) * s + q * (1.0 + r)) * t2 * t2)
          / ((1.0 + p + q) * (1.0 + r + s) + 2.0 * q * s))
    t4 = min(max(t4, t2 * t2 / kept), t2 * t2)
    variance = ((p + r + p * r + 2.0 * q * s) * t2 * t2
                + (2.0 * q + 2.0 * s + 2.0 * p * s + 2.0 * r * q + 2.0 * q * s) * t4) / 4.0
    if information > 0.0:
        crossed = min(max(float(along @ along), 0.0), information * math.sqrt(t4))
        variance += 2.0 * 0.25 * ((p + r) * information * t2 + 2.0 * (q + s) * crossed)
    return variance


def _errors(plus: np.ndarray, minus: np.ndarray, d: np.ndarray, mean: np.ndarray, sides: "tuple | None",
            step: float, white: Whitening, information: np.ndarray,
            scattered: "np.ndarray | None") -> np.ndarray:
    """Each parameter's standard error of its Fisher matrix's diagonal entry, the sum of ``information`` (the mean's
    part) and ``scattered`` (the scatter's; None where the scatter is not read, the entry the mean's part alone) (the
    module's account): ``d`` (P, R, kept) the whitened differences and ``mean`` their mean over the replicates, and
    ``sides`` the scatter's whitened readings (``_sides``; None where it is not read)."""
    parameters, replicates, kept = d.shape
    c = replicates / ((replicates - 1) * 2.0 * step)
    out = np.empty(parameters, dtype=np.float64)
    for j in range(parameters):
        if replicates < 4:
            out[j] = math.inf
            continue
        part = float(information[j])
        kernel = d[j] @ d[j].T
        if sides is not None:
            a1, b1, a2, b2 = sides
            first = (a1[j] @ a1[j].T, a1[j] @ b1[j].T, b1[j] @ b1[j].T)
            second = (a2[j] @ a2[j].T, a2[j] @ b2[j].T, b2[j] @ b2[j].T)
            crossed = first[1] * second[1]
            kernel = kernel + (c * c / 2.0) * (first[0] * second[0] - crossed - crossed.T + first[2] * second[2])
        variance = _spread_of(kernel)
        if white.relative_error is not None and part > 0.0:
            variance += (float(white.relative_error) * part) ** 2
        if sides is not None and float(scattered[j]) > 0.0:
            ca = plus[j][:, white.columns] - plus[j][:, white.columns].mean(axis=0)
            cb = minus[j][:, white.columns] - minus[j][:, white.columns].mean(axis=0)
            xa, xb = ca @ white.matrix.T, cb @ white.matrix.T
            along = (c / replicates) * (xa.T @ (xa @ mean[j]) - xb.T @ (xb @ mean[j]))
            variance += _halves_spread(j, sides, c, kept, float(scattered[j]), part, along, white)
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

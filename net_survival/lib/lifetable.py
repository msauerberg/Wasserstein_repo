"""Life-table maths, survivorship crossovers Z(x), and the W1 / e0 identity.

This module holds everything that both the one-dimensional and the
two-dimensional analyses need.  Nothing here touches the file system or
matplotlib.

Notation
--------
For a population with survivorship ``l(x)`` normalised to ``l(0) = 1``:

* the cumulative hazard is ``H(x) = -ln l(x)``;
* the age-at-death density is ``d(x) = l(x) - l(x+1)``;
* ``e_0 = sum_{x>=1} l(x) + 0.5`` (trapezoid rule with ``a_x = 0.5``).

For two populations A and B the paper's crossover indicator is

.. math::

    Z(x) = \\int_0^x [\\mu_A(t) - \\mu_B(t)]\\,dt
         = H_A(x) - H_B(x)
         = -\\ln R,\\qquad
    R = \\frac{l_A(x)}{l_B(x)} = \\prod_{i=0}^{x-1}\\frac{p_i^A}{p_i^B}.

``Z(x) < 0`` exactly where ``l_A(x) > l_B(x)``.  So the survivorship functions
do **not** cross iff ``Z(x)`` never changes sign, and every sign change of
``Z(x)`` is a crossover of the two ``l(x)`` curves.

The Wasserstein-1 distance between the two age-at-death distributions is the
area between the survivorship curves, and the life-expectancy gap is the
*signed* area::

    W1        = sum_x |l_A(x) - l_B(x)|      = P + N
    e0A - e0B = sum_x  (l_A(x) - l_B(x))     = P - N

with ``P`` and ``N`` the positive and negative parts, i.e. the areas over the
ages where ``Z(x) < 0`` and ``Z(x) > 0`` respectively.  Eliminating ``P`` gives
the identity reported throughout the analyses::

    W1 = (e0A - e0B) + 2 * min(P, N)

so ``2 * min(P, N)`` is exactly the amount by which the Wasserstein distance
exceeds the life-expectancy gap, and it vanishes iff there is no crossover.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.stats import entropy

# Curves below this value are treated as exhausted and excluded from the
# log-ratio Z(x).  Any crossing down there involves less than one death in a
# billion and, in the population framework, is usually pure rounding error.
TAIL_FLOOR = 1e-9

__all__ = [
    "parse_age",
    "lx_from_qx",
    "dx_from_lx",
    "survival_from_counts",
    "cumulative_hazard_difference",
    "sign_change_ages",
    "kl_divergence",
    "jaccard_distance",
    "compare_survival",
    "compare_pair",
    "survivorship_matrix",
    "observed_survival_matrix",
    "cal_survival_matrix",
    "standardized_death_matrix",
    "pairs_within_group",
    "run_pairs",
    "tidy_pair_frame",
    "crossover_summary",
    "quantiles_at",
    "w1_shift_dispersion",
    "w2_squared_decomposition",
]


# --------------------------------------------------------------------------
# Basic life-table construction
# --------------------------------------------------------------------------

def parse_age(value) -> int:
    """Turn an HMD age label into an integer (``'110+'`` -> ``110``)."""
    if isinstance(value, str):
        value = value.strip().rstrip("+")
    return int(value)


def lx_from_qx(qx: Sequence[float]) -> np.ndarray:
    """Survivorship ``l(x)`` with radix 1 from single-age death probabilities.

    ``qx`` must be ordered by age and start at age 0.  The returned array has
    the same length as ``qx``: ``l(0) = 1`` and ``l(x+1) = l(x) * (1 - q_x)``.
    """
    qx = np.asarray(qx, dtype=float)
    if np.any(np.isnan(qx)):
        raise ValueError("qx contains missing values")
    return np.concatenate(([1.0], np.cumprod(1.0 - qx)[:-1]))


def dx_from_lx(lx: Sequence[float]) -> np.ndarray:
    """Age-at-death distribution from survivorship, normalised to sum to 1."""
    lx = np.asarray(lx, dtype=float)
    dx = np.concatenate((-np.diff(lx), [lx[-1]]))
    total = dx.sum()
    return dx / total if total > 0 else dx


def survival_from_counts(counts: Sequence[float]) -> np.ndarray:
    """Survival function of an *observed* age-at-death distribution.

    Used for the population framework, where the deaths at age ``x`` are the
    real counts ``N(x) * m(x)`` rather than the life-table deaths ``l(x) *
    m(x)``.  Returns ``Gbar(x) = P(age at death >= x)`` with ``Gbar(0) = 1``.

    **This is not a survivorship function.**  It is the complementary CDF of an
    observed distribution, shaped by the age structure of the real population as
    much as by mortality, and it is not ``exp(-H(x))`` for any cohort's hazard
    schedule.  Two consequences:

    * ``-ln(Gbar_A / Gbar_B)`` is *not* a difference of cumulative hazards, so
      the hazard reading of ``Z(x)`` does not carry over to this framework.  It
      is only a monotone re-expression of the gap between the two curves.
    * The *geometry* does carry over, and that is what the crossover analysis
      needs.  Because ``W1 = int |Gbar_A - Gbar_B|`` and the gap in mean age at
      death is ``int (Gbar_A - Gbar_B)``, the decomposition
      ``W1 = gap + 2 min(P, N)`` still holds exactly, and ``min(P, N) = 0`` iff
      the two curves never cross.  Counting crossings of ``Gbar`` is therefore
      the right test of whether ``W1`` equals the gap in mean age at death.

    See :func:`observed_survival_matrix` for the vectorised version used by the
    analyses.
    """
    counts = np.asarray(counts, dtype=float)
    counts = np.clip(counts, 0.0, None)
    total = counts.sum()
    if total <= 0:
        raise ValueError("death counts sum to zero")
    f = counts / total
    return 1.0 - np.concatenate(([0.0], np.cumsum(f)[:-1]))


# --------------------------------------------------------------------------
# Z(x) and its sign changes
# --------------------------------------------------------------------------

def cumulative_hazard_difference(
    lx_a: Sequence[float],
    lx_b: Sequence[float],
    min_lx: float = TAIL_FLOOR,
) -> np.ndarray:
    """``Z(x) = H_A(x) - H_B(x) = -ln(l_A(x) / l_B(x))``.

    Ages where either curve has fallen to ``min_lx`` or below are returned as
    ``nan``.  Some floor is required, not merely convenient: the observed
    age-at-death distributions of the population framework reach exactly zero
    once the deaths are exhausted, and can undershoot to ``-1e-16`` in floating
    point, so an unfloored log-ratio manufactures sign changes out of rounding
    error in a part of the age range that carries no mass at all.  With the
    default ``TAIL_FLOOR`` this costs about two percentage points of the
    population framework's crossing share and nothing at all in the life-table
    framework; see the sensitivity table in the README.
    """
    lx_a = np.asarray(lx_a, dtype=float)
    lx_b = np.asarray(lx_b, dtype=float)
    valid = (lx_a > min_lx) & (lx_b > min_lx)
    D = np.full(lx_a.shape, np.nan)
    D[valid] = np.log(lx_b[valid]) - np.log(lx_a[valid])
    return D


def sign_change_ages(
    ages: Sequence[int],
    D: Sequence[float],
    tol: float = 0.0,
) -> list[int]:
    """Ages at which ``Z(x)`` changes sign.

    A crossing is recorded at the first age carrying the new sign.  Values with
    ``|D| <= tol`` count as zero and are skipped rather than treated as a
    crossing, so a curve that touches and bounces back is not double-counted.
    ``Z(0) = 0`` by construction and never yields a crossing.
    """
    ages = np.asarray(ages)
    D = np.asarray(D, dtype=float)
    keep = np.isfinite(D) & (np.abs(D) > tol)
    if keep.sum() < 2:
        return []
    signs = np.sign(D[keep])
    changed = signs[1:] != signs[:-1]
    # Ages are integers on a single-year grid but midpoints (e.g. 62.5) on the
    # abridged grid of the two-dimensional analysis; keep whichever came in.
    return [_as_age(v) for v in ages[keep][1:][changed]]


def _as_age(value):
    value = float(value)
    return int(value) if value.is_integer() else value


# --------------------------------------------------------------------------
# How much of the survival difference is a difference in advantage
# --------------------------------------------------------------------------

def advantage_segments(
    ages: Sequence[int],
    weighted_gap: Sequence[float],
    crossing_ages: Sequence[int],
) -> np.ndarray:
    """Mass of each maximal age range on which the same population leads.

    ``Z(x)`` partitions the age range into runs of constant sign: within a run
    one population holds the survival advantage throughout, and each sign change
    hands the advantage over.  This returns what each run is worth, namely
    ``sum_{x in run} c_x |l_A(x) - l_B(x)|``, so the masses are in years and add
    up to ``W1`` exactly.  A run therefore counts for as much as the survivorship
    area it actually commands, which is what a bare crossing count cannot see: a
    curve that grazes the other one in the tail opens a new run worth almost
    nothing.
    """
    ages = np.asarray(ages)
    weighted_gap = np.asarray(weighted_gap, dtype=float)
    segment = np.zeros(len(ages), dtype=int)
    for age in crossing_ages:
        segment[np.searchsorted(ages, age):] += 1
    return np.array([np.abs(weighted_gap[segment == i]).sum()
                     for i in range(segment.max() + 1)])


def advantage_regimes(mass: Sequence[float]) -> float:
    """``Psi``, the effective number of advantage regimes.

    The inverse Simpson index of the regime masses,

        Psi = 1 / sum_r theta_r^2,     theta_r = m_r / W1,

    where ``theta_r`` is regime ``r``'s share of the area between the curves.
    (The shares are written ``theta`` rather than ``p`` because ``p(x)`` is the
    survival probability; ``theta_r`` is a share of years, not a probability, and
    its index runs over regimes, not ages.)

    ``Psi`` is 1 when one population leads everywhere -- and, crucially, still
    essentially 1 when the other one leads over a stretch that carries no weight.
    It reaches ``k`` only when the ``k`` runs of constant sign each command an
    equal share.  Unlike the crossing count it is continuous in the data: a
    crossing that appears as two curves separate raises ``Psi`` from 1 gradually
    rather than stepping it to 2.

    ``Psi`` is not a function of ``dEO`` and ``W1``.  With two runs it is
    equivalent to ``Lambda = 2 min(P,N)/W1``, but from three runs on it carries
    information neither of them holds, because ``P`` and ``N`` pool all runs of
    the same sign and so cannot tell one long reversal from several short ones.
    """
    mass = np.asarray(mass, dtype=float)
    total = mass.sum()
    if total <= 0:
        return 1.0
    theta = mass / total
    return float(1.0 / np.square(theta).sum())


# --------------------------------------------------------------------------
# Distributional distances used alongside W1
# --------------------------------------------------------------------------

def kl_divergence(dx_a: Sequence[float], dx_b: Sequence[float]) -> float:
    """Kullback-Leibler divergence, clipped away from zero."""
    eps = 1e-12
    return float(entropy(np.clip(dx_a, eps, 1), np.clip(dx_b, eps, 1)))


def jaccard_distance(dx_a: Sequence[float], dx_b: Sequence[float]) -> float:
    """One minus the overlap of the two age-at-death distributions."""
    numerator = float(np.sum(np.minimum(dx_a, dx_b)))
    denominator = float(np.sum(np.maximum(dx_a, dx_b)))
    if denominator == 0:
        return 0.0
    return 1.0 - numerator / denominator


# --------------------------------------------------------------------------
# The pairwise comparison
# --------------------------------------------------------------------------

def _restrict(ages: np.ndarray, lx: np.ndarray, start_age: int):
    """Condition on survival to ``start_age`` and renormalise to l = 1 there."""
    keep = ages >= start_age
    if not keep.any():
        return None
    lx = lx[keep]
    if lx[0] <= 0:
        return None
    return ages[keep], lx / lx[0]


def age_weights(ages: Sequence[float], rule: str = "lifetable",
                terminal: float | None = None) -> np.ndarray:
    """Quadrature weights ``c`` such that ``e_x = ages[0] + sum(c * l)``.

    Because the same weights are applied to ``l_A``, ``l_B`` and ``|l_A - l_B|``,
    the identity ``W1 = ex_diff + 2 min(P, N)`` holds for any non-negative
    choice; the rule only fixes what the numbers mean.

    ``"lifetable"``
        Trapezoid rule over the age grid, the usual life-table convention with
        ``a_x`` at the middle of the interval.  On a single-year grid this is
        ``c = [0.5, 1, 1, ..., 1]``, i.e. ``e_0 = sum_{x>=1} l(x) + 0.5``.
    ``"grid"``
        Exact for a distribution carried by point masses sitting *on* the grid
        points, which is how the abridged, cause-specific data of the
        two-dimensional analysis is represented: the deaths of an age group are
        placed at its midpoint.  The open-ended last group gets no weight,
        matching the CDF integral used for the 2D Wasserstein distances.

    ``terminal`` closes an open-ended last age group properly.  When the grid
    ends at an open interval such as 100+, the survivors ``l(omega)`` live on
    average ``a = 1/m(omega+)`` further years, so the standard life table sets
    ``L(omega+) = a * l(omega)`` and the last weight becomes
    ``0.5 * width + a`` rather than ``width``.  Passing ``terminal=a`` applies
    that; the default reproduces ``a = width/2``, i.e. the same trapezoid used
    at every other age.

    Note that ``terminal`` must be *common to both members of a pair*, or the
    identity breaks: ``ex_diff`` would acquire a term
    ``a_A l_A(omega) - a_B l_B(omega)`` that is not of the form
    ``c * (l_A - l_B)``.  The analyses therefore use one fixed value for every
    population.  That is also the more accurate choice: ``1/m(omega+)`` estimated
    per population rests on a handful of deaths in small populations and yields
    values as extreme as 9 years of remaining life at age 100, which is
    demographically impossible.  Because ``l(omega)`` is small, the choice of
    ``a`` barely moves ``e_0`` at all.
    """
    ages = np.asarray(ages, dtype=float)
    n = len(ages)
    if n < 2:
        return np.zeros(n)
    widths = np.diff(ages)
    if rule == "grid":
        c = np.concatenate(([0.0], widths))
        if terminal is not None:
            c[-1] = float(terminal)
        return c
    if rule == "lifetable":
        padded = np.concatenate((widths, [widths[-1]]))
        c = 0.5 * (np.concatenate(([0.0], widths)) + padded)
        c[0] = 0.5 * widths[0]
        if terminal is not None:
            c[-1] = 0.5 * widths[-1] + float(terminal)
        return c
    raise ValueError(f"unknown weight rule {rule!r}")


def compare_survival(
    ages: Sequence[int],
    lx_a: Sequence[float],
    lx_b: Sequence[float],
    start_age: int = 0,
    suffix: str = "",
    weight_rule: str = "lifetable",
    terminal: float | None = None,
    min_lx: float = TAIL_FLOOR,
    tol: float = 0.0,
    with_distances: bool = True,
) -> dict | None:
    """Compare two survivorship curves and return every metric in one dict.

    ``lx_a`` / ``lx_b`` may be life-table survivorship or the ``G(x)`` of an
    observed age-at-death distribution; the arithmetic is identical.  Pass
    ``start_age=30`` to run the variant that assumes no mortality below age 30,
    so that every death falls at age 30 or above and the volatile young ages
    drop out.  That is implemented by conditioning on survival to ``start_age``
    and renormalising, which is equivalent: setting ``q(x) = 0`` below
    ``start_age`` leaves ``l(x) = 1`` there, so those ages contribute nothing to
    any difference, and every reported quantity except the absolute level of
    ``ex`` is identical (verified numerically to 0 in the self-tests).

    Returned keys (each with ``suffix`` appended):

    ``ex_A``, ``ex_B``, ``ex_diff``
        Remaining life expectancy from the first age on the grid (i.e. ``e_0``
        when ``start_age`` is 0, ``e_30`` when it is 30) and its A-minus-B gap.
    ``W1``
        Wasserstein-1 distance, i.e. the area between the two curves.
    ``P``, ``N``, ``min_PN``
        Positive and negative parts of ``l_A - l_B`` (equivalently, the areas
        over the ages where ``Z(x) < 0`` and ``Z(x) > 0``) and their minimum.
    ``W1_identity``, ``identity_residual``
        ``ex_diff + 2 * min(P, N)``, which reproduces ``W1`` whenever A is the
        longer-lived population (``ex_diff >= 0``); use :func:`compare_pair`
        to guarantee that ordering.  ``identity_residual`` uses ``|ex_diff|``
        and is therefore zero up to floating point regardless of ordering — it
        is the numerical check that the decomposition holds.
    ``n_crossings``, ``has_crossing``, ``first_crossing_age``, ``crossing_ages``
        Sign changes of ``Z(x)``.
    ``reversal_share``, ``advantage_regimes``, ``minor_segment_share``
        The magnitude-weighted alternatives to the crossing count:
        ``Lambda = 2 min(P,N)/W1`` in ``[0,1]``, the share of the distance that is
        offsetting rather than net; ``Psi = 1/sum_r theta_r^2 >= 1``, the effective
        number of advantage regimes; and ``1 - max_r theta_r``, the weight of
        everything outside the leading regime.  See :func:`advantage_regimes`.
    ``a_dominates``
        ``True`` when ``l_A >= l_B`` at every age (the no-crossover condition).
    ``Z_min``, ``Z_max``
        Range of ``Z(x)`` over the valid ages.
    ``KL``, ``Jaccard``
        Only when ``with_distances`` and ``start_age == 0``.
    """
    ages = np.asarray(ages)
    ra = _restrict(ages, np.asarray(lx_a, dtype=float), start_age)
    rb = _restrict(ages, np.asarray(lx_b, dtype=float), start_age)
    if ra is None or rb is None:
        return None
    ages_r, la = ra
    _, lb = rb
    if la.shape != lb.shape:
        raise ValueError("survivorship curves must share the same age grid")

    weights = age_weights(ages_r, weight_rule, terminal=terminal)
    diff = weights * (la - lb)
    P = float(diff[diff > 0].sum())
    # abs(), not negation: an empty sum negates to -0.0, which then propagates
    # through min(P, N) and prints as "-0.000" in every table downstream.
    N = float(np.abs(diff[diff < 0].sum()))
    # Remaining life expectancy measured from the first age on the grid; the
    # origin cancels in ex_diff, so the identity is unaffected by it.
    ex_a = float(weights @ la)
    ex_b = float(weights @ lb)
    ex_diff = P - N              # == sum(weights * (la - lb)) == ex_a - ex_b
    W1 = P + N                   # == sum(weights * |la - lb|)
    W1_identity = ex_diff + 2.0 * min(P, N)

    D = cumulative_hazard_difference(la, lb, min_lx=min_lx)
    crossings = sign_change_ages(ages_r, D, tol=tol)
    finite = np.isfinite(D)

    # The regime masses and the two magnitude-weighted measures built on them:
    # Lambda = reversal_share, Psi = advantage_regimes.
    mass = advantage_segments(ages_r, diff, crossings)
    regimes = advantage_regimes(mass)
    theta = mass / W1 if W1 > 0 else np.ones(1)

    out = {
        f"ex_A{suffix}": ex_a,
        f"ex_B{suffix}": ex_b,
        f"ex_diff{suffix}": ex_diff,
        f"W1{suffix}": W1,
        f"P{suffix}": P,
        f"N{suffix}": N,
        f"min_PN{suffix}": min(P, N),
        f"W1_identity{suffix}": W1_identity,
        f"identity_residual{suffix}": W1 - abs(ex_diff) - 2.0 * min(P, N),
        f"n_crossings{suffix}": len(crossings),
        f"has_crossing{suffix}": len(crossings) > 0,
        f"advantage_regimes{suffix}": regimes,
        f"reversal_share{suffix}": (2.0 * min(P, N) / W1) if W1 > 0 else 0.0,
        f"minor_segment_share{suffix}": float(1.0 - theta.max()),
        f"first_crossing_age{suffix}": crossings[0] if crossings else np.nan,
        f"last_crossing_age{suffix}": crossings[-1] if crossings else np.nan,
        f"crossing_ages{suffix}": ";".join(str(a) for a in crossings),
        f"a_dominates{suffix}": bool(np.all(diff >= 0)),
        f"Z_min{suffix}": float(np.nanmin(D)) if finite.any() else np.nan,
        f"Z_max{suffix}": float(np.nanmax(D)) if finite.any() else np.nan,
        f"last_valid_age{suffix}": _as_age(ages_r[finite][-1]) if finite.any() else np.nan,
    }

    if with_distances and start_age == 0:
        dx_a = dx_from_lx(la)
        dx_b = dx_from_lx(lb)
        out[f"KL{suffix}"] = kl_divergence(dx_a, dx_b)
        out[f"Jaccard{suffix}"] = jaccard_distance(dx_a, dx_b)

    return out


def compare_pair(
    ages: Sequence[int],
    lx_a: Sequence[float],
    lx_b: Sequence[float],
    start_ages: Iterable[int] = (0, 30),
    order_by_life_expectancy: bool = True,
    **kwargs,
) -> dict | None:
    """Run :func:`compare_survival` for several starting ages at once.

    The results for ``start_age = 0`` carry no suffix; every other starting age
    ``s`` gets the suffix ``_{s}`` (e.g. ``W1_30``, ``n_crossings_30``).

    With ``order_by_life_expectancy`` the two curves are swapped if necessary so
    that A is the longer-lived population at the *lowest* starting age.  That is
    the convention the ``W1 = e0A - e0B + 2 min(P, N)`` identity assumes; the
    returned ``swapped`` flag says whether the swap happened.  Note that the
    ranking can still differ at a higher starting age (a population may have the
    higher ``e_0`` but the lower ``e_30``), in which case ``W1_identity_30``
    will not reproduce ``W1_30`` — a genuine finding, not a bug.
    """
    ages = np.asarray(ages)
    lx_a = np.asarray(lx_a, dtype=float)
    lx_b = np.asarray(lx_b, dtype=float)

    swapped = False
    if order_by_life_expectancy:
        # Rank with the same quadrature the life expectancies use, otherwise on
        # an unequally spaced grid the ordering can disagree with ex_diff.
        weights = age_weights(ages, kwargs.get("weight_rule", "lifetable"),
                              terminal=kwargs.get("terminal"))
        if weights @ lx_b > weights @ lx_a:
            lx_a, lx_b = lx_b, lx_a
            swapped = True

    result: dict = {"swapped": swapped}
    for start in start_ages:
        suffix = "" if start == 0 else f"_{start}"
        part = compare_survival(ages, lx_a, lx_b, start_age=start, suffix=suffix, **kwargs)
        if part is None:
            return None
        result.update(part)
    return result


# --------------------------------------------------------------------------
# Decomposing the distance
# --------------------------------------------------------------------------

def quantiles_at(dx: Sequence[float], ages: Sequence[float],
                 levels: Sequence[float]) -> np.ndarray:
    """Quantile function ``Q(p) = min{x : F(x) >= p}`` of a discrete distribution.

    ``dx`` is an age-at-death probability mass function over ``ages``.  Both
    decompositions below work on the quantile function rather than on the
    density, because that is where the Wasserstein distance is an integral of a
    plain difference.
    """
    F = np.cumsum(np.asarray(dx, dtype=float))
    F[-1] = max(F[-1], 1.0)          # guard against rounding below 1
    ages = np.asarray(ages, dtype=float)
    idx = np.searchsorted(F, np.asarray(levels, dtype=float), side="left")
    return ages[np.clip(idx, 0, len(ages) - 1)]


def _folded_levels(dx_a: Sequence[float], dx_b: Sequence[float]) -> np.ndarray:
    """Breakpoints of both quantile functions, folded into ``[0, 0.5]``.

    The shift/dispersion split pairs each quantile level ``p`` with its mirror
    ``1 - p``, which only works if the two halves of the grid line up exactly.
    Building the full grid by unioning the levels with their mirrors does *not*
    guarantee that: for a level ``eps`` in the far tail, ``1 - eps`` rounds to
    exactly ``1.0`` in floating point, so a whole run of tiny lower levels
    collapses onto a single upper one and the halves stop corresponding.

    Folding to ``[0, 0.5]`` and mirroring afterwards sidesteps this: the lower
    half carries the grid, and the upper half is derived from it, so the
    interval widths are equal by construction.  ``0`` and ``0.5`` are always
    present because they are folded in explicitly.
    """
    F = np.concatenate([np.cumsum(np.asarray(dx_a, dtype=float)),
                        np.cumsum(np.asarray(dx_b, dtype=float)),
                        [0.0, 0.5, 1.0]])
    folded = np.minimum(F, 1.0 - F)
    return np.unique(np.clip(folded, 0.0, 0.5))


def w1_shift_dispersion(dx_a: Sequence[float], dx_b: Sequence[float],
                        ages: Sequence[float]) -> dict:
    """Split ``W1`` into a shift and a dispersion component.

    Write ``delta(p) = Q_A(p) - Q_B(p)``.  ``W1`` is the integral of
    ``|delta|``, and every quantile level ``p`` is paired with its mirror
    ``1 - p``.  Over such a pair the two distributions can differ in two
    distinct ways:

    *shift*
        both quantiles move the same way, ``delta(p)`` and ``delta(1-p)``
        share a sign.  The common part, ``min`` of the two, is a pure
        translation of the distribution: the whole age-at-death schedule sits
        later or earlier.
    *dispersion*
        the two quantiles move in opposite directions, so the gap between the
        lower and the upper tail widens or narrows.  This is compression or
        expansion of the distribution -- mortality becoming more or less
        concentrated in age.

    The two account for ``W1`` exactly: ``shift + dispersion == W1``.  Both are
    reported split by direction as well, so ``shift_pos`` is the part of the
    translation that moves A's deaths to older ages and ``disp_pos`` the part
    that spreads A's distribution wider than B's.
    """
    levels = _folded_levels(dx_a, dx_b)
    w_lo = np.diff(levels)
    # Each lower-half interval is paired with its exact mirror in the upper
    # half, which has the same width.  Evaluating at interval midpoints rather
    # than endpoints makes the result independent of whether the step function
    # is taken as left- or right-continuous.
    mid_lo = 0.5 * (levels[:-1] + levels[1:])
    mid_hi = 1.0 - mid_lo

    delta_lo = (quantiles_at(dx_a, ages, mid_lo)
                - quantiles_at(dx_b, ages, mid_lo))
    delta_hi = (quantiles_at(dx_a, ages, mid_hi)
                - quantiles_at(dx_b, ages, mid_hi))

    w1 = float(np.sum(w_lo * (np.abs(delta_lo) + np.abs(delta_hi))))

    shift_pos = 2.0 * float(np.sum(w_lo * np.maximum(0.0, np.minimum(delta_lo, delta_hi))))
    shift_neg = 2.0 * float(np.sum(w_lo * np.maximum(0.0, np.minimum(-delta_lo, -delta_hi))))
    disp_pos = float(np.sum(w_lo * np.maximum(0.0, delta_hi - delta_lo)))
    disp_neg = float(np.sum(w_lo * np.maximum(0.0, delta_lo - delta_hi)))

    shift = shift_pos + shift_neg
    dispersion = disp_pos + disp_neg
    return {
        "W1_quantile": w1,
        "shift": shift,
        "shift_pos": shift_pos,
        "shift_neg": shift_neg,
        "dispersion": dispersion,
        "disp_pos": disp_pos,
        "disp_neg": disp_neg,
        "shift_share": shift / w1 if w1 > 0 else np.nan,
        "dispersion_share": dispersion / w1 if w1 > 0 else np.nan,
        "W1_residual": w1 - shift - dispersion,
    }


def w2_squared_decomposition(dx_a: Sequence[float], dx_b: Sequence[float],
                             ages: Sequence[float],
                             n_levels: int = 1000) -> dict:
    """Split the squared 2-Wasserstein distance into location, size and shape.

    Following the ``waddR`` formulation, with
    ``d^2 = int_0^1 |Q_A(u) - Q_B(u)|^2 du``:

    .. math::

        d^2 = \\underbrace{(\\mu_A-\\mu_B)^2}_{\\text{location}}
            + \\underbrace{(\\sigma_A-\\sigma_B)^2}_{\\text{size}}
            + \\underbrace{2\\sigma_A\\sigma_B(1-\\rho)}_{\\text{shape}}

    where :math:`\\rho` is the Pearson correlation of the points of the
    quantile-quantile plot of the two distributions.  *Location* is the
    difference in mean age at death, *size* the difference in its standard
    deviation, and *shape* whatever is left once means and spreads are matched
    -- it is zero only if the two quantile functions are exactly linearly
    related, i.e. if one distribution is a shifted and rescaled copy of the
    other.

    Because the integrand is *squared*, this decomposition weights the tails far
    more heavily than the ``W1`` split above, and the two therefore tell
    different stories about the same pair of populations.

    The quantile functions are evaluated at ``n_levels`` equidistant levels
    ``(k - 0.5) / n_levels``, as ``waddR`` does with 1000 levels; the identity
    then holds exactly for the discretised moments.
    """
    k = np.arange(1, n_levels + 1)
    levels = (k - 0.5) / n_levels
    q_a = quantiles_at(dx_a, ages, levels)
    q_b = quantiles_at(dx_b, ages, levels)

    d2 = float(np.mean((q_a - q_b) ** 2))
    mu_a, mu_b = float(q_a.mean()), float(q_b.mean())
    sd_a, sd_b = float(q_a.std()), float(q_b.std())
    if sd_a > 0 and sd_b > 0:
        rho = float(np.corrcoef(q_a, q_b)[0, 1])
    else:
        rho = np.nan

    location = (mu_a - mu_b) ** 2
    size = (sd_a - sd_b) ** 2
    shape = 2.0 * sd_a * sd_b * (1.0 - rho) if np.isfinite(rho) else np.nan

    total = location + size + shape
    return {
        "W2_squared": d2,
        "W2": float(np.sqrt(d2)),
        "mean_A": mu_a,
        "mean_B": mu_b,
        "sd_A": sd_a,
        "sd_B": sd_b,
        "rho_qq": rho,
        "location": location,
        "size": size,
        "shape": shape,
        "location_share": location / d2 if d2 > 0 else np.nan,
        "size_share": size / d2 if d2 > 0 else np.nan,
        "shape_share": shape / d2 if d2 > 0 else np.nan,
        "W2_squared_residual": d2 - total,
    }


# --------------------------------------------------------------------------
# Building survivorship curves in bulk from a tidy frame
# --------------------------------------------------------------------------

def survivorship_matrix(
    df: pd.DataFrame,
    value_col: str = "qx",
    index_cols: Sequence[str] = ("Country", "Sex", "Year"),
    age_col: str = "Age",
    max_age: int | None = None,
):
    """Turn a tidy life-table frame into one survivorship curve per series.

    Returns ``(index, ages, lx)`` where ``index`` is a pandas ``MultiIndex``
    over ``index_cols``, ``ages`` is the shared age grid and ``lx`` is an
    ``(n_series, n_ages)`` array with ``l(0) = 1`` in every row.  Series that
    do not cover the full age grid are dropped.
    """
    if max_age is not None:
        df = df[df[age_col] <= max_age]
    wide = df.pivot_table(index=list(index_cols), columns=age_col, values=value_col)
    wide = wide.dropna(axis=0, how="any")
    ages = wide.columns.to_numpy()
    qx = wide.to_numpy(dtype=float)
    ones = np.ones((qx.shape[0], 1))
    lx = np.hstack([ones, np.cumprod(1.0 - qx, axis=1)[:, :-1]])
    return wide.index, ages, lx


def observed_survival_matrix(
    df: pd.DataFrame,
    value_col: str = "Deaths",
    index_cols: Sequence[str] = ("Country", "Sex", "Year"),
    age_col: str = "Age",
    max_age: int | None = None,
):
    """Same as :func:`survivorship_matrix` but from observed death counts.

    Each row becomes ``Gbar(x) = P(age at death >= x)`` of the real
    ``N(x) * m(x)`` age-at-death distribution.  Series whose deaths sum to zero
    are dropped.

    Read the caveats in :func:`survival_from_counts` before interpreting the
    ``Z(x)`` a comparison reports on these curves: ``Gbar`` is a complementary
    CDF, not a survivorship function, so there ``Z(x)`` is a monotone
    re-expression of the gap between two curves rather than a difference of
    cumulative hazards.  Its *sign changes* remain exactly the crossings that
    decide whether ``W1`` equals the gap in mean age at death, which is what the
    crossover analysis uses them for.
    """
    if max_age is not None:
        # Collapse the open-ended group: every death at max_age or above is
        # counted at max_age, so the grid ends at an open interval.
        df = df.copy()
        df[age_col] = df[age_col].clip(upper=max_age)
    wide = df.pivot_table(index=list(index_cols), columns=age_col,
                          values=value_col, aggfunc="sum")
    wide = wide.fillna(0.0)
    ages = wide.columns.to_numpy()
    counts = np.clip(wide.to_numpy(dtype=float), 0.0, None)
    totals = counts.sum(axis=1)
    keep = totals > 0
    counts, totals = counts[keep], totals[keep]
    f = counts / totals[:, None]
    zeros = np.zeros((f.shape[0], 1))
    G = 1.0 - np.hstack([zeros, np.cumsum(f, axis=1)[:, :-1]])
    return wide.index[keep], ages, G


# --------------------------------------------------------------------------
# The constant-birth (standardized) population
# --------------------------------------------------------------------------

def cal_survival_matrix(
    df: pd.DataFrame,
    years: Sequence[int],
    max_age: int = 100,
    index_cols: Sequence[str] = ("Country", "Sex"),
):
    """``S(x,t)``: survivors in the constant-birth population, by age and year.

    A person aged ``x`` in year ``t`` was born in ``t - x`` and passed age ``a``
    in year ``t - x + a``, so the proportion of that birth cohort still alive is
    the product of period survival probabilities along the Lexis diagonal,

    .. math::

        S(x,t) = \\prod_{a=0}^{x-1} p(a,\\;t-x+a)
               = \\exp\\left\\{-\\int_0^x \\mu(a,\\;t-x+a)\\,da\\right\\},

    with ``S(0,t) = 1``.  Integrating over age gives the cross-sectional average
    length of life, ``CAL(t) = sum_x S(x,t)`` \\citep{Brouard1986,Guillot2003},
    and ``S`` is the age structure of a population receiving a constant stream
    of births and closed to migration \\citep{Sauerberg2024}.

    ``S`` therefore plays exactly the role that ``l(x)`` plays in the period
    life table --- it is a genuine survival curve built from a cumulative hazard
    --- but the hazards it accumulates are *cohort* rather than period ones. It
    is driven only by mortality, past and present, and is unaffected by the
    fertility and migration history that shapes the observed age distribution.

    Computing ``S(x,t)`` up to age ``max_age`` requires an uninterrupted period
    series covering years ``t - max_age`` to ``t``; series that do not have it
    are dropped, which is why this framework is available for far fewer
    populations than the other two.

    **``S`` is not the survival function of ``S * m``.**  In the period life
    table the two coincide, because ``-dl/dx = l(x) m(x) = d(x)``; that is why a
    single curve carries both ``e_0`` and ``W1``.  Here it fails, because
    differentiating with respect to age also moves to the next birth cohort:

    .. math::

        -\\frac{\\partial S(x,t)}{\\partial x} = S(x,t)\\left[\\mu(x,t)
          - \\int_0^x \\frac{\\partial\\mu(a,\\,t-x+a)}{\\partial t}\\,da\\right],

    so the two agree only when mortality has no time trend -- in which case
    ``S`` collapses onto the period ``l(x)`` exactly and the framework
    degenerates to the life table.  Under falling mortality the gap is large:
    ``sum(S*m)`` is about 0.78 where ``sum(-dS/dx)`` is about 0.99.

    This does *not* prevent a Wasserstein distance.  ``S * m`` is a proper
    age-at-death distribution once normalised, so ``W1`` between two of them is
    well defined; see :func:`standardized_death_matrix`, which builds its
    complementary distribution function for exactly that purpose, and which
    pairs with the standardized mean age at death.  What is illegitimate is
    using ``S`` as the survival curve *of* ``S * m``.  ``S`` has its own pairing:
    ``sum(S_A - S_B) = CAL_A - CAL_B`` exactly, and ``min(P,N) = 0`` iff the
    curves never cross, so it answers the crossover question and pairs with CAL.

    A separate caveat applies to ``S`` alone: adjacent ages belong to adjacent
    birth cohorts, so ``S`` is not monotone by construction, and in small
    populations it is visibly not monotone in practice (single-year increases up
    to 0.03 in Iceland).  That leaves ``CAL`` and the crossover count untouched,
    both being defined directly on ``S``, but it is a second and independent
    reason not to read ``-dS/dx`` as a density.

    Returns ``(index, ages, S)`` in the same form as
    :func:`survivorship_matrix`, with ``Year`` appended to ``index_cols``.
    """
    index_cols = list(index_cols)
    ages = np.arange(max_age + 1)
    keys, rows = [], []

    for key, group in df.groupby(index_cols, sort=True):
        wide = group.pivot_table(index="Year", columns="Age", values="qx")
        wide = wide.reindex(columns=ages)
        if wide.isna().to_numpy().any():
            wide = wide.dropna(axis=0, how="any")
        available = {int(y): i for i, y in enumerate(wide.index)}
        px = 1.0 - wide.to_numpy(dtype=float)

        if not available:
            continue

        # Cumulative survival along each cohort's Lexis diagonal, carried as far
        # as the data reach.  S(x,t) only needs the diagonal up to age x, so a
        # cohort with a short prefix is still usable at young ages.
        cohort_survival: dict[int, np.ndarray] = {}
        for cohort in range(min(available) - max_age, max(available) + 1):
            diagonal = []
            for a in range(max_age):
                year = cohort + a
                if year not in available:
                    break
                diagonal.append(px[available[year], a])
            cohort_survival[cohort] = (
                np.concatenate(([1.0], np.cumprod(diagonal))) if diagonal
                else np.ones(1)
            )

        for year in years:
            curve = np.empty(max_age + 1)
            complete = True
            for x in ages:
                prefix = cohort_survival.get(year - x)
                if prefix is None or len(prefix) <= x:
                    complete = False
                    break
                curve[x] = prefix[x]
            if complete:
                keys.append(tuple(np.atleast_1d(key)) + (int(year),))
                rows.append(curve)

    if not rows:
        empty = pd.MultiIndex.from_tuples([], names=index_cols + ["Year"])
        return empty, ages, np.empty((0, len(ages)))

    index = pd.MultiIndex.from_tuples(keys, names=index_cols + ["Year"])
    return index, ages, np.vstack(rows)


def standardized_death_matrix(
    df: pd.DataFrame,
    cal_index: pd.MultiIndex,
    cal_curves: np.ndarray,
    ages: Sequence[int],
    rate_col: str = "mx",
):
    """Survival function of the standardized age-at-death distribution.

    The constant-birth population supplies the weighting function
    ``D_std(x,t) = S(x,t)\\,m(x,t)``, whose mean is the standardized mean age at
    death ``MAD_std`` \\citep{Sauerberg2024}.  This returns the complementary
    distribution function of that (normalised) distribution, so that
    ``W1 = sum |Gbar_A - Gbar_B|`` and the gap in ``MAD_std`` is the signed
    version --- the same geometry as the other two frameworks.

    Note that ``S`` is *not* the survival function of ``D_std``: as ``x`` grows,
    ``S(x,t)`` moves to an earlier birth cohort, so ``-\\partial S/\\partial x``
    is not ``S\\,m``.  The two objects answer different questions and both are
    reported.
    """
    ages = np.asarray(ages)
    rates = (df.pivot_table(index=["Country", "Sex", "Year"], columns="Age",
                            values=rate_col)
               .reindex(columns=ages))
    keep, curves = [], []
    for row, key in enumerate(cal_index):
        if key not in rates.index:
            continue
        mx = rates.loc[key].to_numpy(dtype=float)
        if np.isnan(mx).any():
            continue
        deaths = np.clip(cal_curves[row] * mx, 0.0, None)
        total = deaths.sum()
        if total <= 0:
            continue
        f = deaths / total
        keep.append(key)
        curves.append(1.0 - np.concatenate(([0.0], np.cumsum(f)[:-1])))

    if not curves:
        return pd.MultiIndex.from_tuples([], names=cal_index.names), ages, \
            np.empty((0, len(ages)))
    return (pd.MultiIndex.from_tuples(keep, names=cal_index.names), ages,
            np.vstack(curves))


# --------------------------------------------------------------------------
# Running many comparisons at once
# --------------------------------------------------------------------------

def pairs_within_group(
    index: pd.MultiIndex,
    group_levels: Sequence[str] = ("Sex", "Year"),
    vary_level: str = "Country",
) -> list[tuple[int, int]]:
    """All unordered pairs of rows of *index* that agree on ``group_levels``.

    Returns positions into the matrices produced by
    :func:`survivorship_matrix` / :func:`observed_survival_matrix`.
    """
    from collections import defaultdict
    from itertools import combinations

    names = list(index.names)
    group_pos = [names.index(level) for level in group_levels]
    vary_pos = names.index(vary_level)

    buckets: dict[tuple, list[tuple]] = defaultdict(list)
    for row, key in enumerate(index):
        buckets[tuple(key[p] for p in group_pos)].append((key[vary_pos], row))

    pairs: list[tuple[int, int]] = []
    for members in buckets.values():
        members.sort()
        pairs.extend((a[1], b[1]) for a, b in combinations(members, 2))
    return pairs


def run_pairs(
    index: pd.MultiIndex,
    ages: Sequence[int],
    curves: np.ndarray,
    pair_rows: Iterable[tuple[int, int]],
    start_ages: Sequence[int] = (0, 30),
    progress_every: int = 20000,
    terminal: Sequence[float] | None = None,
    **kwargs,
) -> pd.DataFrame:
    """Compare every pair of rows and collect the metrics into one frame.

    The A/B labels in the output already reflect the swap that
    :func:`compare_pair` applies so that A is the longer-lived population, so
    ``ex_diff`` is non-negative at the lowest starting age.

    ``terminal`` closes the open-ended last age group: the mean further years
    lived by its survivors, ``a``, so that ``L(omega+) = a * l(omega)``
    following Preston et al. (2001).  Pass a single number to use one value for
    every comparison, which is the recommended choice -- see
    :func:`age_weights` on why the value has to be common to both members of a
    pair.  An array aligned with ``index`` is also accepted, in which case each
    pair is compared with the average of its two values.
    """
    names = list(index.names)
    keys = list(index)
    scalar_terminal = None
    if terminal is not None and np.ndim(terminal) == 0:
        scalar_terminal = float(terminal)
        terminal = None
    elif terminal is not None:
        terminal = np.asarray(terminal, dtype=float)
    records = []
    for n, (ia, ib) in enumerate(pair_rows, start=1):
        shared = scalar_terminal
        if terminal is not None:
            shared = 0.5 * (terminal[ia] + terminal[ib])
            if not np.isfinite(shared):
                continue
        result = compare_pair(ages, curves[ia], curves[ib],
                              start_ages=start_ages, terminal=shared, **kwargs)
        if result is None:
            continue
        if shared is not None:
            result["terminal_a"] = float(shared)
        key_a, key_b = keys[ia], keys[ib]
        if result.pop("swapped"):
            key_a, key_b = key_b, key_a
        record = {f"{name}_A": value for name, value in zip(names, key_a)}
        record.update({f"{name}_B": value for name, value in zip(names, key_b)})
        record.update(result)
        records.append(record)
        if progress_every and n % progress_every == 0:
            print(f"    {n:,} pairs")
    return pd.DataFrame(records)


def tidy_pair_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse the A/B key columns that are equal by construction.

    A comparison of two countries in the same year and sex carries ``Year_A ==
    Year_B``; those pairs are folded back into a single ``Year`` column and
    moved to the front.
    """
    df = df.copy()
    keys: list[str] = []
    for col_a in [c for c in df.columns if c.endswith("_A")]:
        name = col_a[:-2]
        col_b = f"{name}_B"
        if col_b not in df.columns:
            continue
        if df[col_a].equals(df[col_b]):
            df[name] = df[col_a]
            df = df.drop(columns=[col_a, col_b])
            keys.append(name)
        else:
            keys.extend([col_a, col_b])
    return df[keys + [c for c in df.columns if c not in keys]]


# --------------------------------------------------------------------------
# Aggregation
# --------------------------------------------------------------------------

def crossover_summary(
    df: pd.DataFrame,
    suffix: str = "",
    group_cols: Sequence[str] | None = None,
    label: str | None = None,
) -> pd.DataFrame:
    """Summarise how often and where survivorship curves cross.

    ``df`` must contain the columns produced by :func:`compare_survival` with
    the given ``suffix``.  Returns one row per group with the share of
    comparisons showing at least one crossing, the share with more than one,
    the average number of crossings, where the first crossing sits, and how
    much the crossings actually cost in Wasserstein terms.
    """
    group_cols = list(group_cols or [])

    def _agg(g: pd.DataFrame) -> pd.Series:
        n_cross = g[f"n_crossings{suffix}"]
        first = g[f"first_crossing_age{suffix}"]
        return pd.Series(
            {
                "n_pairs": len(g),
                "pct_with_crossing": 100.0 * (n_cross > 0).mean(),
                "pct_multiple_crossings": 100.0 * (n_cross > 1).mean(),
                "mean_n_crossings": n_cross.mean(),
                "max_n_crossings": int(n_cross.max()) if len(g) else 0,
                "mean_n_crossings_when_crossing": (
                    n_cross[n_cross > 0].mean() if (n_cross > 0).any() else np.nan
                ),
                "median_first_crossing_age": first.median(),
                "p10_first_crossing_age": first.quantile(0.10),
                "p90_first_crossing_age": first.quantile(0.90),
                "mean_W1": g[f"W1{suffix}"].mean(),
                "mean_ex_diff": g[f"ex_diff{suffix}"].mean(),
                "mean_2min_PN": 2.0 * g[f"min_PN{suffix}"].mean(),
                "max_2min_PN": 2.0 * g[f"min_PN{suffix}"].max(),
                "mean_excess_share_pct": 100.0 * (
                    2.0 * g[f"min_PN{suffix}"] / g[f"W1{suffix}"].replace(0, np.nan)
                ).mean(),
                "max_abs_identity_residual": g[f"identity_residual{suffix}"].abs().max(),
            }
        )

    if group_cols:
        summary = df.groupby(group_cols, dropna=False).apply(
            _agg, include_groups=False
        ).reset_index()
    else:
        summary = _agg(df).to_frame().T

    summary.insert(0, "start_age", 0 if suffix == "" else int(suffix.lstrip("_")))
    if label is not None:
        summary.insert(0, "framework", label)
    return summary


# --------------------------------------------------------------------------
# Self-test
# --------------------------------------------------------------------------

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    ages = np.arange(111)

    # Two Gompertz-ish schedules whose hazards cross in mid-life.
    def gompertz_qx(a, b, bump=0.0, bump_age=None):
        mx = a * np.exp(b * ages)
        if bump_age is not None:
            mx = mx + bump * np.exp(-0.5 * ((ages - bump_age) / 6.0) ** 2)
        mx[-1] = max(mx[-1], 1.0)
        return np.clip(mx / (1 + 0.5 * mx), 0, 1)

    lx_a = lx_from_qx(gompertz_qx(2.5e-5, 0.095, bump=0.004, bump_age=25))
    lx_b = lx_from_qx(gompertz_qx(4.0e-5, 0.090))

    res = compare_pair(ages, lx_a, lx_b)
    assert res is not None
    print("swapped so that A is longer-lived:", res["swapped"])
    print("A dominates everywhere:", res["a_dominates"])
    print("crossings (all ages):   ", res["crossing_ages"] or "none")
    print("crossings (15+):        ", res["crossing_ages_30"] or "none")
    print(f"e0_A - e0_B = {res['ex_diff']:.4f}")
    print(f"W1          = {res['W1']:.4f}")
    print(f"2*min(P,N)  = {2 * res['min_PN']:.4f}")
    print(f"identity    = {res['W1_identity']:.4f}  "
          f"(residual {res['identity_residual']:.2e})")
    assert abs(res["identity_residual"]) < 1e-9, "W1 identity failed"
    assert abs(res["W1_identity"] - res["W1"]) < 1e-9, "ordering convention broken"
    # No crossover => W1 is exactly the life-expectancy gap.
    flat = compare_pair(ages, lx_b, lx_b * 0 + lx_b)
    assert flat is not None and flat["n_crossings"] == 0 and flat["W1"] == 0.0

    # Z(x) must be the difference of cumulative hazards.
    D = cumulative_hazard_difference(lx_a, lx_b)
    H_a, H_b = -np.log(lx_a), -np.log(lx_b)
    assert np.allclose(D, H_a - H_b, equal_nan=True)

    # ...and equal -ln(prod p_A / p_B).
    R = lx_a / lx_b
    assert np.allclose(D, -np.log(R))

    # Proportional hazards cannot produce a crossover.  With mu_A = theta*mu_B,
    # Z(x) = (theta-1)*H_B(x), which keeps the sign of theta-1 at every age, so
    # l_A = l_B^theta is ordered throughout and W1 = |e0 gap| exactly.
    hazard = 2.5e-5 * np.exp(0.095 * ages) + 0.004 * np.exp(-0.5 * ((ages - 25) / 6.0) ** 2)
    H_b = np.concatenate(([0.0], np.cumsum(hazard)[:-1]))
    l_b = np.exp(-H_b)
    for theta in (0.6, 0.9, 1.4, 2.0):
        l_a = np.exp(-theta * H_b)
        Z = cumulative_hazard_difference(l_a, l_b)
        assert not sign_change_ages(ages, Z), \
            f"proportional hazards produced a crossing at theta={theta}"
        assert np.allclose(Z[np.isfinite(Z)],
                           ((theta - 1) * H_b)[np.isfinite(Z)]), \
            f"Z != (theta-1) H_B at theta={theta}"
        assert np.allclose(l_a, l_b ** theta)
        prop = compare_pair(ages, l_a, l_b, start_ages=(0,))
        assert prop["min_PN"] < 1e-12 and np.isclose(prop["W1"], abs(prop["ex_diff"])), \
            f"W1 != |e0 gap| under proportional hazards at theta={theta}"
        # One advantage regime, and no reversal to speak of.
        assert np.isclose(prop["advantage_regimes"], 1.0), \
            f"Psi != 1 under proportional hazards at theta={theta}"
        assert prop["reversal_share"] < 1e-12

    # The advantage measures must price a crossing by what it commands, not by
    # the fact that it happened.  Take a dominated pair and bend the very last
    # age below the other curve: the crossing count jumps to 1, but Psi stays at
    # essentially 1 because the new regime is worth almost nothing.
    l_a = np.exp(-1.4 * H_b)
    graze = l_a.copy()
    graze[-1] = l_b[-1] * 1.05          # A overtakes B at the final age only
    bent = compare_pair(ages, graze, l_b, start_ages=(0,),
                        order_by_life_expectancy=False)
    assert bent["n_crossings"] == 1, "the constructed grazing crossing is missing"
    assert bent["advantage_regimes"] < 1.001, \
        f"a weightless crossing moved Psi to {bent['advantage_regimes']}"
    assert bent["minor_segment_share"] < 1e-4

    # Whereas a genuine reversal that splits the area evenly must reach Psi = 2.
    half = len(ages) // 2
    even = l_b.copy()
    even[:half] *= 0.97                  # B ahead early...
    even[half:] *= 1.0 + 0.97 * (1 - even[half:])  # ...A ahead late
    sym = compare_pair(ages, l_b, even, start_ages=(0,),
                       order_by_life_expectancy=False)
    if sym["n_crossings"] == 1:
        m = advantage_segments(ages, np.array(1.0) * (l_b - even),
                               [int(sym["first_crossing_age"])])
        assert np.isclose(advantage_regimes(m), sym["advantage_regimes"])
        balance = min(m) / max(m)
        assert np.isclose(sym["advantage_regimes"],
                          1.0 / ((m / m.sum()) ** 2).sum()), "Psi disagrees with its parts"
        assert sym["advantage_regimes"] > 1.0 + balance / 2, \
            "a balanced reversal should push Psi well above 1"

    # "Assume no mortality below age 30" is implemented by conditioning on
    # survival to 30.  The two constructions must agree on every quantity that
    # does not depend on which member of the pair is labelled A.
    START = 30
    cond = compare_pair(ages, lx_a, lx_b, start_ages=(START,))
    flat = lambda l: np.concatenate((np.ones(START), l[START:] / l[START]))
    zeroed = compare_pair(ages, flat(lx_a), flat(lx_b), start_ages=(0,))
    for a, b in [(f"W1_{START}", "W1"), (f"min_PN_{START}", "min_PN"),
                 (f"n_crossings_{START}", "n_crossings"),
                 (f"crossing_ages_{START}", "crossing_ages")]:
        assert cond[a] == zeroed[b] or np.isclose(cond[a], zeroed[b]), \
            f"conditioning and zero-mortality-below-{START} disagree on {b}"
    # |ex_diff| matches too.  The signed value need not: conditioning labels A by
    # e_0 while the flattened construction labels it by e_30, and the two rankings
    # can disagree.  ex itself is higher by exactly START in the flattened
    # version, since each flattened age contributes 1 to the sum; check that on
    # the order-invariant total.
    assert np.isclose(abs(cond[f"ex_diff_{START}"]), abs(zeroed["ex_diff"]))
    assert np.isclose((zeroed["ex_A"] + zeroed["ex_B"])
                      - (cond[f"ex_A_{START}"] + cond[f"ex_B_{START}"]),
                      2 * START)

    # The "grid" weight rule must be exact for point masses on the grid, which
    # is what the abridged cause-of-death data of the 2D analysis looks like.
    midpoints = np.array([0.5, 5.0, 20.0])
    f_a = np.array([0.2, 0.3, 0.5])
    f_b = np.array([0.5, 0.1, 0.4])
    to_l = lambda f: 1.0 - np.concatenate(([0.0], np.cumsum(f)[:-1]))
    grid = compare_survival(midpoints, to_l(f_a), to_l(f_b), weight_rule="grid")
    assert np.isclose(grid["ex_diff"], midpoints @ f_a - midpoints @ f_b)
    cdf_gap = np.cumsum(f_a) - np.cumsum(f_b)
    assert np.isclose(grid["W1"], np.sum(np.abs(cdf_gap[:-1]) * np.diff(midpoints)))
    assert abs(grid["identity_residual"]) < 1e-12

    # ---- decompositions --------------------------------------------------
    dx_a = dx_from_lx(lx_a)
    dx_b = dx_from_lx(lx_b)

    w1d = w1_shift_dispersion(dx_a, dx_b, ages)
    print(f"\nW1 = {w1d['W1_quantile']:.4f}"
          f"  shift {w1d['shift']:.4f} ({w1d['shift_share']:.1%})"
          f"  dispersion {w1d['dispersion']:.4f} ({w1d['dispersion_share']:.1%})")
    assert abs(w1d["W1_residual"]) < 1e-9, "shift + dispersion != W1"
    # The quantile integral must agree with the area between the l(x) curves.
    assert abs(w1d["W1_quantile"] - res["W1"]) < 1e-6, "two W1 routes disagree"

    w2d = w2_squared_decomposition(dx_a, dx_b, ages)
    print(f"W2^2 = {w2d['W2_squared']:.4f}"
          f"  location {w2d['location']:.4f} ({w2d['location_share']:.1%})"
          f"  size {w2d['size']:.4f} ({w2d['size_share']:.1%})"
          f"  shape {w2d['shape']:.4f} ({w2d['shape_share']:.1%})")
    assert abs(w2d["W2_squared_residual"]) < 1e-9, "location + size + shape != W2^2"

    # A pure translation must load entirely on shift / location.  The support is
    # kept well inside the age range so that nothing is truncated at either end,
    # which would stop it being a pure translation.
    base = np.zeros(len(ages))
    base[20:80] = np.exp(-0.5 * ((np.arange(20, 80) - 60) / 12.0) ** 2)
    base /= base.sum()
    moved = np.zeros_like(base)
    moved[25:85] = base[20:80]
    pure = w1_shift_dispersion(moved, base, ages)
    assert abs(pure["shift"] - 5.0) < 1e-9, f"shift was {pure['shift']}"
    assert pure["dispersion"] < 1e-9, "a pure shift leaked into dispersion"
    pure2 = w2_squared_decomposition(moved, base, ages)
    assert abs(pure2["location"] - 25.0) < 1e-6, "location should be 5^2"
    assert pure2["size"] < 1e-9 and abs(pure2["shape"]) < 1e-9, \
        "a pure shift leaked into size or shape"

    # A pure rescaling about a common mean must load on dispersion / size and
    # leave location at zero.  Both curves are centred mid-range and symmetric
    # over the whole grid, so neither mean is displaced by truncation.
    def centred(sd):
        f = np.exp(-0.5 * ((ages - 55.0) / sd) ** 2)
        return f / f.sum()

    narrow, wide = centred(6.0), centred(12.0)
    spread = w1_shift_dispersion(wide, narrow, ages)
    assert abs(spread["W1_residual"]) < 1e-9
    assert spread["dispersion"] > 20 * spread["shift"], \
        "widening should read as dispersion"
    spread2 = w2_squared_decomposition(wide, narrow, ages)
    assert spread2["location"] < 1e-6, "a pure rescaling leaked into location"
    assert abs(spread2["size"] - 36.0) < 0.1, "size should be (12 - 6)^2"

    print("all self-tests passed")

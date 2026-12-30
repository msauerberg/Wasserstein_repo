"""The Wasserstein distance as a sign-weighted life expectancy gap.

Implements Results 2 to 4 of the manuscript.  Nothing here touches the file
system or matplotlib.

Notation
--------
Survivorship ``l`` is given on an age grid ``ages[0..n-1]`` with quadrature
weights ``c`` (see :func:`lifetable.age_weights`), so that

    e_0 = sum_x c_x l_x,      W1 = sum_x c_x |l_A,x - l_B,x|.

The sign pattern of a pair is ``sigma_x = sgn(l_A,x - l_B,x)`` (``s`` in the paper,
where ``e_sigma`` is written ``e_0^s`` and ``e~`` is written ``e^s``).  Where the two
curves touch, as they always do at age 0, it takes the sign of the next age at
which they differ, so that touching is never mistaken for a crossing.  The
*sign-weighted life expectancy* is

    e_sigma = sum_x c_x sigma_x l_x,       so that   W1 = e_sigma(A) - e_sigma(B)

(Result 2).  Between two grid points survival is governed by the hazard
increment ``h_j = -ln(l_{j+1} / l_j)``, the discrete counterpart of
``int mu``.  Since ``l_x = exp(-sum_{j<x} h_j)``,

    d e_sigma / d h_j = - sum_{y > j} c_y sigma_y l_y ,

the discrete form of ``-d e_sigma / d ln mu(a) = d(a) e~(a)``: multiplying by
``h_j`` turns the derivative with respect to ``h_j`` into one with respect to
``ln h_j``, and ``h_j l_j`` plays the role of ``d(a)``.

Exact decomposition (Result 3)
------------------------------
The pair is connected by a path from B (``tau = 0``) to A (``tau = 1``) along
which every (cause-specific) hazard increment changes log-linearly,
``h(tau) = h_B (h_A / h_B)^tau``, and the age contributions are

    C^W_j = int_0^1  (d e_sigma / d h_j)(tau) * d h_j / d tau  d tau,

evaluated by Gauss-Legendre quadrature.  The sign pattern is that of the
endpoints throughout.  Because ``e_sigma`` is a smooth function of the hazards,
the contributions add up to ``W1`` exactly (up to quadrature error, reported as
a residual).  Replacing ``sigma`` by 1 gives the line-integral decomposition of
the life expectancy gap, ``C^e``; with A the longer-lived population the
difference ``C^W - C^e`` decomposes ``2 min(P, N)``.

Where a hazard increment is zero in one of the two populations (no deaths in a
small population), the log-linear path is undefined; that component moves
linearly instead.  Any path gives an exact decomposition; only the allocation of
interaction terms differs.

Life disparity (Result 4)
-------------------------
Life disparity and its signed counterpart are

    e_dagger       = sum_y c_y l_y H_y,
    e_dagger_sigma = sum_y c_y sigma_y l_y H_y,        H_y = sum_{j<y} h_j .

Averting every death once turns ``l`` into ``l (1 + H)`` (Vaupel and Yashin
1987), which lies above ``l`` at every age, so ``e_dagger`` is the Wasserstein
distance between the two age-at-death distributions.  If a small share ``eps`` of
all deaths is averted in both populations, ``W1`` changes by
``eps (e_dagger_sigma(A) - e_dagger_sigma(B))``.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

GL_NODES = 20

__all__ = [
    "GL_NODES",
    "hazard_from_lx",
    "lx_from_hazard",
    "sign_pattern",
    "signed_life_expectancy",
    "remaining_life_expectancy",
    "life_disparity",
    "avert_once",
    "decompose",
    "band_sums",
]


# --------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------

def _rev_cumsum(x: np.ndarray) -> np.ndarray:
    """``out[..., k] = sum_{y >= k} x[..., y]``."""
    return np.cumsum(x[..., ::-1], axis=-1)[..., ::-1]


def _tail_after(l: np.ndarray, c: np.ndarray, sigma: np.ndarray | float = 1.0
                ) -> np.ndarray:
    """``T_j = sum_{y > j} c_y sigma_y l_y`` for every interval ``j = 0..n-2``."""
    return _rev_cumsum(c * sigma * l)[..., 1:]


def hazard_from_lx(lx: np.ndarray) -> np.ndarray:
    """Hazard increments ``h_j = ln l_j - ln l_{j+1}``, one fewer than ages."""
    lx = np.clip(np.asarray(lx, dtype=float), 1e-300, None)
    return np.log(lx[..., :-1]) - np.log(lx[..., 1:])


def lx_from_hazard(h: np.ndarray) -> np.ndarray:
    """Survivorship with ``l_0 = 1`` from hazard increments."""
    h = np.asarray(h, dtype=float)
    zeros = np.zeros(h.shape[:-1] + (1,))
    return np.exp(-np.concatenate([zeros, np.cumsum(h, axis=-1)], axis=-1))


def sign_pattern(lx_a: np.ndarray, lx_b: np.ndarray) -> np.ndarray:
    """``sigma = sgn(l_A - l_B)`` in ``{-1, +1}``.

    Ages at which the curves touch take the sign of the next age at which they
    differ, and ``+1`` if there is none.
    """
    sign = np.sign(np.asarray(lx_a, dtype=float) - np.asarray(lx_b, dtype=float))
    n = sign.shape[-1]
    # Index of the next non-zero entry at or after each age.
    position = np.where(sign != 0, np.arange(n), n - 1)
    following = np.minimum.accumulate(position[..., ::-1], axis=-1)[..., ::-1]
    sigma = np.take_along_axis(sign, following, axis=-1)
    return np.where(sigma == 0, 1.0, sigma)


def signed_life_expectancy(lx: np.ndarray, c: np.ndarray,
                           sigma: np.ndarray) -> np.ndarray:
    """``e_sigma = sum_x c_x sigma_x l_x``."""
    return np.sum(c * sigma * lx, axis=-1)


def remaining_life_expectancy(lx: np.ndarray, ages: Sequence[float],
                              c: np.ndarray,
                              sigma: np.ndarray | float = 1.0) -> np.ndarray:
    """Remaining (sign-weighted) life expectancy at every grid age.

    ``e~_x = (w_x/2 sigma_x l_x + sum_{y > x} c_y sigma_y l_y) / l_x`` with
    ``w_x`` the width of the interval starting at ``x``: the trapezoid rule
    applied to the ages from ``x`` on.  With ``sigma = 1`` this is the ordinary
    ``e_x``, and at age 0 it reproduces ``e_0``.  Used for plotting only.
    """
    lx = np.asarray(lx, dtype=float)
    sigma = np.broadcast_to(np.asarray(sigma, dtype=float), lx.shape)
    widths = np.diff(np.asarray(ages, dtype=float))
    own = 0.5 * np.append(widths, widths[-1])
    tail = np.concatenate([_tail_after(lx, c, sigma),
                           np.zeros(lx.shape[:-1] + (1,))], axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (own * sigma * lx + tail) / lx


def life_disparity(lx: np.ndarray, c: np.ndarray,
                   sigma: np.ndarray | float = 1.0) -> np.ndarray:
    """``e_dagger``, or its signed counterpart if a sign pattern is given."""
    lx = np.asarray(lx, dtype=float)
    return np.sum(hazard_from_lx(lx) * _tail_after(lx, c, sigma), axis=-1)


def avert_once(lx: np.ndarray) -> np.ndarray:
    """Survivorship if every death is averted once, ``l (1 + H)``."""
    lx = np.asarray(lx, dtype=float)
    return lx * (1.0 - np.log(np.clip(lx, 1e-300, None)))


# --------------------------------------------------------------------------
# The exact decomposition (Result 3)
# --------------------------------------------------------------------------

def decompose(lx_a: np.ndarray, lx_b: np.ndarray, c: np.ndarray,
              h_a: np.ndarray | None = None, h_b: np.ndarray | None = None,
              nodes: int = GL_NODES) -> dict:
    """Decompose ``W1`` and the life expectancy gap by age (and cause).

    ``lx_a``, ``lx_b``: survivorship, shape ``(..., n)``; leading dimensions are
    pairs and are processed together.  ``h_a``, ``h_b``: optional
    cause-specific hazard increments of shape ``(..., K, n-1)`` whose sum over
    causes reproduces the survivorship; by default a single cause derived from
    ``lx``.

    Returns contributions ``CW`` (to ``W1``) and ``Ce`` (to ``e0_A - e0_B``), each
    of shape ``(..., K, n-1)``, where entry ``j`` refers to the interval from grid
    age ``j`` to ``j+1``; the totals ``W1`` and ``gap`` computed directly; and the
    residuals of the two decompositions.
    """
    lx_a = np.asarray(lx_a, dtype=float)
    lx_b = np.asarray(lx_b, dtype=float)
    c = np.asarray(c, dtype=float)
    if h_a is None:
        h_a = hazard_from_lx(lx_a)[..., None, :]
    if h_b is None:
        h_b = hazard_from_lx(lx_b)[..., None, :]
    h_a = np.asarray(h_a, dtype=float)
    h_b = np.asarray(h_b, dtype=float)

    sigma = sign_pattern(lx_a, lx_b)
    W1 = np.sum(c * np.abs(lx_a - lx_b), axis=-1)
    gap = np.sum(c * (lx_a - lx_b), axis=-1)

    positive = (h_a > 0) & (h_b > 0)
    eta = np.where(positive,
                   np.log(np.where(positive, h_a, 1.0) / np.where(positive, h_b, 1.0)),
                   0.0)
    step = h_a - h_b

    t, v = np.polynomial.legendre.leggauss(nodes)
    t, v = 0.5 * (t + 1.0), 0.5 * v

    CW = np.zeros_like(h_a)
    Ce = np.zeros_like(h_a)
    for tk, vk in zip(t, v):
        h_t = np.where(positive, h_b * np.exp(tk * eta), h_b + tk * step)
        dh = np.where(positive, h_t * eta, step)
        l_t = lx_from_hazard(h_t.sum(axis=-2))
        CW -= vk * _tail_after(l_t, c, sigma)[..., None, :] * dh
        Ce -= vk * _tail_after(l_t, c)[..., None, :] * dh

    return {
        "CW": CW,
        "Ce": Ce,
        "W1": W1,
        "gap": gap,
        "sigma": sigma,
        "W1_residual": CW.sum(axis=(-2, -1)) - W1,
        "gap_residual": Ce.sum(axis=(-2, -1)) - gap,
    }


# --------------------------------------------------------------------------
# Aggregation
# --------------------------------------------------------------------------

def band_sums(values: np.ndarray, interval_start: Sequence[float],
              bands: Sequence[tuple[float, float]]) -> np.ndarray:
    """Sum contributions over age bands ``[lo, hi)`` by interval start age.

    ``values`` has the intervals on its last axis; the result has one entry per
    band on its last axis.
    """
    start = np.asarray(interval_start, dtype=float)
    return np.stack([values[..., (start >= lo) & (start < hi)].sum(axis=-1)
                     for lo, hi in bands], axis=-1)


# --------------------------------------------------------------------------
# Self-test
# --------------------------------------------------------------------------

if __name__ == "__main__":
    import lifetable as lt

    ages = np.arange(111)
    c = lt.age_weights(ages, "lifetable")

    def schedule(a, b, infant, bump=0.0, bump_age=30):
        mu = a * np.exp(b * ages) + infant * np.exp(-2.0 * ages) + 2e-4
        mu = mu + bump * np.exp(-0.5 * ((ages - bump_age) / 8.0) ** 2)
        return np.exp(-np.concatenate(([0.0], np.cumsum(mu)[:-1])))

    # A pair that crosses: B has higher infant/young-adult mortality, lower
    # old-age mortality.
    l_a = schedule(5.0e-5, 0.095, 0.004)
    l_b = schedule(2.5e-5, 0.100, 0.020, bump=0.002)
    if (c * l_b).sum() > (c * l_a).sum():
        l_a, l_b = l_b, l_a
    ref = lt.compare_survival(ages, l_a, l_b, with_distances=False)

    # remaining_life_expectancy reproduces e_0 at age 0.
    assert np.isclose(remaining_life_expectancy(l_a, ages, c)[0], ref["ex_A"])

    # Result 2: W1 = e_sigma(A) - e_sigma(B).
    sigma = sign_pattern(l_a, l_b)
    e_sig = signed_life_expectancy(l_a, c, sigma) - signed_life_expectancy(l_b, c, sigma)
    assert np.isclose(e_sig, ref["W1"]), "Result 2 failed"

    # The sensitivity of e_sigma against finite differences.
    h = hazard_from_lx(l_a)
    analytic = -h * _tail_after(l_a, c, sigma)            # d e_sigma / d ln h_j
    numeric = np.empty_like(analytic)
    for j in range(len(h)):
        up, dn = h.copy(), h.copy()
        up[j] *= np.exp(1e-6)
        dn[j] *= np.exp(-1e-6)
        numeric[j] = (signed_life_expectancy(lx_from_hazard(up), c, sigma)
                      - signed_life_expectancy(lx_from_hazard(dn), c, sigma)) / 2e-6
    assert np.max(np.abs(analytic - numeric)) < 1e-6, "sensitivity failed"

    # Result 3: exact, and consistent with the identity of Result 1.
    dec = decompose(l_a, l_b, c)
    assert abs(dec["W1_residual"]) < 1e-9 and abs(dec["gap_residual"]) < 1e-9
    crossing = (dec["CW"] - dec["Ce"]).sum()
    assert np.isclose(crossing, 2 * ref["min_PN"]), "crossing term != 2 min(P,N)"
    print(f"W1 {ref['W1']:.4f}  gap {ref['ex_diff']:.4f}  2min(P,N) "
          f"{2 * ref['min_PN']:.4f}  residuals {dec['W1_residual']:.1e} "
          f"{dec['gap_residual']:.1e}")

    # The sign pattern does not turn the common start l(0) = 1 into a crossing.
    assert sign_pattern(l_b, l_a)[0] == sign_pattern(l_b, l_a)[1]
    assert np.array_equal(sign_pattern(l_a, l_b), -sign_pattern(l_b, l_a))

    # Contributions to W1 do not depend on which population is called A.
    rev = decompose(l_b, l_a, c)
    assert np.allclose(rev["CW"], dec["CW"]) and np.allclose(rev["Ce"], -dec["Ce"])

    # Result 4(a): life disparity is the distance to the distribution in which
    # every death is averted once.
    for l in (l_a, l_b):
        once = avert_once(l)
        assert np.all(np.diff(once) <= 1e-15) and np.all(once >= l)
        assert np.isclose(c @ np.abs(once - l), life_disparity(l, c))
    # Result 4(b): averting a small share of all deaths in both populations.
    # Central differences, because the effect is linear only for small shares.
    eps = 1e-5
    w1 = lambda e: c @ np.abs(l_a ** (1 - e) - l_b ** (1 - e))
    signed = life_disparity(l_a, c, sigma) - life_disparity(l_b, c, sigma)
    assert abs((w1(eps) - w1(-eps)) / (2 * eps) - signed) < 1e-4, "Result 4 failed"
    assert abs(life_disparity(l_a, c, sigma)) <= life_disparity(l_a, c)

    # No crossing: the two decompositions coincide.
    l_c = l_b ** 1.3
    dec_nc = decompose(l_b, l_c, c)
    assert np.allclose(dec_nc["CW"], dec_nc["Ce"]), "no-crossing case differs"

    # Cause-specific version: two causes summing to the all-cause hazard give
    # the same total, and zero hazards fall back to the linear path.
    share_a = np.linspace(0.2, 0.7, len(h))
    h_b = hazard_from_lx(l_b)
    share_b = np.linspace(0.4, 0.5, len(h_b))
    share_b[:5] = 0.0                                   # a cause absent in B
    dec_c = decompose(l_a, l_b, c,
                      np.stack([h * share_a, h * (1 - share_a)]),
                      np.stack([h_b * share_b, h_b * (1 - share_b)]))
    assert abs(dec_c["W1_residual"]) < 1e-8, "cause decomposition not exact"

    # Vectorised over pairs.
    batch = decompose(np.stack([l_a, l_b]), np.stack([l_b, l_c]), c)
    assert np.allclose(batch["CW"][0], dec["CW"]) and np.allclose(batch["CW"][1], dec_nc["CW"])

    print("all self-tests passed")

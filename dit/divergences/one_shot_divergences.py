"""
One-shot divergences, from binary hypothesis testing.

A randomized test between the hypotheses :math:`P` and :math:`Q` is a function
:math:`T : \\mathcal{X} \\to [0, 1]`, the probability of deciding for
:math:`P`. It errs under :math:`P` with probability :math:`1 - P(T)`, where
:math:`P(T) = \\sum_x p(x) T(x)`, and under :math:`Q` with probability
:math:`Q(T)`. The hypothesis-testing divergence :cite:`wang2012one` is minus the
logarithm of the smallest error under :math:`Q` once the error under :math:`P`
is at most :math:`\\epsilon`, and the hockey-stick divergence
:cite:`polyanskiy2010channel,sason2016f` is its Lagrangian dual. The smooth
max-divergence :cite:`datta2009min,tomamichel2016quantum` is the smallest
max-divergence from :math:`Q` of a subnormalized distribution near :math:`P`.
By the Neyman-Pearson lemma, all three are computed exactly by sorting the
likelihood ratio :math:`p / q`.
"""

import numpy as np

from ..exceptions import ditException
from ..utils import unitful
from .generalized_divergences import _union_pmfs

__all__ = (
    "hockey_stick_divergence",
    "hockey_stick_divergence_pmf",
    "hypothesis_testing_divergence",
    "hypothesis_testing_divergence_pmf",
    "smooth_max_divergence",
    "smooth_max_divergence_pmf",
)


def _validate_epsilon(epsilon):
    """The smoothing parameter is a probability."""
    if not 0 <= epsilon <= 1:
        msg = f"epsilon must lie in [0, 1], not {epsilon}"
        raise ditException(msg)


def _sorted_by_ratio(p, q):
    """
    The atoms of the support of ``p``, by decreasing likelihood ratio.

    Parameters
    ----------
    p : np.ndarray
        The first pmf.
    q : np.ndarray
        The second pmf, over the same outcomes as ``p``.

    Returns
    -------
    p, q : np.ndarray
        The masses of the atoms with ``p > 0``, sorted so that the ratios
        ``p / q`` decrease. Atoms with ``q = 0`` come first.
    ratios : np.ndarray
        The sorted ratios, infinite where ``q = 0``.
    """
    support = p > 0
    p, q = p[support], q[support]
    ratios = np.divide(p, q, out=np.full_like(p, np.inf), where=q > 0)
    order = np.argsort(-ratios, kind="stable")
    return p[order], q[order], ratios[order]


def _type_two_error(p, q, epsilon):
    """
    The smallest probability under ``q`` of deciding for ``p``, among tests that
    decide for ``p`` with probability at least ``1 - epsilon`` under ``p``.
    """
    p, q, _ = _sorted_by_ratio(p, q)
    if epsilon == 0:
        return q.sum()
    target = 1 - epsilon
    accepted = np.cumsum(p)
    # The Neyman-Pearson test accepts the atoms before ``k`` outright, and atom
    # ``k`` with the probability that brings the acceptance up to the target.
    k = min(int(np.searchsorted(accepted, target)), len(p) - 1)
    before = accepted[k - 1] if k else 0.0
    fraction = min(max((target - before) / p[k], 0.0), 1.0)
    return q[:k].sum() + fraction * q[k]


def hypothesis_testing_divergence_pmf(p, q, epsilon):
    """
    The hypothesis-testing divergence of ``p`` from ``q``.

    Parameters
    ----------
    p : array_like
        The first pmf.
    q : array_like
        The second pmf, over the same outcomes as ``p``.
    epsilon : float
        The largest allowed probability of deciding against ``p`` when ``p`` is
        true, in [0, 1].

    Returns
    -------
    dh : float
        The divergence in bits.

    Raises
    ------
    ditException
        If ``epsilon`` is not in [0, 1].
    """
    _validate_epsilon(epsilon)
    if epsilon == 1:
        return np.inf
    beta = _type_two_error(np.asarray(p, dtype=float), np.asarray(q, dtype=float), epsilon)
    if beta <= 0:
        return np.inf
    return max(0.0, float(-np.log2(beta)))


@unitful
def hypothesis_testing_divergence(dist1, dist2, epsilon, rvs=None):
    """
    The hypothesis-testing divergence of `dist1` from `dist2`.

    The smallest probability under :math:`Q` of deciding for :math:`P`, among
    tests that decide for :math:`P` with probability at least
    :math:`1 - \\epsilon` when :math:`P` is true, is

    .. math::

        \\beta_\\epsilon(P \\| Q) = \\min \\left\\{ Q(T) : 0 \\leq T \\leq 1,
            P(T) \\geq 1 - \\epsilon \\right\\},

    and the hypothesis-testing divergence :cite:`wang2012one` is

    .. math::

        D_H^\\epsilon(P \\| Q) = -\\log_2 \\beta_\\epsilon(P \\| Q).

    By the Neyman-Pearson lemma, an optimal test decides for :math:`P` on the
    outcomes with the largest likelihood ratios :math:`p(x) / q(x)` and
    randomizes on the last one it needs, so the divergence is exact.

    At :math:`\\epsilon = 0` it is the Rényi divergence of order 0. It obeys
    the data-processing inequality, and for :math:`\\epsilon \\in (0, 1)`
    :cite:`wang2012one`

    .. math::

        D_H^\\epsilon(P \\| Q) \\leq \\frac{D(P \\| Q) + h(\\epsilon)}{1 - \\epsilon}.

    By Stein's lemma, :math:`D_H^\\epsilon(P^{\\otimes n} \\| Q^{\\otimes n}) / n`
    tends to the Kullback-Leibler divergence :math:`D(P \\| Q)` for every
    :math:`\\epsilon \\in (0, 1)` :cite:`wang2012one`. Cover and Thomas
    :cite:`Cover2006` prove this for :math:`\\epsilon < 1/2` and deterministic
    tests.

    Parameters
    ----------
    dist1 : Distribution
        The first distribution, :math:`P`.
    dist2 : Distribution
        The second distribution, :math:`Q`.
    epsilon : float
        The largest allowed probability of deciding against :math:`P` when
        :math:`P` is true (the type-I error), in [0, 1].
    rvs : list, None
        The indexes of the random variables used to calculate the divergence.
        If None, then it is calculated over all random variables.

    Returns
    -------
    dh : float
        The hypothesis-testing divergence. It is infinite when a test can keep
        the type-I error at most `epsilon` without ever deciding for
        :math:`P` under :math:`Q`, as at ``epsilon=1``.

    Raises
    ------
    ditException
        Raised if `epsilon` is not in [0, 1], if either `dist1` or `dist2`
        doesn't have `rvs` or, if `rvs` is None, if `dist2` has an outcome
        length different than `dist1`.

    Notes
    -----
    Conventions differ. Polyanskiy, Poor and Verdú :cite:`polyanskiy2010channel`
    write :math:`\\beta_\\alpha` with :math:`\\alpha = 1 - \\epsilon` the
    probability of deciding for :math:`P` when it is true, and some authors
    normalize the divergence to :math:`-\\log_2 (\\beta_\\epsilon / (1 -
    \\epsilon))`, which adds :math:`\\log_2(1 - \\epsilon)` to the value here.
    """
    p, q = _union_pmfs(dist1, dist2, rvs)
    return hypothesis_testing_divergence_pmf(p, q, epsilon)


def hockey_stick_divergence_pmf(p, q, gamma):
    """
    The hockey-stick divergence of ``p`` from ``q``.

    Parameters
    ----------
    p : array_like
        The first pmf.
    q : array_like
        The second pmf, over the same outcomes as ``p``.
    gamma : float
        The weight on ``q``, a finite nonnegative number.

    Returns
    -------
    e : float
        The divergence, :math:`\\sum_x (p(x) - \\gamma q(x))_+`.

    Raises
    ------
    ditException
        If ``gamma`` is negative or not finite.
    """
    if not 0 <= gamma < np.inf:
        msg = f"gamma must be a finite nonnegative number, not {gamma}"
        raise ditException(msg)
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    return float(np.maximum(p - gamma * q, 0).sum())


def hockey_stick_divergence(dist1, dist2, gamma, rvs=None):
    """
    The hockey-stick divergence of `dist1` from `dist2`.

    .. math::

        E_\\gamma(P \\| Q) = \\sum_x \\left(p(x) - \\gamma q(x)\\right)_+
            = \\max_A \\left(P(A) - \\gamma Q(A)\\right),

    the maximum running over events :math:`A`
    :cite:`polyanskiy2010channel,sason2016f`. For :math:`\\gamma \\geq 1` it is
    the f-divergence of :math:`f(t) = (t - \\gamma)_+`; ``gamma=1`` gives the
    variational distance. Smaller weights are allowed, and satisfy
    :math:`E_\\gamma(P \\| Q) = 1 - \\gamma + \\gamma E_{1/\\gamma}(Q \\| P)`.

    It is the Lagrangian dual of the type-II error of
    :func:`hypothesis_testing_divergence`:

    .. math::

        \\beta_\\epsilon(P \\| Q) = \\max_{\\gamma > 0}
            \\frac{1 - \\epsilon - E_\\gamma(P \\| Q)}{\\gamma}.

    Parameters
    ----------
    dist1 : Distribution
        The first distribution, :math:`P`.
    dist2 : Distribution
        The second distribution, :math:`Q`.
    gamma : float
        The weight :math:`\\gamma` on :math:`Q`, a finite nonnegative number.
    rvs : list, None
        The indexes of the random variables used to calculate the divergence.
        If None, then it is calculated over all random variables.

    Returns
    -------
    e : float
        The hockey-stick divergence, in [0, 1].

    Raises
    ------
    ditException
        Raised if `gamma` is negative or not finite, if either `dist1` or
        `dist2` doesn't have `rvs` or, if `rvs` is None, if `dist2` has an
        outcome length different than `dist1`.

    Notes
    -----
    :func:`f_divergence` cannot compute it: it omits outcomes where `dist2`
    vanishes, which contribute their full mass under `dist1` here.
    """
    p, q = _union_pmfs(dist1, dist2, rvs)
    return hockey_stick_divergence_pmf(p, q, gamma)


def smooth_max_divergence_pmf(p, q, epsilon):
    """
    The smooth max-divergence of ``p`` from ``q``.

    Parameters
    ----------
    p : array_like
        The first pmf.
    q : array_like
        The second pmf, over the same outcomes as ``p``.
    epsilon : float
        The largest allowed purified distance from ``p``, in [0, 1].

    Returns
    -------
    dmax : float
        The divergence in bits.

    Raises
    ------
    ditException
        If ``epsilon`` is not in [0, 1].
    """
    _validate_epsilon(epsilon)
    p, q, ratios = _sorted_by_ratio(np.asarray(p, dtype=float), np.asarray(q, dtype=float))
    if epsilon == 0:
        return float(np.log2(ratios[0]))
    if epsilon == 1:
        return -np.inf
    # The smoothed distribution must vanish where q does, so the mass of p
    # there must lie within the smoothing.
    blocked = int(np.count_nonzero(q == 0))
    lost = p[:blocked].sum()
    if blocked == len(p) or lost > epsilon**2:
        return np.inf
    # For F the fidelity to p of a smoothed distribution of total mass 1,
    # Lagrange's identity writes 1 - F**2 as a sum of nonnegative terms. Over
    # the atoms that q can produce, by decreasing ratio, ``spread[i]`` is that
    # sum when the smoothed distribution is proportional to q on the atoms up
    # to i: the lost mass plus the q-weighted squared deviations of
    # x = sqrt(p / q) from their mean, accumulated by Welford's updates.
    w, x = q[blocked:], np.sqrt(ratios[blocked:])
    mass_q, head_b = np.cumsum(w), np.cumsum(w * x)
    mean = head_b / mass_q
    previous = np.concatenate((x[:1], mean[:-1]))
    spread = lost + np.cumsum(w * (x - previous) * (x - mean))
    if spread[-1] <= epsilon**2:
        # The mass constraint is slack: the smoothed distribution is c q.
        return float(np.log2((1 - epsilon**2) / head_b[-1] ** 2))
    # Otherwise the best smoothed distribution at the bound c is min(c q, t p),
    # of total mass 1: it caps the atoms with the largest ratios at c q.
    # ``deficits[i]`` is 1 - F**2 when the atoms up to i are capped and the cap
    # reaches the next atom; it grows with i.
    tail_p = np.cumsum(p[::-1])[::-1][blocked + 1 :]
    head_q, head_mean, head_spread = mass_q[:-1], mean[:-1], spread[:-1]
    deficits = head_spread + tail_p * head_q * (head_mean - x[1:]) ** 2 / (x[1:] ** 2 * head_q + tail_p)
    crossed = np.flatnonzero(deficits > epsilon**2)
    # Without a crossing, only rounding separates the last cap from the slack.
    i = crossed[0] if crossed.size else len(deficits) - 1
    # With the atoms up to i capped, the fidelity sqrt(c) B + sqrt((1 - c Q) a)
    # reaches sqrt(1 - epsilon**2) at the smaller root of a quadratic in
    # sqrt(c), whose discriminant is a Q (epsilon**2 - spread).
    a, mass, b = tail_p[i], head_q[i], head_b[i]
    excess = p[: blocked + i + 1].sum() - epsilon**2
    root_c = excess / (np.sqrt(1 - epsilon**2) * b + np.sqrt(max(a * mass * (epsilon**2 - head_spread[i]), 0.0)))
    return float(2 * np.log2(root_c))


@unitful
def smooth_max_divergence(dist1, dist2, epsilon, rvs=None):
    """
    The smooth max-divergence of `dist1` from `dist2`.

    The max-divergence :cite:`datta2009min` of a subnormalized distribution
    :math:`\\tilde{P}` from :math:`Q` is
    :math:`D_{\\max}(\\tilde{P} \\| Q) = \\log_2 \\min\\{c : \\tilde{p} \\leq c q\\}`.
    The smooth max-divergence minimizes it over the subnormalized
    distributions within purified distance :math:`\\epsilon` of :math:`P`
    :cite:`tomamichel2016quantum`:

    .. math::

        D_{\\max}^\\epsilon(P \\| Q) = \\min \\left\\{ D_{\\max}(\\tilde{P} \\| Q) :
            \\tilde{p} \\geq 0,\\ \\sum_x \\tilde{p}(x) \\leq 1,\\
            \\sum_x \\sqrt{\\tilde{p}(x) p(x)} \\geq \\sqrt{1 - \\epsilon^2} \\right\\},

    since the purified distance of :math:`\\tilde{P}` from a normalized
    :math:`P` is :math:`\\sqrt{1 - F^2}`, with the fidelity
    :math:`F = \\sum_x \\sqrt{\\tilde{p}(x) p(x)}`. For a fixed bound :math:`c`
    the best :math:`\\tilde{p}` is :math:`\\min(c q, t p)`, which caps the
    outcomes with the largest likelihood ratios, so the divergence is exact.

    At :math:`\\epsilon = 0` it is the Rényi divergence of order
    :math:`\\infty`. It decreases with :math:`\\epsilon` and can be negative:
    :math:`D_{\\max}^\\epsilon(P \\| P) = \\log_2(1 - \\epsilon^2)`. If
    :math:`E_\\gamma(P \\| Q) = 1 - \\sqrt{1 - \\epsilon^2}`, then
    :math:`D_{\\max}^\\epsilon(P \\| Q) \\leq \\log_2 \\gamma`, and for every
    order :math:`\\alpha > 1` :cite:`tomamichel2016quantum`

    .. math::

        D_{\\max}^\\epsilon(P \\| Q) \\leq D_\\alpha(P \\| Q)
            + \\frac{1}{\\alpha - 1} \\log_2 \\frac{1}{1 - \\sqrt{1 - \\epsilon^2}}.

    For i.i.d. pairs, :math:`D_{\\max}^\\epsilon(P^{\\otimes n} \\|
    Q^{\\otimes n}) / n` tends to the Kullback-Leibler divergence
    :math:`D(P \\| Q)` for every :math:`\\epsilon \\in (0, 1)`.

    Parameters
    ----------
    dist1 : Distribution
        The first distribution, :math:`P`.
    dist2 : Distribution
        The second distribution, :math:`Q`.
    epsilon : float
        The largest allowed purified distance from :math:`P`, in [0, 1].
    rvs : list, None
        The indexes of the random variables used to calculate the divergence.
        If None, then it is calculated over all random variables.

    Returns
    -------
    dmax : float
        The smooth max-divergence. It is infinite when even the nearest
        subnormalized distributions put mass where :math:`Q` has none, and
        :math:`-\\infty` at ``epsilon=1``, which allows the zero measure.

    Raises
    ------
    ditException
        Raised if `epsilon` is not in [0, 1], if either `dist1` or `dist2`
        doesn't have `rvs` or, if `rvs` is None, if `dist2` has an outcome
        length different than `dist1`.

    Notes
    -----
    Conventions differ. Datta :cite:`datta2009min` smooths over the
    subnormalized distributions with
    :math:`\\sum_x |\\tilde{p}(x) - p(x)| \\leq \\epsilon`; this follows
    Tomamichel :cite:`tomamichel2016quantum` in smoothing in purified
    distance.
    """
    p, q = _union_pmfs(dist1, dist2, rvs)
    return smooth_max_divergence_pmf(p, q, epsilon)

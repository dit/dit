"""
One-shot divergences, from binary hypothesis testing.

A randomized test between the hypotheses :math:`P` and :math:`Q` is a function
:math:`T : \\mathcal{X} \\to [0, 1]`, the probability of deciding for
:math:`P`. It errs under :math:`P` with probability :math:`1 - P(T)`, where
:math:`P(T) = \\sum_x p(x) T(x)`, and under :math:`Q` with probability
:math:`Q(T)`. The hypothesis-testing divergence :cite:`wang2012one` is minus the
logarithm of the smallest error under :math:`Q` once the error under :math:`P`
is at most :math:`\\epsilon`, and the hockey-stick divergence
:cite:`polyanskiy2010channel,sason2016f` is its Lagrangian dual. By the
Neyman-Pearson lemma, both are computed exactly by sorting the likelihood ratio
:math:`p / q`.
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

"""
Mixtures of product distributions, and bounds on nonnegative rank.

A distribution is a mixture of :math:`k` product distributions,
:math:`p(x) = \\sum_{j<k} \\pi_j \\prod_i p_j(x_i)`, exactly when its nonnegative
rank is at most :math:`k`: this is a nonnegative CP decomposition. Equivalently
the variables are conditionally independent given a hidden variable with
:math:`k` values. Finding the nonnegative rank is NP-hard; dit brackets it
between combinatorial lower bounds and expectation-maximization fits.
"""

from dataclasses import dataclass
from dataclasses import field as dataclass_field

import numpy as np

from ..algorithms.mixture_of_products import fit_mixture_of_products
from ..distribution import Distribution
from ..exceptions import ditException
from ..params import ditParams
from ..shannon import entropy
from ..utils.table import build_table
from ._system import _System
from .support import flattening_ranks, fooling_set_bound

__all__ = (
    "MixtureFactorization",
    "RankBounds",
    "mixture_factorization",
    "nonnegative_rank_bounds",
)


@dataclass
class MixtureFactorization:
    """
    A mixture of product distributions fit to a distribution.

    Attributes
    ----------
    kind : str
        ``'mixture'``.
    variables : tuple of str
        Names of the variables.
    weights : np.ndarray
        The mixture weights :math:`\\pi_j`.
    components : list of Distribution
        The product distributions, over the same outcomes as the target.
    defect : float
        :math:`D(P \\| \\hat P)` in bits, for the fitted mixture :math:`\\hat P`.
    tol : float
        The tolerance for exactness.
    """

    kind: str
    variables: tuple
    weights: np.ndarray
    components: list
    defect: float
    tol: float
    _model: Distribution = dataclass_field(repr=False)

    @property
    def exact(self):
        """Whether the mixture reproduces the distribution (defect within tolerance)."""
        return self.defect <= self.tol

    def __len__(self):
        return len(self.components)

    def reconstruct(self):
        """
        The fitted mixture.

        Returns
        -------
        model : Distribution
        """
        return self._model.copy()

    def to_string(self):
        """A table of the components' weights and entropies."""
        title = f"{len(self)} products, defect {self.defect:.3f} bits"
        table = build_table(["component", "weight", "H"], title=title)
        for j, (w, c) in enumerate(zip(self.weights, self.components, strict=True)):
            table.add_row([j, f"{w:.4f}", f"{entropy(c):.3f}"])
        return table.get_string()

    def __str__(self):
        return self.to_string()

    def __repr__(self):
        if ditParams["repr.print"]:
            return self.to_string()
        return f"<MixtureFactorization k={len(self)} defect={self.defect:.3g}>"


def mixture_factorization(dist, k, *, tol=1e-6, n_init=12, rng=0):
    """
    Fit a mixture of `k` product distributions by expectation-maximization.

    Parameters
    ----------
    dist : Distribution
        The distribution of interest.
    k : int
        The number of components.
    tol : float
        The tolerance, in bits, for exactness.
    n_init : int
        The number of random restarts.
    rng : np.random.Generator, int, None
        The source of randomness for the restarts.

    Returns
    -------
    fact : MixtureFactorization

    Examples
    --------
    ``giant_bit`` is a mixture of two point masses:

    >>> from dit.example_dists import giant_bit
    >>> fact = mixture_factorization(giant_bit(3, 2), 2)
    >>> fact.exact, sorted(round(float(w), 3) for w in fact.weights)
    (True, [0.5, 0.5])
    """
    if k < 1:
        msg = f"k must be at least 1, not {k}."
        raise ditException(msg)
    system = _System(dist)
    target = system.dist
    fit = fit_mixture_of_products(target, k, n_init=n_init, rng=rng)
    outcomes = [o if isinstance(o, tuple) else (o,) for o in fit["dist"].outcomes]
    model_probs = np.asarray(fit["dist"].pmf, dtype=float)
    data = {(o if isinstance(o, tuple) else (o,)): p for o, p in target.zipped()}
    p = np.array([data.get(o, 0.0) for o in outcomes])
    mask = p > 0
    defect = max(0.0, float(np.sum(p[mask] * np.log2(p[mask] / np.maximum(model_probs[mask], 1e-300)))))
    alphabets = [sorted({o[i] for o in outcomes}) for i in range(system.n)]
    index = [[alphabets[i].index(o[i]) for i in range(system.n)] for o in outcomes]

    def build(probs):
        out = Distribution([system.ctor(o) for o in outcomes], probs / probs.sum(), base="linear", validate=False)
        out.make_sparse()
        return out

    components = []
    for j in range(k):
        probs = np.array([np.prod([fit["conds"][i][j, c[i]] for i in range(system.n)]) for c in index])
        components.append(build(probs))
    model = build(model_probs)
    return MixtureFactorization("mixture", system.labels, np.asarray(fit["pi"]), components, defect, tol, model)


@dataclass(frozen=True)
class RankBounds:
    """
    Bounds on the nonnegative rank of a distribution.

    Attributes
    ----------
    lower : int
        The best lower bound: the larger of the fooling-set bound and the
        largest flattening rank.
    upper : int
        The best upper bound: the smaller of the support size and the fewest
        mixture components that an EM fit reproduced exactly.
    fooling : int
        The fooling-set bound.
    flattening : tuple of int
        The flattening ranks of the probability tensor.
    mixture : int or None
        The fewest components an exact EM fit was found with, if any within the
        search.
    """

    lower: int
    upper: int
    fooling: int
    flattening: tuple
    mixture: int | None

    @property
    def exact(self):
        """Whether the bounds meet, determining the nonnegative rank."""
        return self.lower == self.upper


def nonnegative_rank_bounds(dist, *, k_max=None, tol=1e-6, n_init=12, rng=0, exact_cap=64):
    """
    Lower and upper bounds on the nonnegative rank of a distribution.

    The nonnegative rank is the fewest product distributions of which the
    distribution is a mixture. It is at least every flattening rank and at least
    the size of any fooling set of the support, and at most the support size.
    Expectation-maximization fits with fewer components can lower the upper
    bound when they are exact.

    Parameters
    ----------
    dist : Distribution
        The distribution of interest.
    k_max : int, None
        The most components to try fitting, at most one fewer than the support
        size. Defaults to that.
    tol : float
        The tolerance, in bits, for an EM fit to count as exact.
    n_init : int
        Random restarts per EM fit.
    rng : np.random.Generator, int, None
        The source of randomness for the restarts.
    exact_cap : int
        Supports of at most this size get an exact fooling-set search.

    Returns
    -------
    bounds : RankBounds

    Examples
    --------
    Dyadic and triadic both need all eight points of their supports:

    >>> from dit.example_dists import dyadic, triadic
    >>> b = nonnegative_rank_bounds(dyadic)
    >>> b.lower, b.upper, b.exact
    (8, 8, True)
    >>> nonnegative_rank_bounds(triadic).lower
    8
    """
    system = _System(dist)
    fooling = fooling_set_bound(dist, exact_cap=exact_cap)
    flattening = flattening_ranks(dist, weighted=True)
    lower = max(fooling, *flattening)
    support = len(system.probs)
    upper, mixture = support, None
    stop = support - 1 if k_max is None else min(k_max, support - 1)
    for k in range(lower, stop + 1):
        if mixture_factorization(dist, k, tol=tol, n_init=n_init, rng=rng).exact:
            upper, mixture = k, k
            break
    return RankBounds(lower, upper, fooling, flattening, mixture)

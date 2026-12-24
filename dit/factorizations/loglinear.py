"""
Log-linear (hierarchical Gibbs) factorizations.

A hypergraph :math:`\\mathcal{E}` on the variables defines the family of
distributions :math:`p(x) \\propto \\prod_{e \\in \\mathcal{E}} \\phi_e(x_e)`
(and their limits, which may have zeros). The member closest to a distribution
:math:`P` in the sense of :math:`D(P \\| \\cdot)` is the maximum entropy
distribution with the same marginals on every edge, computed by iterative
proportional fitting. Unlike a sub-variable factorization, the factors here are
not independent sources: they are interactions.

Dyadic is exactly pairwise. Triadic is not: its pairwise model loses one bit,
its third-order connected information, and it needs the three-way edge.
"""

from dataclasses import dataclass
from dataclasses import field as dataclass_field
from itertools import combinations

from ..algorithms.distribution_optimizers import maxent_dist
from ..distribution import Distribution
from ..divergences import kullback_leibler_divergence
from ..exceptions import ditException
from ..params import ditParams
from ..utils.table import build_table
from ._system import _System

__all__ = (
    "LogLinearFactorization",
    "loglinear_factorization",
    "minimal_hypergraph",
)


@dataclass
class LogLinearFactorization:
    """
    A log-linear factorization: the I-projection onto a hierarchical model.

    Attributes
    ----------
    kind : str
        ``'loglinear'``.
    variables : tuple of str
        Names of the variables.
    edges : list of tuple of int
        The maximal hyperedges of the model.
    defect : float
        :math:`D(P \\| \\hat P)` in bits, where :math:`\\hat P` is the maximum
        entropy distribution with the marginals of :math:`P` on every edge.
    tol : float
        The tolerance for exactness.
    """

    kind: str
    variables: tuple
    edges: list
    defect: float
    tol: float
    _model: Distribution = dataclass_field(repr=False)

    @property
    def exact(self):
        """Whether the model reproduces the distribution (defect within tolerance)."""
        return self.defect <= self.tol

    def hypergraph(self):
        """The maximal hyperedges, as tuples of variable indices."""
        return list(self.edges)

    def reconstruct(self):
        """
        The maximum entropy distribution with the edge marginals.

        Returns
        -------
        model : Distribution
        """
        return self._model.copy()

    def to_string(self):
        """A table of the hyperedges."""
        table = build_table(["edge", "variables"], title=f"log-linear: {self.defect:.3f} bits")
        for i, e in enumerate(self.edges):
            table.add_row([i, ",".join(self.variables[v] for v in e)])
        return table.get_string()

    def __str__(self):
        return self.to_string()

    def __repr__(self):
        if ditParams["repr.print"]:
            return self.to_string()
        return f"<LogLinearFactorization edges={self.edges} defect={self.defect:.3g}>"


def _maximal(edges):
    """The inclusion-maximal edges, sorted, as tuples."""
    sets = sorted({tuple(sorted(set(e))) for e in edges}, key=lambda e: (len(e), e))
    keep = [e for e in sets if not any(set(e) < set(f) for f in sets)]
    return sorted(keep, key=lambda e: (len(e), e))


def loglinear_factorization(dist, hyperedges, *, tol=1e-6):
    """
    The best approximation of a distribution by a hierarchical log-linear model.

    Parameters
    ----------
    dist : Distribution
        The distribution of interest.
    hyperedges : iterable of iterables of int
        The hyperedges, as variable indices. Variables in no edge are modeled
        as independent of everything else.
    tol : float
        The tolerance, in bits, for exactness. Iterative proportional fitting
        converges only linearly in some cases, so this is looser than the
        tolerance of the exact searches.

    Returns
    -------
    fact : LogLinearFactorization

    Examples
    --------
    >>> from dit.example_dists import dyadic, triadic
    >>> pairs = [(0, 1), (0, 2), (1, 2)]
    >>> round(loglinear_factorization(dyadic, pairs).defect, 6)
    0.0
    >>> round(loglinear_factorization(triadic, pairs).defect, 6)
    1.0
    """
    system = _System(dist)
    edges = [tuple(sorted(e)) for e in hyperedges]
    for e in edges:
        if any(not 0 <= v < system.n for v in e) or len(set(e)) != len(e) or not e:
            msg = f"Bad hyperedge {e!r} for {system.n} variables."
            raise ditException(msg)
    covered = {v for e in edges for v in e}
    edges = _maximal([*edges, *((v,) for v in range(system.n) if v not in covered)])
    target = system.dist
    model = maxent_dist(target, [list(e) for e in edges])
    defect = max(0.0, float(kullback_leibler_divergence(target, model)))
    return LogLinearFactorization("loglinear", system.labels, edges, defect, tol, model)


def minimal_hypergraph(dist, *, tol=1e-6):
    """
    A smallest hierarchical model that reproduces the distribution.

    The search first finds the least order :math:`k` such that the model with
    every :math:`k`-subset as an edge is exact, then greedily replaces
    :math:`k`-edges by their :math:`(k-1)`-subsets while the model stays exact.
    The result is minimal (no single edge can be lowered) but not necessarily
    minimum.

    Parameters
    ----------
    dist : Distribution
        The distribution of interest.
    tol : float
        The tolerance, in bits, for exactness.

    Returns
    -------
    fact : LogLinearFactorization

    Examples
    --------
    >>> from dit.example_dists import dyadic, triadic
    >>> minimal_hypergraph(dyadic).hypergraph()
    [(0, 1), (0, 2), (1, 2)]
    >>> minimal_hypergraph(triadic).hypergraph()
    [(0, 1, 2)]
    """
    system = _System(dist)
    n = system.n
    # the model with the single edge of all variables is always exact
    models = (loglinear_factorization(dist, combinations(range(n), k), tol=tol) for k in range(1, n))
    current = next((m for m in models if m.exact), None) or loglinear_factorization(dist, [range(n)], tol=tol)
    edges = list(current.edges)
    changed = True
    while changed:
        changed = False
        for e in sorted(edges, key=lambda e: (-len(e), e)):
            if len(e) == 1:
                continue
            trial = [f for f in edges if f != e] + list(combinations(e, len(e) - 1))
            candidate = loglinear_factorization(dist, trial, tol=tol)
            if candidate.exact:
                edges, current, changed = list(candidate.edges), candidate, True
                break
    return current

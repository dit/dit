"""
Latent networks of independent sources.

A *network* places independent hidden sources on sets of variables. Each
source :math:`S_j` takes :math:`d_j` values (its bond dimension) and feeds the
variables in its set; each variable is a noisy function of the sources that
feed it:

.. math::

   p(x) = \\sum_s \\prod_j \\pi_j(s_j) \\prod_i p_i(x_i \\mid s_{\\partial i})

A single source on every variable is a mixture of products (a nonnegative CP
decomposition). Sources on the three pairs of three variables form the
*triangle* network. A sub-variable factorization is the special case in which
every variable is a deterministic function of its sources.

:func:`network_factorization` fits such a model by expectation-maximization,
so it can only show compatibility (an exact fit). :func:`network_obstructions`
shows incompatibility exactly: a common part of a set of variables (in the
Gács–Körner sense) can come only from sources that feed all of them, so its
entropy is at most the total capacity of those sources. Triadic has a one-bit
common part but no source feeds all three variables of a triangle, so it is not
a triangle network; dyadic is.
"""

from dataclasses import dataclass
from dataclasses import field as dataclass_field
from itertools import combinations, product
from math import log2

import numpy as np

from ..distribution import Distribution
from ..exceptions import ditException
from ..multivariate import gk_common_information
from ..params import ditParams
from ..utils.table import build_table
from ._system import _System

__all__ = (
    "NetworkFactorization",
    "network_factorization",
    "network_obstructions",
)


@dataclass
class NetworkFactorization:
    """
    A latent network of independent sources fit to a distribution.

    Attributes
    ----------
    kind : str
        ``'network'``.
    variables : tuple of str
        Names of the variables.
    sources : list of tuple of int
        The variables each source feeds.
    bond_dims : tuple of int
        The number of values of each source.
    source_dists : list of np.ndarray
        The distribution of each source.
    conditionals : list of np.ndarray
        For each variable, the array :math:`p_i(x_i \\mid s_{\\partial i})`
        with one axis per feeding source (in source order) and a last axis
        over the variable's symbols.
    defect : float
        :math:`D(P \\| \\hat P)` in bits, for the fitted network :math:`\\hat P`.
    tol : float
        The tolerance for exactness.
    """

    kind: str
    variables: tuple
    sources: list
    bond_dims: tuple
    source_dists: list
    conditionals: list
    defect: float
    tol: float
    _model: Distribution = dataclass_field(repr=False)

    @property
    def exact(self):
        """Whether the network reproduces the distribution (defect within tolerance)."""
        return self.defect <= self.tol

    def hypergraph(self):
        """The variables each source feeds."""
        return list(self.sources)

    def reconstruct(self):
        """
        The fitted network's distribution.

        Returns
        -------
        model : Distribution
        """
        return self._model.copy()

    def to_string(self):
        """A table of the sources."""
        table = build_table(["source", "variables", "dim", "H"], title=f"network: {self.defect:.3f} bits")
        for j, (e, d, pi) in enumerate(zip(self.sources, self.bond_dims, self.source_dists, strict=True)):
            h = float(-np.sum(pi[pi > 0] * np.log2(pi[pi > 0])))
            table.add_row([j, ",".join(self.variables[v] for v in e), d, f"{h:.3f}"])
        return table.get_string()

    def __str__(self):
        return self.to_string()

    def __repr__(self):
        if ditParams["repr.print"]:
            return self.to_string()
        return f"<NetworkFactorization sources={self.sources} defect={self.defect:.3g}>"


def _parse(system, sources, bond_dims):
    sources = [tuple(sorted(set(e))) for e in sources]
    for e in sources:
        if not e or any(not 0 <= v < system.n for v in e):
            msg = f"Bad source {e!r} for {system.n} variables."
            raise ditException(msg)
    dims = [bond_dims] * len(sources) if isinstance(bond_dims, int) else list(bond_dims)
    if len(dims) != len(sources) or any(d < 1 for d in dims):
        msg = "Need one positive bond dimension per source."
        raise ditException(msg)
    return sources, tuple(int(d) for d in dims)


def _em(pmf, X, sizes, sources, dims, parents, maxiter, tol, rng):
    """One EM run on the dense table. Returns (loglik, model pmf, source dists, conditionals)."""
    states = np.array(list(product(*(range(d) for d in dims))), dtype=np.int64).reshape(-1, len(dims))
    pis = [rng.dirichlet(np.ones(d)) for d in dims]
    conds = [rng.dirichlet(np.ones(sizes[i]), size=tuple(dims[j] for j in parents[i])) for i in range(len(sizes))]
    prev = ll = -np.inf
    model = np.full(len(X), 1.0 / len(X))
    for _ in range(maxiter):
        # joint[s, x] = prod_j pi_j(s_j) prod_i p_i(x_i | s_parents)
        log_joint = np.zeros((len(states), len(X)))
        for j, pi in enumerate(pis):
            log_joint += np.log(pi[states[:, j]] + 1e-300)[:, None]
        for i, cond in enumerate(conds):
            index = tuple(states[:, j] for j in parents[i])
            log_joint += np.log(cond[index][..., X[:, i]] + 1e-300)
        top = log_joint.max(axis=0)
        joint = np.exp(log_joint - top)
        model = joint.sum(axis=0) * np.exp(top)
        post = joint / joint.sum(axis=0)
        weights = post * pmf[None, :]
        ll = float(np.sum(pmf[pmf > 0] * np.log(model[pmf > 0] + 1e-300)))
        for j, d in enumerate(dims):
            pis[j] = np.array([weights[states[:, j] == a].sum() for a in range(d)])
            pis[j] /= pis[j].sum()
        for i in range(len(sizes)):
            counts = np.full(conds[i].shape, 1e-300)
            for k, s in enumerate(states):
                key = tuple(s[j] for j in parents[i])
                np.add.at(counts[key], X[:, i], weights[k])
            conds[i] = counts / counts.sum(axis=-1, keepdims=True)
        if ll - prev < tol:
            break
        prev = ll
    return ll, model / model.sum(), pis, conds


def network_factorization(dist, sources, bond_dims=2, *, tol=1e-6, n_init=10, maxiter=500, rng=0):
    """
    Fit a network of independent latent sources by expectation-maximization.

    Parameters
    ----------
    dist : Distribution
        The distribution of interest.
    sources : iterable of iterables of int
        The variables fed by each source.
    bond_dims : int or iterable of int
        The number of values of each source.
    tol : float
        The tolerance, in bits, for exactness.
    n_init : int
        The number of random restarts.
    maxiter : int
        The most EM iterations per restart.
    rng : np.random.Generator, int, None
        The source of randomness for the restarts.

    Returns
    -------
    fact : NetworkFactorization

    Raises
    ------
    ditException
        If a source is empty or names a missing variable, or the bond
        dimensions do not match the sources.

    Examples
    --------
    Dyadic is a triangle network of three uniform bits:

    >>> from dit.example_dists import dyadic
    >>> network_factorization(dyadic, [(0, 1), (0, 2), (1, 2)], 2).exact
    True
    """
    system = _System(dist)
    sources, dims = _parse(system, sources, bond_dims)
    parents = [tuple(j for j, e in enumerate(sources) if i in e) for i in range(system.n)]
    X = np.array(list(product(*(range(d) for d in system.sizes))), dtype=np.int64)
    pmf_map = {tuple(int(s) for s in r): p for r, p in zip(system.symbols, system.probs, strict=True)}
    pmf = np.array([pmf_map.get(tuple(int(s) for s in x), 0.0) for x in X])
    rng = np.random.default_rng(rng)
    runs = [
        _em(pmf, X, system.sizes, sources, dims, parents, maxiter, 1e-12, np.random.default_rng(rng.integers(2**31)))
        for _ in range(max(1, n_init))
    ]
    _, model, pis, conds = max(runs, key=lambda run: run[0])
    mask = pmf > 0
    defect = max(0.0, float(np.sum(pmf[mask] * np.log2(pmf[mask] / np.maximum(model[mask], 1e-300)))))
    outcomes = [system.ctor(tuple(system.alphabets[i][x[i]] for i in range(system.n))) for x in X]
    out = Distribution(outcomes, model, base="linear", validate=False)
    return NetworkFactorization("network", system.labels, sources, dims, pis, conds, defect, tol, out)


def network_obstructions(dist, sources, bond_dims=None, *, tol=1e-9):
    """
    Sets of variables whose common part no network with these sources can produce.

    In a network of independent sources, any function shared by a set of
    variables :math:`A` (a common part :math:`f(X_a) = g(X_b)` for all
    :math:`a, b \\in A`) is a function of the sources that feed every variable
    of :math:`A`. So the Gács–Körner common information :math:`K[A]` is at most
    :math:`\\sum_j \\log_2 d_j` over those sources, and is zero if there are
    none. A set that violates this is a certificate that the distribution is
    not a network with these sources and bond dimensions.

    Parameters
    ----------
    dist : Distribution
        The distribution of interest.
    sources : iterable of iterables of int
        The variables fed by each source.
    bond_dims : int, iterable of int, None
        The number of values of each source. If None, only sets fed by no
        common source are checked.
    tol : float
        The tolerance, in bits.

    Returns
    -------
    obstructions : list of tuple
        ``(variables, common information, capacity)`` for each violating set of
        two or more variables. Empty if no obstruction is found, which does not
        prove that a network exists.

    Examples
    --------
    >>> from dit.example_dists import dyadic, triadic
    >>> triangle = [(0, 1), (0, 2), (1, 2)]
    >>> network_obstructions(dyadic, triangle)
    []
    >>> network_obstructions(triadic, triangle)
    [((0, 1, 2), 1.0, 0.0)]
    """
    system = _System(dist)
    if bond_dims is None:
        sources, dims = _parse(system, sources, 1)
        capacity_of = None
    else:
        sources, dims = _parse(system, sources, bond_dims)
        capacity_of = dims
    out = []
    for k in range(2, system.n + 1):
        for subset in combinations(range(system.n), k):
            common = [j for j, e in enumerate(sources) if set(subset) <= set(e)]
            if capacity_of is None and common:
                continue
            capacity = float(sum(log2(dims[j]) for j in common))
            K = float(gk_common_information(system.dist, [[v] for v in subset]))
            if capacity + tol < K:
                out.append((subset, K, capacity))
    return out

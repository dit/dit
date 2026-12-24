"""
The common result type of the factorization searches.
"""

from dataclasses import dataclass, field
from itertools import product

import numpy as np

from ..distribution import Distribution
from ..params import ditParams
from ..utils.table import build_table

__all__ = (
    "Factor",
    "Factorization",
)


def _letters(j):
    """Name the ``j``-th micro-variable of a variable: a, b, ..., z, aa, ..."""
    name = ""
    j += 1
    while j > 0:
        j, r = divmod(j - 1, 26)
        name = chr(ord("a") + r) + name
    return name


@dataclass(frozen=True)
class Factor:
    """
    One factor of a factorization.

    Attributes
    ----------
    variables : tuple of int
        The original variables the factor touches.
    micro : tuple of tuple
        The micro-variables in the factor, as ``(variable, j)`` pairs: the
        ``j``-th micro-variable of ``variable``.
    labels : tuple of str
        Printable names of the micro-variables, such as ``'0.a'``.
    dist : Distribution
        The joint distribution of the factor's micro-variables.
    type : str
        One of ``'local'``, ``'wire'``, ``'copy'``, ``'parity'`` and
        ``'generic'``; see :mod:`dit.factorizations.classify`.
    entropy : float
        The entropy of the factor, in bits.
    """

    variables: tuple
    micro: tuple
    labels: tuple
    dist: Distribution = field(repr=False, compare=False)
    type: str
    entropy: float


@dataclass
class Factorization:
    """
    A factorization of a distribution into independent factors.

    Each original variable is identified, through a bijection called its
    *encoding*, with a tuple of micro-variables. The micro-variables are
    grouped into factors, and the factorization models the distribution as
    the product of the factors' marginals.

    Attributes
    ----------
    kind : str
        The family of factorization, such as ``'subvariable'``.
    variables : tuple of str
        Names of the original variables.
    encodings : dict
        Maps each variable index to ``{symbol: tuple of micro values}``.
    factors : list of Factor
        The factors.
    defect : float
        The Kullback-Leibler divergence, in bits, from the distribution to the
        product of the factors' marginals. For a sub-variable factorization this
        is the total correlation among the factors.
    tol : float
        The tolerance used by the search.
    status : str
        How the factorization was found, for example ``'certified finest'``
        when an exhaustive search proved that no finer exact factorization
        exists in any coordinate system.
    """

    kind: str
    variables: tuple
    encodings: dict
    factors: list
    defect: float
    tol: float
    status: str
    _dist: Distribution = field(repr=False)

    @property
    def exact(self):
        """Whether the factorization reproduces the distribution (defect within tolerance)."""
        return self.defect <= self.tol * max(1, len(self.factors))

    def __len__(self):
        return len(self.factors)

    def hypergraph(self):
        """
        The hypergraph of the factorization.

        Returns
        -------
        edges : list of tuple of int
            The variables touched by each factor.
        """
        return [f.variables for f in self.factors]

    def types(self):
        """
        The factor types, in order.

        Returns
        -------
        types : list of str
            The type of each factor.
        """
        return [f.type for f in self.factors]

    def hypergraph_weights(self):
        """
        The factorization as a weighted hypergraph of unit tensors.

        A wire or copy factor whose parts take ``d`` values is, as a support
        tensor, the unit (GHZ) tensor of dimension ``d`` on its variables. So is
        a parity factor given by a group sum, after a Fourier transform on each
        part over the complex numbers (but not over fields whose characteristic
        divides ``d``). Its weight is :math:`\\log_2 d`. The support tensor of
        the distribution is then the weighted hypergraph tensor with these
        weights, up to local factors, which do not affect tensor ranks.

        Returns
        -------
        weights : dict or None
            Maps each tuple of variables to the total weight of the wire, copy
            and parity factors on it. None if a factor on two or more variables
            is generic.

        Examples
        --------
        Dyadic is the triangle with unit weights (the support of
        :math:`2 \\times 2` matrix multiplication); triadic is a doubled
        three-way edge:

        >>> from dit.example_dists import dyadic, triadic
        >>> from dit.factorizations import subvariable_factorization
        >>> subvariable_factorization(dyadic).hypergraph_weights()
        {(0, 1): 1.0, (0, 2): 1.0, (1, 2): 1.0}
        >>> subvariable_factorization(triadic).hypergraph_weights()
        {(0, 1, 2): 2.0}
        """
        weights = {}
        for f in self.factors:
            if len(f.variables) < 2:
                continue
            if f.type not in ("wire", "copy", "parity"):
                return None
            v = f.variables[0]
            idx = [j for (u, j) in f.micro if u == v]
            d = len({tuple(code[j] for j in idx) for code in self.encodings[v].values()})
            weights[f.variables] = weights.get(f.variables, 0.0) + float(np.log2(d))
        return weights

    def micro_labels(self):
        """
        The labels of all micro-variables, variable by variable.

        Returns
        -------
        labels : list of str
            One label per micro-variable.
        """
        return [
            f"{self.variables[v]}.{_letters(j)}" for v in range(len(self.variables)) for j in range(self._n_micro(v))
        ]

    def _n_micro(self, var):
        codes = self.encodings[var]
        return len(next(iter(codes.values()))) if codes else 0

    def micro_distribution(self):
        """
        The distribution of all micro-variables.

        Returns
        -------
        micro : Distribution
            The joint distribution of the micro-variables, ordered variable by
            variable as in :meth:`micro_labels`.
        """
        outcomes, probs = [], []
        for o, p in self._dist.zipped():
            outcomes.append(tuple(v for i, s in enumerate(o) for v in self.encodings[i][s]))
            probs.append(p)
        out = Distribution(outcomes, probs)
        labels = self.micro_labels()
        if labels:
            out.set_rv_names(labels)
        return out

    def reconstruct(self):
        """
        The product of the factor marginals, as a distribution of the original variables.

        Returns
        -------
        dist : Distribution
            The modeled distribution. It equals the factorized distribution
            exactly when :attr:`exact` holds.
        """
        decoders = [{code: s for s, code in self.encodings[v].items()} for v in range(len(self.variables))]
        position = {}
        for f in self.factors:
            for k, (var, j) in enumerate(f.micro):
                position[(var, j)] = (f, k)
        supports = [
            [
                (o if isinstance(o, tuple) else (o,), p)
                for o, p in zip(f.dist.outcomes, np.asarray(f.dist.copy(base="linear").pmf), strict=True)
            ]
            for f in self.factors
        ]
        index = {id(f): i for i, f in enumerate(self.factors)}
        outcomes, probs = [], []
        for combo in product(*supports):
            p = float(np.prod([q for _, q in combo]))
            symbols = []
            for v in range(len(self.variables)):
                code = []
                for j in range(self._n_micro(v)):
                    f, k = position[(v, j)]
                    code.append(combo[index[id(f)]][0][k])
                symbols.append(decoders[v][tuple(code)])
            outcomes.append(self._dist._outcome_ctor(tuple(symbols)))
            probs.append(p)
        return Distribution(outcomes, probs)

    def to_string(self, digits=3):
        """
        A table of the factors.

        Parameters
        ----------
        digits : int
            The number of digits shown for entropies.

        Returns
        -------
        table : str
            The table.
        """
        title = f"{self.kind} factorization: {len(self.factors)} factors, defect {self.defect:.{digits}f} bits"
        table = build_table(["factor", "variables", "micro-variables", "type", "bits"], title=title)
        table.float_format["bits"] = f" 5.{digits}"
        for i, f in enumerate(self.factors):
            variables = ",".join(self.variables[v] for v in f.variables)
            entropy = 0.0 if np.isclose(f.entropy, 0.0) else f.entropy
            table.add_row([i, variables, " ".join(f.labels), f.type, entropy])
        return table.get_string()

    def __str__(self):
        return self.to_string()

    def __repr__(self):
        if ditParams["repr.print"]:
            return self.to_string()
        return super().__repr__()

"""
The entropy engine shared by the factorization searches.

A :class:`_System` holds a distribution as an integer array of symbol indices
(one row per outcome of positive probability, one column per variable) and
evaluates the entropy of any set of *micro-variables*. A micro-variable is a
pair ``(variable, values)``, where ``values[s]`` is its value on the variable's
``s``-th symbol. Entropies are cached by the set of micro-variables, so the
many grid combinations visited by a search share their work: two combinations
that agree on the grids of some variables reuse every entropy that involves
only those variables.
"""

import numpy as np

__all__ = ()


class _System:
    """
    A distribution prepared for fast entropies of micro-variable sets.

    Parameters
    ----------
    dist : Distribution
        The distribution. Its variables are the columns of its outcomes.
    rvs : list of lists, None
        If given, the variables are first coalesced into these groups.
    """

    def __init__(self, dist, rvs=None):
        if rvs is not None:
            dist = dist.coalesce(rvs)
        dist = dist.copy(base="linear")
        dist.make_sparse()
        self.dist = dist
        self.ctor = dist._outcome_ctor
        outcomes = [o if isinstance(o, tuple) else (o,) for o in dist.outcomes]
        self.n = len(outcomes[0])
        self.probs = np.asarray(dist.pmf, dtype=float)

        names = dist.get_rv_names()
        if rvs is not None:
            self.labels = tuple(str(i) for i in range(self.n))
        elif names is not None:
            self.labels = tuple(str(name) for name in names)
        else:
            self.labels = tuple(str(i) for i in range(self.n))

        self.alphabets = []
        columns = []
        for i in range(self.n):
            present = {o[i] for o in outcomes}
            order = [s for s in dist.alphabet[i] if s in present]
            index = {s: k for k, s in enumerate(order)}
            self.alphabets.append(tuple(order))
            columns.append([index[o[i]] for o in outcomes])
        self.symbols = np.asarray(columns, dtype=np.int64).T.reshape(len(outcomes), self.n)
        self._cache = {}

    @property
    def sizes(self):
        """The support alphabet size of each variable."""
        return [len(a) for a in self.alphabets]

    def column(self, micro):
        """The values of one micro-variable on every outcome."""
        var, values = micro
        return np.asarray(values, dtype=np.int64)[self.symbols[:, var]]

    def codes(self, micros):
        """A single integer code per outcome for the joint value of `micros`."""
        code = np.zeros(len(self.probs), dtype=np.int64)
        for micro in micros:
            code = code * (max(micro[1]) + 1) + self.column(micro)
        return code

    def entropy(self, micros):
        """The entropy, in bits, of a collection of micro-variables."""
        key = frozenset(micros)
        if key not in self._cache:
            _, inverse = np.unique(self.codes(sorted(key)), return_inverse=True)
            p = np.bincount(inverse.ravel(), weights=self.probs)
            p = p[p > 0]
            self._cache[key] = float(-(p * np.log2(p)).sum())
        return self._cache[key]

    def joint(self, micros):
        """
        The joint distribution of an ordered list of micro-variables.

        Returns
        -------
        rows : list of tuple of int
            The joint values with positive probability.
        probs : np.ndarray
            Their probabilities.
        """
        table = np.stack([self.column(m) for m in micros], axis=1)
        rows, inverse = np.unique(table, axis=0, return_inverse=True)
        probs = np.bincount(inverse.ravel(), weights=self.probs, minlength=len(rows))
        return [tuple(int(v) for v in row) for row in rows], probs

    def identity(self, var):
        """The trivial micro-variable of a variable: the variable itself."""
        return (var, tuple(range(len(self.alphabets[var]))))

"""
Matroids given by their rank functions.

A matroid on a finite ground set is a rank function :math:`r` on its subsets
that is normalized, monotone, submodular and increases by at most one per
element. This module holds what is needed to identify the matroid of a
distribution: bases, circuits, minors, duality, connected components,
isomorphism, a small library of named matroids, and representations over prime
fields.

Ground sets are small (the rank table has :math:`2^n` entries), so everything
here is exact and exhaustive.
"""

from functools import cached_property
from itertools import combinations, product

import numpy as np

from ..exceptions import ditException
from .linear import _rank

__all__ = (
    "Matroid",
    "named_matroid",
)


def _popcount(mask):
    return bin(mask).count("1")


class Matroid:
    """
    A matroid, stored as the rank of every subset of its ground set.

    Parameters
    ----------
    labels : sequence
        The ground set, in order. Subsets are referred to by bitmasks over this
        order, or by iterables of labels.
    ranks : sequence of int
        ``ranks[mask]`` is the rank of the subset with bitmask ``mask``.
    validate : bool
        Whether to check the matroid axioms.

    Raises
    ------
    ditException
        If `validate` and `ranks` is not a matroid rank function.
    """

    def __init__(self, labels, ranks, validate=True):
        self.labels = tuple(labels)
        self.n = len(self.labels)
        self.ranks = tuple(int(r) for r in ranks)
        if len(self.ranks) != 1 << self.n:
            msg = f"Expected {1 << self.n} ranks, got {len(self.ranks)}."
            raise ditException(msg)
        if validate:
            problem = self._axiom_violation()
            if problem is not None:
                raise ditException(f"Not a matroid: {problem}.")

    # construction

    @classmethod
    def from_rank_function(cls, labels, rank):
        """
        Build a matroid from a function of sets of labels.

        Parameters
        ----------
        labels : sequence
            The ground set.
        rank : callable
            Maps a frozenset of labels to its rank.

        Returns
        -------
        matroid : Matroid
        """
        labels = tuple(labels)
        ranks = [rank(frozenset(labels[i] for i in range(len(labels)) if m >> i & 1)) for m in range(1 << len(labels))]
        return cls(labels, ranks)

    @classmethod
    def from_matrix(cls, matrix, q=2, labels=None):
        """
        The column matroid of a matrix over GF(q).

        Parameters
        ----------
        matrix : array-like
            The matrix; its columns are the ground set.
        q : int
            A prime.
        labels : sequence, None
            Labels for the columns. Defaults to ``0, 1, ...``.

        Returns
        -------
        matroid : Matroid
        """
        A = np.asarray(matrix, dtype=np.int64) % q
        n = A.shape[1]
        labels = tuple(range(n)) if labels is None else tuple(labels)
        ranks = [_rank(A[:, [i for i in range(n) if m >> i & 1]], q) for m in range(1 << n)]
        return cls(labels, ranks, validate=False)

    @classmethod
    def uniform(cls, r, n):
        """
        The uniform matroid :math:`U_{r,n}`: every set of at most `r` elements is independent.

        Parameters
        ----------
        r : int
            The rank.
        n : int
            The size of the ground set.

        Returns
        -------
        matroid : Matroid
        """
        return cls(range(n), [min(_popcount(m), r) for m in range(1 << n)], validate=False)

    def _axiom_violation(self):
        r = self.ranks
        if r[0] != 0:
            return "the empty set has nonzero rank"
        for m in range(1 << self.n):
            for i in range(self.n):
                if m >> i & 1:
                    continue
                step = r[m | 1 << i] - r[m]
                if step not in (0, 1):
                    return f"adding element {self.labels[i]!r} changes the rank by {step}"
                for j in range(i + 1, self.n):
                    if m >> j & 1:
                        continue
                    if r[m | 1 << i] + r[m | 1 << j] < r[m | 1 << i | 1 << j] + r[m]:
                        return "the rank function is not submodular"
        return None

    # subsets

    def _mask(self, subset):
        if isinstance(subset, (int, np.integer)):
            return int(subset)
        index = {label: i for i, label in enumerate(self.labels)}
        return sum(1 << index[x] for x in subset)

    def _set(self, mask):
        return frozenset(self.labels[i] for i in range(self.n) if mask >> i & 1)

    @property
    def full(self):
        """The bitmask of the whole ground set."""
        return (1 << self.n) - 1

    def rank(self, subset=None):
        """
        The rank of a subset, or of the matroid if `subset` is None.

        Parameters
        ----------
        subset : iterable, int, None
            A subset of labels, or its bitmask.

        Returns
        -------
        rank : int
        """
        return self.ranks[self.full if subset is None else self._mask(subset)]

    def closure(self, subset):
        """The elements whose addition does not increase the rank of `subset`."""
        m = self._mask(subset)
        r = self.ranks[m]
        return self._set(m | sum(1 << i for i in range(self.n) if self.ranks[m | 1 << i] == r))

    @cached_property
    def _basis_masks(self):
        r = self.rank()
        return tuple(m for m in range(1 << self.n) if _popcount(m) == r and self.ranks[m] == r)

    @cached_property
    def _circuit_masks(self):
        out = []
        for m in range(1, 1 << self.n):
            k = _popcount(m)
            if self.ranks[m] == k - 1 and all(self.ranks[m & ~(1 << i)] == k - 1 for i in range(self.n) if m >> i & 1):
                out.append(m)
        return tuple(out)

    def bases(self):
        """The bases (maximal independent sets), as frozensets of labels."""
        return [self._set(m) for m in self._basis_masks]

    def circuits(self):
        """The circuits (minimal dependent sets), as frozensets of labels."""
        return [self._set(m) for m in self._circuit_masks]

    def flats(self):
        """The flats (closed sets), as frozensets of labels."""
        return [self._set(m) for m in range(1 << self.n) if self._set(m) == self.closure(m)]

    def loops(self):
        """The elements of rank zero."""
        return frozenset(self.labels[i] for i in range(self.n) if self.ranks[1 << i] == 0)

    def coloops(self):
        """The elements in every basis."""
        return self.dual().loops()

    # operations

    def dual(self):
        """
        The dual matroid, with rank :math:`r^*(S) = |S| + r(E \\setminus S) - r(E)`.

        Returns
        -------
        dual : Matroid
        """
        full, r = self.full, self.rank()
        return Matroid(
            self.labels, [_popcount(m) + self.ranks[full & ~m] - r for m in range(1 << self.n)], validate=False
        )

    def restrict(self, subset):
        """
        The restriction to `subset` (deleting everything else).

        Parameters
        ----------
        subset : iterable, int
            The elements to keep.

        Returns
        -------
        restriction : Matroid
        """
        keep = [i for i in range(self.n) if self._mask(subset) >> i & 1]
        ranks = [self.ranks[sum(1 << keep[j] for j in range(len(keep)) if m >> j & 1)] for m in range(1 << len(keep))]
        return Matroid([self.labels[i] for i in keep], ranks, validate=False)

    def delete(self, subset):
        """The deletion of `subset`."""
        return self.restrict(self.full & ~self._mask(subset))

    def contract(self, subset):
        """
        The contraction of `subset`, with rank :math:`r(S \\cup T) - r(T)`.

        Parameters
        ----------
        subset : iterable, int
            The elements to contract.

        Returns
        -------
        contraction : Matroid
        """
        t = self._mask(subset)
        keep = [i for i in range(self.n) if not t >> i & 1]
        base = self.ranks[t]
        ranks = [
            self.ranks[t | sum(1 << keep[j] for j in range(len(keep)) if m >> j & 1)] - base
            for m in range(1 << len(keep))
        ]
        return Matroid([self.labels[i] for i in keep], ranks, validate=False)

    def direct_sum(self, other):
        """
        The direct sum, on the disjoint union of the ground sets.

        Labels are kept if disjoint, and otherwise tagged with 0 and 1.

        Returns
        -------
        total : Matroid
        """
        if set(self.labels) & set(other.labels):
            labels = [(0, x) for x in self.labels] + [(1, x) for x in other.labels]
        else:
            labels = [*self.labels, *other.labels]
        low = (1 << self.n) - 1
        ranks = [self.ranks[m & low] + other.ranks[m >> self.n] for m in range(1 << (self.n + other.n))]
        return Matroid(labels, ranks, validate=False)

    def components(self):
        """
        The connected components: two elements are connected if some circuit holds both.

        Returns
        -------
        components : list of frozenset
            In order of their first element.
        """
        parent = list(range(self.n))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for c in self._circuit_masks:
            members = [i for i in range(self.n) if c >> i & 1]
            for i in members[1:]:
                parent[find(i)] = find(members[0])
        groups = {}
        for i in range(self.n):
            groups.setdefault(find(i), []).append(i)
        return [frozenset(self.labels[i] for i in g) for g in sorted(groups.values())]

    def is_connected(self):
        """Whether the matroid has a single component."""
        return len(self.components()) <= 1

    # comparison

    def _invariant(self):
        return (self.n, self.rank(), len(self._basis_masks), tuple(sorted(_popcount(c) for c in self._circuit_masks)))

    def _element_classes(self):
        counts = []
        for i in range(self.n):
            in_bases = sum(1 for b in self._basis_masks if b >> i & 1)
            sizes = tuple(sorted(_popcount(c) for c in self._circuit_masks if c >> i & 1))
            counts.append((in_bases, sizes))
        return counts

    def isomorphism(self, other):
        """
        A bijection of ground sets carrying the bases of `self` to those of `other`.

        Parameters
        ----------
        other : Matroid

        Returns
        -------
        mapping : dict, None
            Maps labels of `self` to labels of `other`, or None if the matroids
            are not isomorphic.
        """
        if self._invariant() != other._invariant():
            return None
        mine, theirs = self._element_classes(), other._element_classes()
        targets = [[j for j in range(other.n) if theirs[j] == mine[i]] for i in range(self.n)]
        goal = set(other._basis_masks)
        order = sorted(range(self.n), key=lambda i: len(targets[i]))
        image = [0] * self.n

        def extend(k, used):
            if k == self.n:
                mapped = {sum(1 << image[i] for i in range(self.n) if b >> i & 1) for b in self._basis_masks}
                return mapped == goal
            i = order[k]
            for j in targets[i]:
                if not used >> j & 1:
                    image[i] = j
                    if extend(k + 1, used | 1 << j):
                        return True
            return False

        found = extend(0, 0)
        return {self.labels[i]: other.labels[image[i]] for i in range(self.n)} if found else None

    def is_isomorphic(self, other):
        """Whether `other` is the same matroid up to relabeling the ground set."""
        return self.isomorphism(other) is not None

    def __eq__(self, other):
        return isinstance(other, Matroid) and self.labels == other.labels and self.ranks == other.ranks

    def __hash__(self):
        return hash((self.labels, self.ranks))

    # minors

    def find_minor(self, other):
        """
        A minor of `self` isomorphic to `other`.

        Parameters
        ----------
        other : Matroid

        Returns
        -------
        minor : tuple, None
            ``(contracted, deleted)`` as frozensets of labels, or None if there
            is no such minor.
        """
        drop = self.n - other.n
        need = self.rank() - other.rank()
        if drop < 0 or need < 0 or need > drop:
            return None
        # every minor is M / C \\ D with C independent and D coindependent
        for c_idx in combinations(range(self.n), need):
            c = sum(1 << i for i in c_idx)
            if self.ranks[c] != need:
                continue
            rest = [i for i in range(self.n) if not c >> i & 1]
            contracted = self.contract(c)
            for d_idx in combinations(range(len(rest)), drop - need):
                d = sum(1 << j for j in d_idx)
                minor = contracted.delete(d)
                if minor.rank() == other.rank() and minor.is_isomorphic(other):
                    return (self._set(c), frozenset(contracted.labels[j] for j in d_idx))
        return None

    # representations

    def representation(self, q=2):
        """
        A matrix over GF(q) whose column matroid is this matroid.

        The matrix has the standard form :math:`[I \\mid A]` on the
        lexicographically first basis: column ``e`` of `A` is supported on the
        fundamental circuit of ``e``. Entries on a spanning forest of the
        support are scaled to one and the rest are searched, so over GF(2) this
        is one check and over GF(3) a search over signs.

        Parameters
        ----------
        q : int
            A prime.

        Returns
        -------
        matrix : np.ndarray, None
            An ``r x n`` matrix, with columns in the order of ``labels``, or None
            if the matroid is not representable over GF(q).
        """
        if q < 2 or any(q % k == 0 for k in range(2, q)):
            msg = f"q must be prime, not {q}."
            raise ditException(msg)
        r = self.rank()
        basis = min(self._basis_masks, key=lambda b: [i for i in range(self.n) if b >> i & 1])
        rows = [i for i in range(self.n) if basis >> i & 1]
        others = [e for e in range(self.n) if not basis >> e & 1]
        support = []
        for e in others:
            for k, b in enumerate(rows):
                swapped = (basis & ~(1 << b)) | 1 << e
                if self.ranks[swapped] == r:
                    support.append((k, e))
        free = _non_forest(support)
        bases = set(self._basis_masks)
        for values in product(range(1, q), repeat=len(free)):
            A = np.zeros((r, self.n), dtype=np.int64)
            for k, b in enumerate(rows):
                A[k, b] = 1
            for k, e in support:
                A[k, e] = 1
            for (k, e), v in zip(free, values, strict=True):
                A[k, e] = v
            if all(
                (_rank(A[:, list(cols)], q) == r) == (sum(1 << i for i in cols) in bases)
                for cols in combinations(range(self.n), r)
            ):
                return A
        return None

    def is_representable(self, q=2):
        """Whether the matroid is representable over GF(q)."""
        return self.representation(q) is not None

    def excluded_minor(self, q):
        """
        An excluded minor for representability over GF(q), if present.

        Only GF(2) (excluded minor :math:`U_{2,4}`) and GF(3) (:math:`U_{2,5}`,
        :math:`U_{3,5}`, :math:`F_7` and :math:`F_7^*`) are supported.

        Parameters
        ----------
        q : int
            2 or 3.

        Returns
        -------
        witness : tuple, None
            ``(name, contracted, deleted)``, or None if no excluded minor is
            present (so the matroid is representable over GF(q)).
        """
        if q not in _EXCLUDED:
            msg = f"Excluded minors are only known here for GF(2) and GF(3), not GF({q})."
            raise ditException(msg)
        for name in _EXCLUDED[q]:
            found = self.find_minor(named_matroid(name))
            if found is not None:
                return (name, *found)
        return None

    # names

    def name(self):
        """
        A name for the matroid, if it is in the small library.

        Uniform matroids are named :math:`U(r, n)`. Other connected matroids are
        compared with the Fano matroid ``F7``, its dual ``F7*``, the cycle
        matroid of the complete graph on four vertices ``M(K4)``, and the
        non-Fano matroid ``F7-``. Disconnected matroids are named by their
        components, joined with ``+``.

        Returns
        -------
        name : str, None
            None if some component is not in the library.
        """
        parts = self.components()
        if len(parts) > 1:
            names = [self.restrict(p).name() for p in parts]
            return None if None in names else " + ".join(sorted(names))
        r = self.rank()
        if all(self.ranks[m] == min(_popcount(m), r) for m in range(1 << self.n)):
            return f"U({r},{self.n})"
        for name in ("F7", "F7*", "M(K4)", "F7-"):
            if self.is_isomorphic(named_matroid(name)):
                return name
        return None

    def __repr__(self):
        name = self.name()
        tag = f" {name}" if name is not None else ""
        return f"<Matroid{tag} of rank {self.rank()} on {self.n} elements>"


def _non_forest(edges):
    """The edges of a bipartite graph outside a spanning forest of it."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    extra = []
    for k, e in edges:
        a, b = find(("row", k)), find(("col", e))
        if a == b:
            extra.append((k, e))
        else:
            parent[a] = b
    return extra


_FANO = [[1, 0, 0, 1, 1, 0, 1], [0, 1, 0, 1, 0, 1, 1], [0, 0, 1, 0, 1, 1, 1]]
_K4 = [[1, 1, 1, 0, 0, 0], [1, 0, 0, 1, 1, 0], [0, 1, 0, 1, 0, 1]]


def named_matroid(name):
    """
    A matroid from the small library.

    Parameters
    ----------
    name : str
        ``'U(r,n)'``, ``'F7'``, ``'F7*'``, ``'F7-'`` or ``'M(K4)'``.

    Returns
    -------
    matroid : Matroid
    """
    if name.startswith("U(") and name.endswith(")"):
        r, n = (int(x) for x in name[2:-1].split(","))
        return Matroid.uniform(r, n)
    if name == "F7":
        return Matroid.from_matrix(_FANO, 2)
    if name == "F7*":
        return Matroid.from_matrix(_FANO, 2).dual()
    if name == "F7-":
        # the Fano matrix over a field of odd characteristic
        return Matroid.from_matrix(_FANO, 3)
    if name == "M(K4)":
        return Matroid.from_matrix(_K4, 2)
    msg = f"Unknown matroid {name!r}."
    raise ditException(msg)


_EXCLUDED = {2: ("U(2,4)",), 3: ("U(2,5)", "U(3,5)", "F7", "F7*")}

"""
The matroid structure of a distribution.

The entropies :math:`H(X_S)` of all subsets of variables form a polymatroid.
When they are integer multiples of one unit, with every non-constant variable
worth exactly one unit, they are the rank function of a matroid: the
distribution is *matroidal*. Matroids name and classify the structure: the XOR
of two bits is the uniform matroid :math:`U_{2,3}`, and a bit copied three
times is :math:`U_{1,3}`.

Three questions are kept apart:

* whether the distribution is matroidal (:func:`entropic_matroid`);
* how the distribution realizes it: as a coset of a subspace over a field, as
  a coset of a subgroup of an abelian group, or only as a partition
  representation (:func:`matroid_representation`);
* which fields can represent the abstract matroid at all
  (:meth:`Matroid.representation`).

The sum of two independent uniform :math:`\\mathbb{Z}_4` variables is the
matroid :math:`U_{2,3}`, which is binary, but no relabeling makes the
distribution itself linear over :math:`\\mathbb{F}_2` or :math:`\\mathbb{F}_4`:
it is a group code but not a linear one.
"""

from dataclasses import dataclass
from dataclasses import field as dataclass_field
from functools import cache
from itertools import permutations, product
from math import log2, prod

import numpy as np

from ..exceptions import ditException
from ._system import _System
from .linear import _nullspace, _rank, _rref
from .matroids import Matroid
from .subvariable import subvariable_factorization

__all__ = (
    "MatroidRepresentation",
    "Polymatroid",
    "entropic_matroid",
    "entropic_polymatroid",
    "matroid_representation",
    "subspace_arrangement",
)


@dataclass(frozen=True)
class Polymatroid:
    """
    The entropies of all subsets of variables.

    Attributes
    ----------
    labels : tuple of str
        The variables.
    values : tuple of float
        ``values[mask]`` is the joint entropy, in bits, of the variables in the
        bitmask ``mask``.
    unit : float or None
        The largest number of bits of which every entropy is an integer
        multiple (up to the tolerance), or None if there is none with a small
        denominator.
    """

    labels: tuple
    values: tuple
    unit: float | None

    def entropy(self, subset):
        """The joint entropy, in bits, of an iterable of labels."""
        index = {label: i for i, label in enumerate(self.labels)}
        return self.values[sum(1 << index[x] for x in subset)]

    def integer_values(self):
        """The entropies in units of `unit`, or None if there is no unit."""
        if self.unit is None:
            return None
        return tuple(round(v / self.unit) for v in self.values)

    @property
    def k(self):
        """The largest singleton value in units, so this is an integer `k`-polymatroid."""
        ints = self.integer_values()
        if ints is None:
            return None
        return max((ints[1 << i] for i in range(len(self.labels))), default=0)


def _unit(values, tol, max_denominator=12):
    positive = [v for v in values if v > tol]
    if not positive:
        return None
    smallest = min(positive)
    for m in range(1, max_denominator + 1):
        u = smallest / m
        if all(abs(v / u - round(v / u)) * u <= tol for v in positive):
            return u
    return None


def entropic_polymatroid(dist, rvs=None, *, tol=1e-9):
    """
    The entropies of every subset of variables.

    Parameters
    ----------
    dist : Distribution
        The distribution of interest.
    rvs : list of lists, None
        The variables. Each inner list is treated as a single variable. If None,
        every variable of `dist` is used.
    tol : float
        The tolerance, in bits, for deciding that entropies share a unit.

    Returns
    -------
    poly : Polymatroid

    Examples
    --------
    Dyadic and triadic have the same polymatroid: in units of one bit, each
    variable has rank 2 and every pair and the triple rank 3.

    >>> from dit.example_dists import dyadic, triadic
    >>> poly = entropic_polymatroid(dyadic)
    >>> poly.integer_values(), poly.k
    ((0, 2, 2, 3, 2, 3, 3, 3), 2)
    >>> entropic_polymatroid(triadic).integer_values() == poly.integer_values()
    True
    """
    system = _System(dist, rvs)
    ids = [system.identity(v) for v in range(system.n)]
    values = tuple(
        max(0.0, system.entropy([ids[i] for i in range(system.n) if m >> i & 1])) for m in range(1 << system.n)
    )
    return Polymatroid(system.labels, values, _unit(values, tol))


def _matroid_from(poly, unit, tol):
    """The matroid with rank `poly / unit`, or None and the reason it is not one."""
    n = len(poly.labels)
    singles = [poly.values[1 << i] for i in range(n)]
    if any(tol < h and abs(h - unit) > tol for h in singles):
        units = [h / unit for h in singles if h > tol]
        if any(abs(u - round(u)) * unit > tol for u in units) or len({round(u) for u in units}) > 1:
            return None, f"the variables are not all worth one unit of {unit:.4g} bits"
        k = round(units[0])
        return None, f"each variable is worth {k} units of {unit:.4g} bits: an integer {k}-polymatroid, not a matroid"
    ranks = [v / unit for v in poly.values]
    if any(abs(r - round(r)) * unit > tol for r in ranks):
        return None, f"the entropies are not integer multiples of {unit:.4g} bits"
    return Matroid(poly.labels, [round(r) for r in ranks]), None


def entropic_matroid(dist, rvs=None, *, unit=None, tol=1e-9, return_reason=False):
    """
    The matroid whose rank function is the entropy, if there is one.

    Parameters
    ----------
    dist : Distribution
        The distribution of interest.
    rvs : list of lists, None
        The variables. Each inner list is treated as a single variable. If None,
        every variable of `dist` is used.
    unit : float, None
        The number of bits per unit of rank. If None, the common entropy of the
        non-constant variables is used.
    tol : float
        The tolerance, in bits.
    return_reason : bool
        Whether to also return why the distribution is not matroidal.

    Returns
    -------
    matroid : Matroid or None
        None if the distribution is not matroidal.
    reason : str or None
        Only if `return_reason`: None for a matroid, and otherwise the obstruction.

    Examples
    --------
    >>> from dit.example_dists import Xor, dyadic
    >>> entropic_matroid(Xor())
    <Matroid U(2,3) of rank 2 on 3 elements>
    >>> entropic_matroid(dyadic, return_reason=True)
    (None, 'each variable is worth 2 units of 1 bits: an integer 2-polymatroid, not a matroid')
    >>> entropic_matroid(dyadic, unit=2, return_reason=True)
    (None, 'the entropies are not integer multiples of 2 bits')
    """
    poly = entropic_polymatroid(dist, rvs, tol=tol)
    if unit is not None:
        matroid, reason = _matroid_from(poly, unit, tol)
        return (matroid, reason) if return_reason else matroid
    singles = [poly.values[1 << i] for i in range(len(poly.labels))]
    positive = [h for h in singles if h > tol]
    if not positive:
        matroid, reason = Matroid(poly.labels, [0] * len(poly.values)), None
    elif max(positive) - min(positive) > tol:
        matroid, reason = None, "the non-constant variables have unequal entropies"
    else:
        matroid, reason = _matroid_from(poly, min(positive), tol)
        if matroid is None and poly.unit is not None and poly.unit < min(positive) - tol:
            reason = _matroid_from(poly, poly.unit, tol)[1]
    return (matroid, reason) if return_reason else matroid


# ---------------------------------------------------------------------------
# realizations: linear codes, group codes, partitions


def _gf4_tables():
    exp = [1, 2, 3]
    log = {1: 0, 2: 1, 3: 2}

    def mul(a, b):
        if a == 0 or b == 0:
            return 0
        return exp[(log[a] + log[b]) % 3]

    return mul


_GF4_MUL = _gf4_tables()


def _groups_of_order(q):
    """The abelian groups of order q, as tuples of cyclic orders (prime powers)."""
    out = [()]
    k = 2
    rest = q
    factors = {}
    while rest > 1:
        while rest % k == 0:
            factors[k] = factors.get(k, 0) + 1
            rest //= k
        k += 1

    def partitions(n, largest=None):
        largest = n if largest is None else largest
        if n == 0:
            yield ()
            return
        for first in range(min(n, largest), 0, -1):
            for tail in partitions(n - first, first):
                yield (first, *tail)

    for p, e in factors.items():
        out = [(*g, *(p**a for a in part)) for g in out for part in partitions(e)]
    # elementary abelian groups (the most linear) first
    return sorted(out, key=len, reverse=True)


def _decode(index, orders):
    out = []
    for m in reversed(orders):
        out.append(index % m)
        index //= m
    return tuple(reversed(out))


@cache
def _affine_classes(orders):
    """
    Representatives of the labelings of a group, up to its affine maps.

    A labeling is a bijection from symbol indices to group elements; two are
    equivalent when they differ by an automorphism followed by a translation,
    since those preserve cosets of subgroups.
    """
    q = prod(orders)
    elements = [_decode(i, orders) for i in range(q)]
    index = {e: i for i, e in enumerate(elements)}

    def add(a, b, sign=1):
        return tuple((x + sign * y) % m for x, y, m in zip(a, b, orders, strict=True))

    affine = []
    for perm in permutations(range(q)):
        f = [elements[perm[i]] for i in range(q)]
        if all(
            f[index[add(add(a, b), c, -1)]] == add(add(f[index[a]], f[index[b]]), f[index[c]], -1)
            for a in elements
            for b in elements
            for c in elements
        ):
            affine.append(perm)
    seen, reps = set(), []
    for perm in permutations(range(q)):
        if perm in seen:
            continue
        reps.append(perm)
        seen.update(tuple(a[perm[i]] for i in range(q)) for a in affine)
    return reps


def _is_coset(points, add, neg):
    base = points[0]
    shifted = {add(p, neg(base)) for p in points}
    return all(add(a, b) in shifted for a in shifted for b in shifted)


_MAX_GROUP_ORDER = 6


def _group_realization(system, budget):
    """A choice of abelian group and labeling per variable making the support a coset."""
    rows = [tuple(r) for r in system.symbols]
    choices = []
    for d in system.sizes:
        options = []
        for orders in _groups_of_order(d) if d <= _MAX_GROUP_ORDER else []:
            options.extend((orders, rep) for rep in _affine_classes(orders))
        choices.append(options)
    if prod(len(c) for c in choices) > budget:
        return None
    for combo in product(*choices):
        orders = [o for o, _ in combo]

        def add(a, b, orders=orders):
            return tuple(
                tuple((x + y) % m for x, y, m in zip(av, bv, o, strict=True))
                for av, bv, o in zip(a, b, orders, strict=True)
            )

        def neg(a, orders=orders):
            return tuple(tuple((-x) % m for x, m in zip(av, o, strict=True)) for av, o in zip(a, orders, strict=True))

        points = [tuple(_decode(rep[s], o) for s, (o, rep) in zip(r, combo, strict=True)) for r in rows]
        if _is_coset(points, add, neg):
            return combo
    return None


def _gf4_realization(system):
    """A labeling of each 4-symbol variable by GF(4) making the support an affine GF(4)-subspace."""
    reps = [(0, 1, 2, 3), (0, 1, 3, 2)]
    rows = [tuple(r) for r in system.symbols]
    for combo in product(reps, repeat=system.n):
        points = [tuple(rep[s] for s, rep in zip(r, combo, strict=True)) for r in rows]
        base = points[0]
        shifted = {tuple(a ^ b for a, b in zip(p, base, strict=True)) for p in points}
        closed = all(tuple(a ^ b for a, b in zip(u, v, strict=True)) in shifted for u in shifted for v in shifted)
        if closed and all(tuple(_GF4_MUL(2, a) for a in u) in shifted for u in shifted):
            return combo
    return None


def _linear_generator(points, q):
    """The reduced generator matrix of the subspace spanned by differences of points."""
    P = np.asarray(points, dtype=np.int64)
    R, pivots = _rref((P - P[0]) % q, q)
    return R[: len(pivots)]


@dataclass(frozen=True)
class MatroidRepresentation:
    """
    The matroid of a distribution and how the distribution realizes it.

    Attributes
    ----------
    matroid : Matroid
        The entropic matroid, on variables or on micro-variables.
    level : str
        ``'variables'`` or ``'micro'`` (micro-variables of the finest
        sub-variable factorization).
    labels : tuple of str
        The ground set: variable labels, or micro-variable labels such as
        ``'0.a'``.
    kind : str
        ``'linear'`` (the support is a coset of a subspace over ``field``),
        ``'abelian-group'`` (a coset of a subgroup of ``groups``),
        ``'partition'`` (uniform on its support, but neither of the above was
        found) or ``'entropic'`` (not uniform).
    field : int or None
        The field size, for linear realizations.
    generator : np.ndarray or None
        For linear realizations over a prime field: a generator matrix, one
        column per element of the ground set, whose row space is the support
        translated to the origin (in symbol-index labels).
    groups : tuple or None
        For group realizations: per element, the cyclic orders of its group.
    representable : dict
        For each field size tried, whether the abstract matroid is
        representable over it.
    name : str or None
        The library name of the matroid.
    """

    matroid: Matroid
    level: str
    labels: tuple
    kind: str
    field: int | None = None
    generator: np.ndarray | None = None
    groups: tuple | None = None
    representable: dict = dataclass_field(default_factory=dict)
    name: str | None = None

    def __repr__(self):
        where = f" over GF({self.field})" if self.field else ""
        return f"<MatroidRepresentation {self.name or 'unnamed'} ({self.level}, {self.kind}{where})>"


def _realize(system, budget, tol):
    """The kind of realization of a distribution's support."""
    if np.ptp(system.probs) > tol:
        return {"kind": "entropic"}
    # constant variables fit any field; a matroidal distribution has one other size
    sizes = {d for d in system.sizes if d > 1} or {2}
    if len(sizes) == 1:  # pragma: no branch
        (d,) = sizes
        if d >= 2 and all(d % k for k in range(2, d)):
            # prime: every coset structure is a GF(d)-subspace up to affine maps
            combo = _group_realization(system, budget)
            if combo is None:
                return {"kind": "partition"}
            points = [[rep[s] for s, (_, rep) in zip(r, combo, strict=True)] for r in system.symbols]
            return {"kind": "linear", "field": d, "generator": _linear_generator(points, d)}
        if d == 4 and _gf4_realization(system) is not None:
            return {"kind": "linear", "field": 4}
    combo = _group_realization(system, budget)
    if combo is not None:
        return {"kind": "abelian-group", "groups": tuple(o for o, _ in combo)}
    return {"kind": "partition"}


def matroid_representation(dist, rvs=None, *, level="auto", fields=(2, 3), budget=100_000, tol=1e-9):
    """
    Identify the matroid of a distribution, and how the distribution realizes it.

    Parameters
    ----------
    dist : Distribution
        The distribution of interest.
    rvs : list of lists, None
        The variables. Each inner list is treated as a single variable. If None,
        every variable of `dist` is used.
    level : str
        ``'variables'`` uses the variables as given; ``'micro'`` uses the
        micro-variables of the finest sub-variable factorization; ``'auto'``
        tries the variables first.
    fields : iterable of int
        Primes over which to test the abstract matroid for representability.
    budget : int
        The largest number of labelings to try when looking for a group or
        linear realization.
    tol : float
        The tolerance, in bits.

    Returns
    -------
    rep : MatroidRepresentation or None
        None if the distribution is not matroidal at the requested level; see
        :func:`entropic_matroid` for the reason.

    Examples
    --------
    Dyadic is not matroidal on its variables, but its micro-variables (three
    wires) form :math:`U_{1,2} \\oplus U_{1,2} \\oplus U_{1,2}`:

    >>> from dit.example_dists import dyadic, triadic
    >>> rep = matroid_representation(dyadic)
    >>> rep.name, rep.level, rep.kind, rep.field
    ('U(1,2) + U(1,2) + U(1,2)', 'micro', 'linear', 2)
    >>> matroid_representation(triadic).name
    'U(1,3) + U(2,3)'
    """
    if level not in ("auto", "variables", "micro"):
        msg = f"Unknown level {level!r}."
        raise ditException(msg)
    target, where, matroid = None, "variables", None
    if level in ("auto", "variables"):
        matroid = entropic_matroid(dist, rvs, tol=tol)
        if matroid is not None:
            target, where = dist if rvs is None else dist.coalesce(rvs), "variables"
    if target is None and level in ("auto", "micro"):
        f = subvariable_factorization(dist, rvs, tol=tol)
        micro = f.micro_distribution()
        matroid = entropic_matroid(micro, tol=tol)
        if matroid is not None:
            target, where = micro, "micro"
    if target is None or matroid is None:
        return None
    system = _System(target)
    matroid = Matroid(system.labels, matroid.ranks, validate=False)
    found = _realize(system, budget, tol)
    representable = {q: matroid.is_representable(q) for q in fields}
    return MatroidRepresentation(
        matroid=matroid,
        level=where,
        labels=system.labels,
        representable=representable,
        name=matroid.name(),
        **found,
    )


# ---------------------------------------------------------------------------
# subspace arrangements


def _intersect(U, W, q):
    """A basis of the intersection of two row spaces over GF(q)."""
    if len(U) == 0 or len(W) == 0:
        return np.zeros((0, U.shape[1] if len(U) else W.shape[1]), dtype=np.int64)
    N = _nullspace(np.vstack([U, (-W) % q]).T, q)
    if len(N) == 0:
        return np.zeros((0, U.shape[1]), dtype=np.int64)
    V = (N[:, : len(U)] @ U) % q
    R, pivots = _rref(V, q)
    return R[: len(pivots)]


def subspace_arrangement(dist, rvs=None, q=2):
    """
    The dimensions of the intersections of the subspaces of a linear distribution.

    If the support is a coset :math:`s + \\{uG\\}` over GF(q), with symbols
    written in base `q` (symbol ``k`` of a variable's alphabet, in sorted order,
    as the digits of ``k``), then each variable :math:`X_i = s_i + uG_i` reveals
    the subspace :math:`V_i` spanned by the columns of :math:`G_i`. Joint
    entropies give the dimensions of the sums :math:`V_A = \\sum_{i \\in A} V_i`;
    this returns those of the intersections, which entropies do not determine
    for three or more variables.

    For alphabets of size 2, 3 and 4 every bijection with
    :math:`\\mathbb{F}_q^k` is affine, so the answer does not depend on the
    labels.

    Parameters
    ----------
    dist : Distribution
        The distribution of interest.
    rvs : list of lists, None
        The variables. Each inner list is treated as a single variable. If None,
        every variable of `dist` is used.
    q : int
        A prime; every alphabet size must be a power of it.

    Returns
    -------
    dims : dict or None
        Maps each nonempty tuple of variable indices to the dimension of the
        intersection of their subspaces. None if the support is not an affine
        subspace in these labels, or the distribution is not uniform on it.

    Examples
    --------
    Dyadic and triadic have the same entropies, but triadic's three subspaces
    share a line (the copied bit) and dyadic's share nothing:

    >>> from dit.example_dists import dyadic, triadic
    >>> subspace_arrangement(dyadic)[(0, 1, 2)], subspace_arrangement(triadic)[(0, 1, 2)]
    (0, 1)
    """
    system = _System(dist, rvs)
    widths = []
    for d in system.sizes:
        k = round(log2(d) / log2(q)) if d > 1 else 0
        if q**k != d:
            msg = f"Alphabet size {d} is not a power of {q}."
            raise ditException(msg)
        widths.append(k)
    if np.ptp(system.probs) > 1e-9:
        return None
    points = [
        [digit for s, k in zip(row, widths, strict=True) for digit in _decode(int(s), (q,) * k)]
        for row in system.symbols
    ]
    G = _linear_generator(points, q)
    if q ** len(G) != len(points):
        return None
    starts = np.cumsum([0, *widths])
    spaces = []
    for i in range(system.n):
        cols = G[:, starts[i] : starts[i + 1]]
        R, pivots = _rref(cols.T, q) if cols.size else (cols.T, [])
        spaces.append(R[: len(pivots)] if pivots else np.zeros((0, len(G)), dtype=np.int64))
    dims = {}
    for m in range(1, 1 << system.n):
        members = [i for i in range(system.n) if m >> i & 1]
        V = spaces[members[0]]
        for i in members[1:]:
            V = _intersect(V, spaces[i], q)
        dims[tuple(members)] = _rank(V, q) if len(V) else 0
    return dims

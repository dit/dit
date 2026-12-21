r"""
Bounds on the atoms of partial information decompositions satisfying chosen properties.

A decomposition of sources :math:`X_0, \ldots, X_{n-1}` and a target :math:`Y` assigns an
atom :math:`\pi(\alpha)` to every node :math:`\alpha` of the redundancy lattice, with
redundancies :math:`I_\cap(\beta) = \sum_{\alpha \preceq \beta} \pi(\alpha)`. By default,
self-redundancy (``'SR'``),

.. math::

    I(X_A : Y) = \sum_{\alpha : A \in \mathcal{U}(\alpha)} \pi(\alpha)

for every nonempty group :math:`A` of sources, and local positivity (``'LP'``),
:math:`\pi \geq 0`, define the polytope of nonnegative decompositions
:cite:`vansanten2026between`. Additional or alternative PID properties from
:mod:`dit.pid.properties` (such as ``'GP'``, ``'M0'``, ``'LB'``, ``'ID'``, ``'BP'``,
``'S0'``, ``'TC'``, ``'TM'``, ``'SCR'``, ``'S1'``, ``'TE'``, ``'*'``) can be requested;
:class:`PIDBounds` translates them into a linear program (coupled across derived
distributions for relational properties), reports whether a decomposition satisfying them
exists, and computes the implied interval for every atom and redundancy.
"""

import warnings
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations, permutations
from typing import NamedTuple

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csc_matrix

from ..exceptions import OptimizationException, ditException
from ..multivariate import coinformation
from ..shannon import conditional_entropy
from ..utils import build_table
from ._utils import (
    _canonical,
    _conditionals,
    _from_table,
    _group_node,
    _group_variables,
    _label,
    _layout,
    _source_pairs,
    _support,
)
from .diagnostics import _linear_and_scale, _sources_and_target
from .properties import _conditionally_independent, _resolve, _with_copy

__all__ = (
    "BOUND_PROPERTIES",
    "ForcedOverlap",
    "Interval",
    "OverlapCondition",
    "PIDBounds",
    "forced_overlap",
    "zero_overlap_conditions",
)

# five sources already give 7579 nodes; six would give 7828352
_MAX_SOURCES = 5

# the HiGHS defaults (1e-7) leave residuals of about 4e-8 bits
_LP_OPTIONS = {"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10}

# a value at most this large, in bits, in a feasible decomposition certifies a lower bound of 0
_ZERO = 1e-12

# minimum margin required to certify a strict inequality (e.g. Blackwell non-inferiority)
_STRICT_TOL = 1e-9

# tolerance for deterministic dependence checks H(A | B) == 0 and distribution automorphisms
_DET_TOL = 1e-9
_SYM_TOL = 1e-12

# properties supported by PIDBounds (Tier 1 single-lattice + Tier 2 coupled-lattice)
BOUND_PROPERTIES = (
    "SR",
    "S0",
    "M0",
    "GP",
    "LP0",
    "LP1",
    "LP",
    "IID",
    "ID",
    "TM",
    "TC",
    "SE",
    "LB",
    "TE",
    "M1",
    "S1",
    "*",
    "BP",
    "SCR",
)
_BOUND_PROPERTY_SET = frozenset(BOUND_PROPERTIES)
_SET_FUNCTION_PROPERTIES = frozenset({"SR", "LP", "LP0", "LP1", "GP", "M0"})


def _normalize_properties(properties):
    """
    Resolve and validate a sequence of property names or keys.
    """
    if isinstance(properties, str):
        properties = (properties,)
    resolved = []
    seen = set()
    for prop in properties:
        key = _resolve(prop)
        if key not in _BOUND_PROPERTY_SET:
            msg = (
                f"property {key!r} cannot be enforced as a single-distribution LP constraint; "
                f"supported properties are {', '.join(BOUND_PROPERTIES)}"
            )
            raise ValueError(msg)
        if key not in seen:
            seen.add(key)
            resolved.append(key)
    return tuple(resolved)


def _informations(dist, sources, target):
    """
    The mutual information, in bits, of the target and each group of sources.

    Parameters
    ----------
    dist : Distribution
        A distribution with linear probabilities.
    sources : tuple of tuples
        The sources.
    target : tuple
        The target.

    Returns
    -------
    informations : np.ndarray
        :math:`I(X_A : Y)`, indexed by the bitmask of :math:`A`; entry 0 is 0.
    """
    informations = np.zeros(1 << len(sources))
    for group in range(1, 1 << len(sources)):
        informations[group] = float(coinformation(dist, [list(_group_variables(sources, group)), list(target)]))
    return informations


def _antichains(n):
    """
    The nodes of the redundancy lattice of `n` sources: the antichains of nonempty groups of
    sources, each group a bitmask and each antichain a tuple of them.
    """
    groups = range(1, 1 << n)
    nodes = []

    def extend(start, chosen):
        if chosen:
            nodes.append(tuple(chosen))
        for k in range(start, len(groups)):
            group = groups[k]
            if all(group & other not in (group, other) for other in chosen):
                chosen.append(group)
                extend(k + 1, chosen)
                chosen.pop()

    extend(0, [])
    return nodes


def _up_set(node, n):
    """
    The groups containing an element of `node`, as a bitmask with bit ``g - 1`` for group ``g``.
    """
    up_set = 0
    for group in range(1, 1 << n):
        if any(element & group == element for element in node):
            up_set |= 1 << (group - 1)
    return up_set


class _Lattice:
    """
    The redundancy lattice of some sources, built from bitmasks so that five sources are
    feasible, with nodes labelled as in :class:`~dit.pid.pid.BasePID`.
    """

    def __init__(self, sources):
        self.sources = sources
        self.n = n = len(sources)
        nodes = _antichains(n)
        up_sets = [_up_set(node, n) for node in nodes]
        labels = [_group_node(sources, node) for node in nodes]
        if len(set(labels)) != len(labels):
            msg = f"The sources {sources} do not give distinct groups of variables."
            raise ditException(msg)
        # the top node first, as in the tables of BasePID
        order = sorted(range(len(nodes)), key=lambda j: (up_sets[j].bit_count(), -len(nodes[j]), labels[j]))
        self.nodes = [nodes[j] for j in order]
        self.labels = [labels[j] for j in order]
        self.up_sets = np.array([up_sets[j] for j in order], dtype=np.int64)
        self.index = {label: j for j, label in enumerate(self.labels)}
        self.mask_index = {masks: j for j, masks in enumerate(self.nodes)}
        groups = np.arange(1, 1 << n, dtype=np.int64)
        # row g - 1 adds up the atoms counted in I(X_g : Y)
        self.incidence = ((self.up_sets[None, :] >> (groups[:, None] - 1)) & 1).astype(float)
        self._covers = None

    def below(self, j):
        """
        The indicator of the nodes at or below node `j`, whose up-sets contain its up-set.
        """
        return ((self.up_sets[j] & ~self.up_sets) == 0).astype(float)

    def below_indices(self, j):
        """
        The indices of the nodes at or below node `j`.
        """
        return np.flatnonzero((self.up_sets[j] & ~self.up_sets) == 0)

    def covers(self):
        """
        List of ``(child, parent)`` index pairs where `child` is covered by `parent`
        (``child < parent`` with nothing strictly between them).
        """
        if self._covers is None:
            pairs = []
            up = self.up_sets
            # nodes are sorted by up_sets.bit_count() ascending (top node first)
            for j in range(len(up)):
                strictly_below = np.flatnonzero(((up[j] & ~up) == 0) & (up != up[j]))
                covered = []
                for i in strictly_below:
                    if not any((up[c] & ~up[i]) == 0 for c in covered):
                        covered.append(int(i))
                        pairs.append((int(i), j))
            self._covers = pairs
        return self._covers

    def find(self, node):
        """
        The index of `node`, given as an iterable of iterables of variables.
        """
        try:
            return self.index[_canonical(node)]
        except (KeyError, TypeError):
            msg = f'"{node}" is not a node of the lattice of {self.sources}.'
            raise ditException(msg) from None

    def pairs(self, pairs):
        """
        Pairs of disjoint groups of sources, as pairs of bitmasks.

        Parameters
        ----------
        pairs : str or iterable
            ``'hifi'``, ``'all'``, or the lattice nodes of the pairs.

        Returns
        -------
        pairs : list of tuples of int
        """
        if isinstance(pairs, str):
            return _source_pairs(self.n, pairs)
        groups = {_group_variables(self.sources, group): group for group in range(1, 1 << self.n)}
        resolved = []
        for pair in pairs:
            msg = f'"{pair}" is not a pair of disjoint groups of the sources {self.sources}.'
            try:
                first, second = (groups[tuple(sorted(element))] for element in pair)
            except (KeyError, TypeError, ValueError):
                raise ditException(msg) from None
            if first & second:
                raise ditException(msg)
            resolved.append((first, second))
        return resolved


class _Subproblem:
    """
    One redundancy lattice in a (possibly coupled) LP.
    """

    def __init__(self, dist, sources, target, informations, lattice, offset):
        self.dist = dist
        self.sources = sources
        self.target = target
        self.informations = informations
        self.lattice = lattice
        self.offset = offset
        self.size = len(lattice.nodes)

    def red_cols(self, j):
        """
        Global column indices of the atoms contributing to ``I_cap(node j)``.
        """
        return self.offset + self.lattice.below_indices(j)


class _LPBuilder:
    """
    Accumulates sparse linear equality, inequality, and strict-inequality constraints.
    """

    def __init__(self):
        self.n_vars = 0
        self.lb = []
        self._eq_r, self._eq_c, self._eq_v, self._b_eq = [], [], [], []
        self._ub_r, self._ub_c, self._ub_v, self._b_ub = [], [], [], []
        self._strict = []  # list of (cols, vals, rhs) meaning sum(vals * x[cols]) > rhs

    def add_vars(self, count, lower):
        offset = self.n_vars
        self.n_vars += count
        self.lb.extend([lower] * count)
        return offset

    def add_eq(self, cols, vals, rhs):
        row = len(self._b_eq)
        self._eq_r.extend([row] * len(cols))
        self._eq_c.extend(cols)
        self._eq_v.extend(vals)
        self._b_eq.append(float(rhs))

    def add_ub(self, cols, vals, rhs):
        row = len(self._b_ub)
        self._ub_r.extend([row] * len(cols))
        self._ub_c.extend(cols)
        self._ub_v.extend(vals)
        self._b_ub.append(float(rhs))

    def add_strict_gt(self, cols, vals, rhs):
        cols = np.asarray(cols, dtype=int)
        vals = np.asarray(vals, dtype=float)
        rhs = float(rhs)
        # also add the closure constraint -sum(vals * x[cols]) <= -rhs for inf/sup solves
        self.add_ub(cols, -vals, -rhs)
        self._strict.append((cols, vals, rhs))

    def build(self):
        n = self.n_vars
        a_eq = (
            csc_matrix((self._eq_v, (self._eq_r, self._eq_c)), shape=(len(self._b_eq), n), dtype=float)
            if self._b_eq
            else None
        )
        b_eq = np.asarray(self._b_eq, dtype=float) if self._b_eq else None
        a_ub = (
            csc_matrix((self._ub_v, (self._ub_r, self._ub_c)), shape=(len(self._b_ub), n), dtype=float)
            if self._b_ub
            else None
        )
        b_ub = np.asarray(self._b_ub, dtype=float) if self._b_ub else None
        bounds = [(lo, None) for lo in self.lb]
        return a_eq, b_eq, a_ub, b_ub, bounds, list(self._strict)


def _lp_applies(prop_set, n):
    """
    Whether local positivity applies to a lattice with `n` sources.
    """
    return "LP" in prop_set or ("LP0" in prop_set and n == 2) or ("LP1" in prop_set and n >= 3)


def _source_automorphisms(dist, sources, target):
    """
    Non-identity permutations of `sources` that leave the joint distribution of
    ``(*sources, target)`` unchanged.
    """
    n = len(sources)
    if n < 2:
        return []
    table = defaultdict(float)
    for outcome, p in _support(dist):
        key = tuple(tuple(outcome[c] for c in s) for s in sources) + (tuple(outcome[c] for c in target),)
        table[key] += p
    autos = []
    identity = tuple(range(n))
    for perm in permutations(range(n)):
        if perm == identity:
            continue
        if all(
            abs(table.get(tuple(key[i] for i in perm) + (key[-1],), 0.0) - p) <= _SYM_TOL for key, p in table.items()
        ):
            autos.append(perm)
    return autos


def _add_tier1_constraints(builder, sub, prop_set):
    """
    Add all single-lattice (Tier 1) constraints for `sub` to `builder`.
    """
    lattice = sub.lattice
    n = lattice.n
    has_lp = _lp_applies(prop_set, n)

    # SR: I_cap({A}) = I(X_A : Y) for every nonempty group A
    if "SR" in prop_set:
        inc = lattice.incidence
        for g in range(1, 1 << n):
            cols = sub.offset + np.flatnonzero(inc[g - 1])
            builder.add_eq(cols, np.ones(len(cols)), sub.informations[g])

    # GP: I_cap(beta) >= 0 (redundant when LP applies)
    if "GP" in prop_set and not has_lp:
        for j in range(sub.size):
            cols = sub.red_cols(j)
            builder.add_ub(cols, -np.ones(len(cols)), 0.0)

    # M0 / M1 lattice monotonicity: I_cap(child) <= I_cap(parent) (redundant when LP applies)
    if ("M0" in prop_set or "M1" in prop_set) and not has_lp:
        for child, parent in lattice.covers():
            c_below = lattice.below(child)
            p_below = lattice.below(parent)
            diff = c_below - p_below
            nz = np.flatnonzero(diff)
            if len(nz):
                builder.add_ub(sub.offset + nz, diff[nz], 0.0)

    if sub.dist is None:
        return

    dist, sources, target = sub.dist, sub.sources, sub.target

    # SE (also implied by M0 and M1): H(X_A | X_B) == 0 => I_cap(beta) = I_cap(beta \ {B})
    if "SE" in prop_set or "M0" in prop_set or "M1" in prop_set:
        determined = {}
        for j, node in enumerate(lattice.labels):
            if len(node) < 2:
                continue
            for a, b in permutations(node, 2):
                if (a, b) not in determined:
                    determined[a, b] = conditional_entropy(dist, list(a), list(b)) < _DET_TOL
                if determined[a, b]:
                    smaller = tuple(element for element in node if element != b)
                    k = lattice.index[smaller]
                    diff = lattice.below(j) - lattice.below(k)
                    nz = np.flatnonzero(diff)
                    if len(nz):
                        builder.add_eq(sub.offset + nz, diff[nz], 0.0)

    # M1 target-determined equality: H(Y | X_B) == 0 => I_cap(beta) = I_cap(beta \ {B})
    if "M1" in prop_set:
        determines = {}
        for j, node in enumerate(lattice.labels):
            if len(node) < 2:
                continue
            for b in node:
                if b not in determines:
                    determines[b] = conditional_entropy(dist, list(target), list(b)) < _DET_TOL
                if determines[b]:
                    smaller = tuple(element for element in node if element != b)
                    k = lattice.index[smaller]
                    diff = lattice.below(j) - lattice.below(k)
                    nz = np.flatnonzero(diff)
                    if len(nz):
                        builder.add_eq(sub.offset + nz, diff[nz], 0.0)

    # LB: I_cap(beta) >= I(meet(beta) : Y)
    if "LB" in prop_set:
        from .measures.iwedge import _meet_information

        for j, node in enumerate(lattice.labels):
            if len(node) == 1 and "SR" in prop_set:
                continue
            meet = float(_meet_information(dist, node, target))
            if meet > 0.0 or not (has_lp or "GP" in prop_set):
                cols = sub.red_cols(j)
                builder.add_ub(cols, -np.ones(len(cols)), -meet)

    # ID / IID: for 2-element nodes {A}{B}, if Y <-> (X_A, X_B) then I_cap({A}{B}) = I(X_A : X_B)
    # Also, if TM is active and Y = f(X_A, X_B), then I_cap({A}{B} : Y) <= I(X_A : X_B).
    if "ID" in prop_set or "IID" in prop_set:
        has_id = "ID" in prop_set
        has_tm = "TM" in prop_set
        for j, node in enumerate(lattice.labels):
            if len(node) != 2:
                continue
            a, b = node
            pair_vars = tuple(sorted(set(a) | set(b)))
            y_from_ab = conditional_entropy(dist, list(target), list(pair_vars)) < _DET_TOL
            if not y_from_ab:
                continue
            mi_ab = float(coinformation(dist, [list(a), list(b)]))
            if not has_id and mi_ab > _DET_TOL:
                continue
            ab_from_y = conditional_entropy(dist, list(pair_vars), list(target)) < _DET_TOL
            cols = sub.red_cols(j)
            if ab_from_y:
                builder.add_eq(cols, np.ones(len(cols)), 0.0 if not has_id else mi_ab)
            elif has_tm:
                builder.add_ub(cols, np.ones(len(cols)), 0.0 if not has_id else mi_ab)

    # BP: Blackwell property for two sources
    if "BP" in prop_set and n == 2:
        from ..channelorder import blackwell_order_joint

        for source, other in ((sources[0], sources[1]), (sources[1], sources[0])):
            j = lattice.index[_canonical([source])]
            inferior = bool(blackwell_order_joint(dist, list(target), list(source), list(other)))
            col = sub.offset + j
            if inferior:
                builder.add_eq([col], [1.0], 0.0)
            else:
                builder.add_strict_gt([col], [1.0], 0.0)

    # S0: weak symmetry — atoms are invariant under source permutations preserving P
    if "S0" in prop_set:
        autos = _source_automorphisms(dist, sources, target)
        if autos:
            parent = list(range(sub.size))

            def find(x):
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            for perm in autos:
                for j, masks in enumerate(lattice.nodes):
                    moved = tuple(sorted(sum(1 << perm[i] for i in range(n) if (m >> i) & 1) for m in masks))
                    k = lattice.mask_index[moved]
                    rj, rk = find(j), find(k)
                    if rj != rk:
                        parent[max(rj, rk)] = min(rj, rk)

            for j in range(sub.size):
                r = find(j)
                if r != j:
                    builder.add_eq([sub.offset + j, sub.offset + r], [1.0, -1.0], 0.0)


def _conditioned_subdist(support, sources, given, rem):
    """
    Build the conditional distribution of ``(*sources, rem)`` given ``given`` (a tuple of
    ``(var_idx, value)`` pairs), returning ``(prob, dist, source_layout, rem_layout)``.
    """
    columns = [c for s in sources for c in s] + list(rem)
    table = defaultdict(float)
    total = 0.0
    for outcome, p in support:
        if all(outcome[v] == val for v, val in given):
            table[tuple(outcome[c] for c in columns)] += p
            total += p
    dist = _from_table({k: v / total for k, v in table.items()})
    layout = _layout([*sources, rem])
    return total, dist, tuple(layout[:-1]), layout[-1]


def _add_tier2_constraints(builder, root, prop_set):
    """
    Create derived subproblems and linking constraints for Tier 2 (relational) properties.
    """
    dist, sources, target = root.dist, root.sources, root.target
    n = root.lattice.n

    def make_sub(sub_dist, sub_sources, sub_target):
        sub_sources = tuple(map(tuple, sub_sources))
        sub_target = tuple(sub_target)
        lattice = _Lattice(sub_sources)
        lower = 0.0 if _lp_applies(prop_set, len(sub_sources)) else -np.inf
        offset = builder.add_vars(len(lattice.nodes), lower)
        sub = _Subproblem(
            sub_dist, sub_sources, sub_target, _informations(sub_dist, sub_sources, sub_target), lattice, offset
        )
        _add_tier1_constraints(builder, sub, prop_set)
        return sub

    # TC and TM: share subproblems keyed by (given, rem) and recurse over target variables
    if ("TC" in prop_set or "TM" in prop_set) and len(target) >= 2:
        root_support = _support(dist)
        target_sorted = tuple(sorted(target))
        target_subs = {((), target_sorted): root}

        def get_target_sub(given, rem):
            key = (given, rem)
            if key not in target_subs:
                _, sub_dist, src_layout, rem_layout = _conditioned_subdist(root_support, sources, given, rem)
                target_subs[key] = make_sub(sub_dist, src_layout, rem_layout)
            return target_subs[key]

        if "TC" in prop_set:
            tc_done = set()

            def expand_tc(given, rem):
                key = (given, rem)
                if key in tc_done or len(rem) < 2:
                    return
                tc_done.add(key)
                parent_sub = get_target_sub(given, rem)
                # collect values of each variable in rem under `given`
                filtered = [(outcome, p) for outcome, p in root_support if all(outcome[v] == val for v, val in given)]
                total_p = sum(p for _, p in filtered)
                for k, var in enumerate(rem):
                    y_a = (var,)
                    y_b = rem[:k] + rem[k + 1 :]
                    marg_sub = get_target_sub(given, y_a)
                    val_probs = defaultdict(float)
                    for outcome, p in filtered:
                        val_probs[outcome[var]] += p / total_p
                    cond_subs = []
                    for val, pz in val_probs.items():
                        next_given = tuple(sorted((*given, (var, val))))
                        cond_subs.append((pz, get_target_sub(next_given, y_b)))
                        if len(y_b) >= 2:
                            expand_tc(next_given, y_b)
                    # Link every node: I_cap(parent) - I_cap(marg) - sum pz I_cap(cond) = 0
                    for masks, j_p in parent_sub.lattice.mask_index.items():
                        cols = list(parent_sub.red_cols(j_p))
                        vals = [1.0] * len(cols)
                        m_cols = marg_sub.red_cols(marg_sub.lattice.mask_index[masks])
                        cols.extend(m_cols)
                        vals.extend([-1.0] * len(m_cols))
                        for pz, c_sub in cond_subs:
                            c_cols = c_sub.red_cols(c_sub.lattice.mask_index[masks])
                            cols.extend(c_cols)
                            vals.extend([-pz] * len(c_cols))
                        builder.add_eq(cols, vals, 0.0)

            expand_tc((), target_sorted)

        if "TM" in prop_set:
            tm_done = set()

            def expand_tm(rem):
                if rem in tm_done or len(rem) < 2:
                    return
                tm_done.add(rem)
                parent_sub = get_target_sub((), rem)
                for k in range(len(rem)):
                    smaller = rem[:k] + rem[k + 1 :]
                    child_sub = get_target_sub((), smaller)
                    for masks, j_p in parent_sub.lattice.mask_index.items():
                        p_cols = parent_sub.red_cols(j_p)
                        c_cols = child_sub.red_cols(child_sub.lattice.mask_index[masks])
                        cols = np.concatenate([c_cols, p_cols])
                        vals = np.concatenate([np.ones(len(c_cols)), -np.ones(len(p_cols))])
                        builder.add_ub(cols, vals, 0.0)
                    expand_tm(smaller)

            expand_tm(target_sorted)

    # SCR: source chain rule for n >= 3
    if "SCR" in prop_set and n >= 3:
        for size in range(1, n - 1):
            for ctx in combinations(range(n), size):
                ctx_set = set(ctx)
                rest_pos = [i for i in range(n) if i not in ctx_set]
                c_mask = sum(1 << i for i in ctx)
                c_rvs = tuple(v for i in ctx for v in sources[i])
                rest_sources = [sources[i] for i in rest_pos]
                mi_c = root.informations[c_mask]
                conditionals, layout = _conditionals(dist, c_rvs, [*rest_sources, target])
                *rest_layout, target_layout = layout
                cond_subs = [(pz, make_sub(c_dist, rest_layout, target_layout)) for _, pz, c_dist in conditionals]
                sub_lattice = cond_subs[0][1].lattice
                k = len(rest_pos)
                for sub_masks, j_sub in sub_lattice.mask_index.items():
                    lifted = tuple(
                        sorted(c_mask | sum(1 << rest_pos[b] for b in range(k) if (m >> b) & 1) for m in sub_masks)
                    )
                    j_root = root.lattice.mask_index[lifted]
                    r_cols = root.red_cols(j_root)
                    cols = list(r_cols)
                    vals = [1.0] * len(r_cols)
                    for pz, c_sub in cond_subs:
                        c_cols = c_sub.red_cols(j_sub)
                        cols.extend(c_cols)
                        vals.extend([-pz] * len(c_cols))
                    builder.add_eq(cols, vals, mi_c)

    # S1: strong symmetry — bottom redundancy invariant when exchanging target with any source
    if "S1" in prop_set:
        bottom_masks = tuple(1 << i for i in range(n))
        j_root = root.lattice.mask_index[bottom_masks]
        r_cols = root.red_cols(j_root)
        for i, source in enumerate(sources):
            swapped_sources = (target, *(s for j, s in enumerate(sources) if j != i))
            swap_sub = make_sub(dist, swapped_sources, source)
            s_cols = swap_sub.red_cols(swap_sub.lattice.mask_index[bottom_masks])
            cols = np.concatenate([r_cols, s_cols])
            vals = np.concatenate([np.ones(len(r_cols)), -np.ones(len(s_cols))])
            builder.add_eq(cols, vals, 0.0)

    # TE (also part of M1): adding a copy of the target as a source leaves redundancy unchanged
    if "TE" in prop_set or "M1" in prop_set:
        if n + 1 > _MAX_SOURCES:
            msg = f"TE/M1 requires an {n + 1}-source lattice, but PIDBounds supports at most {_MAX_SOURCES} sources."
            raise ValueError(msg)
        copy_dist, copy_rvs = _with_copy(dist, target)
        te_sub = make_sub(copy_dist, (*sources, copy_rvs), target)
        copy_bit = 1 << n
        for masks, j_root in root.lattice.mask_index.items():
            te_masks = (*masks, copy_bit)
            j_te = te_sub.lattice.mask_index[te_masks]
            r_cols = root.red_cols(j_root)
            t_cols = te_sub.red_cols(j_te)
            cols = np.concatenate([r_cols, t_cols])
            vals = np.concatenate([np.ones(len(r_cols)), -np.ones(len(t_cols))])
            builder.add_eq(cols, vals, 0.0)

    # (*): redundancy of single-source collections depends only on source-target marginals
    if "*" in prop_set:
        ci_dist, src_layout, tgt_layout = _conditionally_independent(dist, sources, target)
        ci_sub = make_sub(ci_dist, src_layout, tgt_layout)
        for masks, j_root in root.lattice.mask_index.items():
            if all(m.bit_count() == 1 for m in masks):
                r_cols = root.red_cols(j_root)
                c_cols = ci_sub.red_cols(ci_sub.lattice.mask_index[masks])
                cols = np.concatenate([r_cols, c_cols])
                vals = np.concatenate([np.ones(len(r_cols)), -np.ones(len(c_cols))])
                builder.add_eq(cols, vals, 0.0)


class Interval(NamedTuple):
    """
    The range of an atom or a redundancy over the feasible decompositions.
    """

    lower: float
    upper: float

    @property
    def width(self):
        """
        The length of the interval.
        """
        return self.upper - self.lower


@dataclass(frozen=True)
class ForcedOverlap:
    """
    The least total overlap that a nonnegative decomposition can have on some pairs of
    groups of sources, returned by :func:`forced_overlap`.

    Attributes
    ----------
    total : float
        The least sum, over the nonnegative decompositions, of the overlaps of the pairs.
        It is zero exactly when one decomposition has zero overlap on every pair.
    overlaps : dict
        Maps each pair, as the lattice node of its two groups, to its overlap in `witness`.
    witness : dict
        The nonzero atoms of one decomposition attaining `total`. It is generally not unique.
    """

    total: float
    overlaps: dict
    witness: dict


class OverlapCondition(NamedTuple):
    """
    A violated condition of Proposition 8 of :cite:`vansanten2026between`, returned by
    :func:`zero_overlap_conditions`: in every nonnegative decomposition the overlaps of
    `pairs` add up to at least `amount`.

    Attributes
    ----------
    condition : str
        ``'M'`` or ``'S'``.
    pairs : tuple
        The pairs, as lattice nodes of two groups of sources.
    amount : float
        The overlap the condition forces.
    """

    condition: str
    pairs: tuple
    amount: float


class PIDBounds:
    r"""
    The range of each atom and redundancy over every partial information decomposition of a
    distribution satisfying a chosen set of properties.

    By default ``properties=('SR', 'LP')``: self-redundancy (the mutual informations
    :math:`I(X_A : Y)` of the target with each group of sources) and local positivity
    (:math:`\pi \geq 0`), which define the polytope of nonnegative decompositions
    :cite:`vansanten2026between`. Any subset of :data:`BOUND_PROPERTIES` may be specified
    instead (by key or name, as in :mod:`dit.pid.properties`, plus ``'TCR'`` for ``'TC'``).
    Relational properties (``'TC'``, ``'TM'``, ``'SCR'``, ``'S1'``, ``'TE'``, ``'*'``) couple
    the root lattice with the lattices of derived distributions into one linear program. Each
    interval is a projection of the resulting feasible set: the ends of different intervals
    are generally attained by different decompositions, so not every combination of values
    within the intervals is possible.

    When no decomposition satisfies the requested properties, :attr:`feasible` is ``False``
    and :meth:`conflict` finds a minimal conflicting subset of properties. When
    :attr:`feasible` is ``True``, :meth:`witness` returns one feasible decomposition.

    Parameters
    ----------
    dist : Distribution
        The distribution.
    sources : iterable of iterables, None
        The sources, at most five. If None, every variable but the target.
    target : iterable, None
        The target. If None, the last variable.
    properties : iterable of str
        The PID properties to enforce. Defaults to ``('SR', 'LP')``.
    fixed : dict, None
        Redundancies to fix, mapping lattice nodes to values, e.g. the pairwise redundancies
        of a two-source measure.
    zero_overlap : str, iterable, None
        Require zero overlap, :math:`I_\cap(\{A\}\{B\}) = [I(X_A : X_B : Y)]_+`, on pairs of
        disjoint groups of sources: ``'hifi'`` for the pairs with a single source on one
        side, ``'all'`` for every pair, or an iterable of the lattice nodes of the pairs.
    atol : float
        Atoms whose interval is at most this wide count as identified.

    Raises
    ------
    ValueError
        If there are more than five sources, an unknown or unsupported property is given, or
        the log base is below one.
    NotImplementedError
        If `dist` is symbolic.

    Notes
    -----
    Every interval needs up to two linear programs. Each takes milliseconds for three or
    four sources, and about 30 ms for five, whose full table solves some 15,000 of them;
    intervals are therefore computed only when requested. For more sources use
    :func:`mmi_atoms` and :func:`max_unique_atoms`, which need only the mutual information
    of each group of sources.

    Examples
    --------
    >>> from dit.pid import PIDBounds
    >>> from dit.pid.distributions import bivariates
    >>> bounds = PIDBounds(bivariates['and'])
    >>> [round(value, 4) for value in bounds[((0,), (1,))]]
    [0.0, 0.3113]
    """

    def __init__(
        self,
        dist,
        sources=None,
        target=None,
        *,
        properties=("SR", "LP"),
        fixed=None,
        zero_overlap=None,
        atol=1e-9,
    ):
        sources, target = _sources_and_target(dist, sources, target)
        if len(sources) > _MAX_SOURCES:
            msg = (
                f"PIDBounds supports at most {_MAX_SOURCES} sources, {len(sources)} given; "
                "use mmi_atoms or max_unique_atoms for more."
            )
            raise ValueError(msg)
        linear, scale = _linear_and_scale(dist)
        self._setup(
            _informations(linear, sources, target),
            sources,
            scale,
            properties,
            fixed,
            zero_overlap,
            atol,
            dist=linear,
            target=target,
        )

    @classmethod
    def _from_informations(
        cls, informations, sources, fixed=None, zero_overlap=None, atol=1e-9, *, properties=("SR", "LP")
    ):
        """
        Bounds for a nondecreasing set function in place of the mutual informations, in bits.
        """
        props = _normalize_properties(properties)
        unsupported = [p for p in props if p not in _SET_FUNCTION_PROPERTIES]
        if unsupported:
            msg = (
                f"properties {', '.join(unsupported)} require a distribution and cannot be used with _from_informations"
            )
            raise ValueError(msg)
        bounds = cls.__new__(cls)
        bounds._setup(
            np.asarray(informations, dtype=float),
            tuple(map(tuple, sources)),
            1.0,
            props,
            fixed,
            zero_overlap,
            atol,
        )
        return bounds

    def _setup(self, informations, sources, scale, properties, fixed, zero_overlap, atol, *, dist=None, target=None):
        self.properties = _normalize_properties(properties)
        self._prop_set = frozenset(self.properties)
        self._dist = dist
        self._sources = sources
        self._target = target
        self._informations = informations
        self._scale = float(scale)
        self._fixed = dict(fixed) if fixed is not None else None
        self._zero_overlap = zero_overlap
        self._atol = atol
        self._lattice = lattice = _Lattice(sources)
        self._has_lp = _lp_applies(self._prop_set, lattice.n)
        self._has_gp = self._has_lp or "GP" in self._prop_set
        self._has_extra = bool(fixed) or zero_overlap is not None
        self._standard_nonneg = self._prop_set == {"SR", "LP"} and not self._has_extra

        builder = _LPBuilder()
        root_size = len(lattice.nodes)
        builder.add_vars(root_size, 0.0 if self._has_lp else -np.inf)
        root = _Subproblem(dist, sources, target, informations, lattice, 0)
        _add_tier1_constraints(builder, root, self._prop_set)

        for node, value in (fixed or {}).items():
            cols = root.red_cols(lattice.find(node))
            builder.add_eq(cols, np.ones(len(cols)), value / scale)
        for first, second in lattice.pairs(zero_overlap) if zero_overlap is not None else []:
            j = lattice.index[_group_node(sources, (first, second))]
            cols = root.red_cols(j)
            builder.add_eq(cols, np.ones(len(cols)), max(0.0, self._coinformation(first, second)))

        if dist is not None:
            _add_tier2_constraints(builder, root, self._prop_set)

        self._n_vars = builder.n_vars
        self._a_eq, self._b_eq, self._a_ub, self._b_ub, self._bounds, self._strict = builder.build()
        self._atom_zero = np.zeros(root_size, dtype=bool)
        self._red_zero = np.zeros(root_size, dtype=bool)
        self._atoms, self._reds = {}, {}
        self._witness_point = self._find_feasible()
        self.feasible = self._witness_point is not None

    def _coinformation(self, first, second):
        """
        The co-information of two groups of sources and the target, in bits.
        """
        f = self._informations
        return f[first] + f[second] - f[first | second]

    def _find_feasible(self):
        """
        Find a point satisfying all constraints, including any strict inequalities.
        """
        if not self._strict:
            status, x = self._solve_lp(np.zeros(self._n_vars))
            return x if status == "optimal" else None
        # Maximize slack t in [0, 1] such that s_k^T x - t >= d_k for all strict inequalities.
        n = self._n_vars
        c = np.zeros(n + 1)
        c[n] = -1.0
        a_eq = None
        if self._a_eq is not None:
            a_eq = csc_matrix(
                (self._a_eq.data, self._a_eq.indices, np.append(self._a_eq.indptr, self._a_eq.indptr[-1])),
                shape=(self._a_eq.shape[0], n + 1),
            )
        # Append strict rows -s_k^T x + t <= -d_k to A_ub
        ub_rows, ub_cols, ub_vals, b_ub = [], [], [], []
        row_offset = 0
        if self._a_ub is not None:
            coo = self._a_ub.tocoo()
            ub_rows.extend(coo.row)
            ub_cols.extend(coo.col)
            ub_vals.extend(coo.data)
            b_ub.extend(self._b_ub)
            row_offset = self._a_ub.shape[0]
        for idx, (cols, vals, rhs) in enumerate(self._strict):
            row = row_offset + idx
            ub_rows.extend([row] * (len(cols) + 1))
            ub_cols.extend(list(cols) + [n])
            ub_vals.extend(list(-vals) + [1.0])
            b_ub.append(-rhs)
        a_ub = csc_matrix((ub_vals, (ub_rows, ub_cols)), shape=(len(b_ub), n + 1), dtype=float)
        bounds = [*self._bounds, (0.0, 1.0)]
        result = linprog(
            c,
            A_ub=a_ub,
            b_ub=np.asarray(b_ub, dtype=float),
            A_eq=a_eq,
            b_eq=self._b_eq,
            bounds=bounds,
            method="highs",
            options=_LP_OPTIONS,
        )
        if result.status == 2 or result.x is None:
            return None
        if result.status != 0:  # pragma: no cover
            msg = f"The linear program did not solve: {result.message}"
            raise OptimizationException(msg)
        if result.x[n] <= _STRICT_TOL:
            return None
        x = result.x[:n]
        self._certify(x)
        return x

    def _solve_lp(self, objective):
        """
        Minimize ``objective @ x`` over the closed feasible set.

        Returns ``('optimal', x)``, ``('infeasible', None)``, or ``('unbounded', None)``.
        """
        result = linprog(
            objective,
            A_ub=self._a_ub,
            b_ub=self._b_ub,
            A_eq=self._a_eq,
            b_eq=self._b_eq,
            bounds=self._bounds,
            method="highs",
            options=_LP_OPTIONS,
        )
        if result.status == 2:
            return "infeasible", None
        if result.status == 3:
            return "unbounded", None
        if result.status != 0:  # pragma: no cover
            msg = f"The linear program did not solve: {result.message}"
            raise OptimizationException(msg)
        self._certify(result.x)
        return "optimal", result.x

    def _solve(self, objective):
        """
        A decomposition minimizing ``objective @ pi`` on the root lattice, or None if infeasible.
        """
        full = np.zeros(self._n_vars)
        full[: len(objective)] = objective
        status, x = self._solve_lp(full)
        return x[: len(objective)] if status == "optimal" else None

    def _certify(self, point):
        """
        Record which root atoms and redundancies vanish in `point`: when local positivity
        holds, their lower bounds are zero.
        """
        if not self._has_lp:
            return
        root = point[: len(self._lattice.nodes)]
        self._atom_zero |= root <= _ZERO
        positive = np.zeros(len(root), dtype=bool)
        for j in np.flatnonzero(root > _ZERO):
            # the nodes above an atom count it in their redundancy
            positive |= (self._lattice.up_sets & ~self._lattice.up_sets[j]) == 0
        self._red_zero |= ~positive

    def _extremes(self, objective, known_zero, nonneg):
        """
        The least and largest values of ``objective @ pi`` on the root lattice, in bits.
        """
        full = np.zeros(self._n_vars)
        full[: len(objective)] = objective
        if known_zero:
            lower = 0.0
        else:
            status, x = self._solve_lp(full)
            if status == "unbounded":
                lower = -np.inf
            else:
                val = float(objective @ x[: len(objective)])
                lower = max(0.0, val) if nonneg else val
        status, x = self._solve_lp(-full)
        upper = np.inf if status == "unbounded" else float(objective @ x[: len(objective)])
        if np.isfinite(lower) and np.isfinite(upper):
            upper = max(lower, upper)
        return lower, upper

    def _infeasible_message(self):
        if self._has_lp:
            return "No nonnegative decomposition satisfies the constraints."
        return "No decomposition satisfies the constraints."

    def _check_feasible(self):
        if not self.feasible:
            raise ditException(self._infeasible_message())

    @property
    def nodes(self):
        """
        The nodes of the lattice, top first.
        """
        return list(self._lattice.labels)

    def get_pi(self, node):
        """
        The range of the atom of `node`.

        Parameters
        ----------
        node : iterable of iterables
            The node.

        Returns
        -------
        interval : Interval
            The least and largest atom, in the units of the distribution.
        """
        self._check_feasible()
        j = self._lattice.find(node)
        if j not in self._atoms:
            objective = np.zeros(len(self._lattice.nodes))
            objective[j] = 1.0
            lower, upper = self._extremes(objective, self._has_lp and self._atom_zero[j], self._has_lp)
            self._atoms[j] = Interval(lower * self._scale, upper * self._scale)
        return self._atoms[j]

    __getitem__ = get_pi

    def get_red(self, node):
        """
        The range of the redundancy of `node`.

        Parameters
        ----------
        node : iterable of iterables
            The node.

        Returns
        -------
        interval : Interval
            The least and largest redundancy, in the units of the distribution.
        """
        self._check_feasible()
        j = self._lattice.find(node)
        if j not in self._reds:
            groups = self._lattice.nodes[j]
            if len(groups) == 1 and "SR" in self._prop_set:
                value = float(self._informations[groups[0]])
                lower, upper = value, value
            elif self._standard_nonneg:
                # the redundancy of MMI is the largest (Theorem 1(i))
                lower = 0.0 if self._red_zero[j] else max(0.0, float(self._solve_red(j)))
                upper = float(min(self._informations[group] for group in groups))
            else:
                lower, upper = self._extremes(self._lattice.below(j), self._has_lp and self._red_zero[j], self._has_gp)
            if np.isfinite(lower) and np.isfinite(upper):
                upper = max(lower, upper)
            self._reds[j] = Interval(lower * self._scale, upper * self._scale)
        return self._reds[j]

    def _solve_red(self, j):
        below = self._lattice.below(j)
        return below @ self._solve(below)

    def witness(self):
        """
        One decomposition satisfying all requested properties and constraints.

        Returns
        -------
        atoms : dict
            Maps each lattice node to its atom value, in the units of the distribution.

        Raises
        ------
        ditException
            If no decomposition satisfies the constraints.
        """
        self._check_feasible()
        root = self._witness_point[: len(self._lattice.nodes)]
        return {
            label: 0.0 if (v := float(root[j]) * self._scale) == 0.0 else v
            for j, label in enumerate(self._lattice.labels)
        }

    def conflict(self):
        """
        A minimal subset of :attr:`properties` that cannot be satisfied simultaneously.

        Returns
        -------
        subset : tuple of str, None
            A minimal conflicting tuple of property keys (removing any single property
            makes the constraints feasible), ``()`` if the ``fixed`` or ``zero_overlap``
            constraints are already infeasible without any properties, or ``None`` if
            :attr:`feasible` is ``True``.
        """
        if self.feasible:
            return None

        def is_feasible(props):
            sub = type(self).__new__(type(self))
            sub._setup(
                self._informations,
                self._sources,
                self._scale,
                props,
                self._fixed,
                self._zero_overlap,
                self._atol,
                dist=self._dist,
                target=self._target,
            )
            return sub.feasible

        if not is_feasible(()):
            return ()
        active = list(self.properties)
        for prop in list(active):
            candidate = [p for p in active if p != prop]
            if not is_feasible(candidate):
                active = candidate
        return tuple(active)

    def _warn_full_table(self):
        if self._lattice.n == _MAX_SOURCES:
            warnings.warn(
                "A full table for five sources solves about 15,000 linear programs, which takes minutes.",
                stacklevel=3,
            )

    @property
    def identified(self):
        """
        The nodes whose atom is the same in every feasible decomposition, within `atol`.
        """
        self._warn_full_table()
        return frozenset(label for label in self._lattice.labels if self.get_pi(label).width <= self._atol)

    def positions(self, pid):
        """
        Where the atoms of a decomposition lie within their intervals.

        Parameters
        ----------
        pid : BasePID
            A decomposition of the same distribution, sources and target.

        Returns
        -------
        positions : dict
            Maps each node to 0 at the lower end of its interval and 1 at the upper end, or
            nan if the interval is unbounded or no wider than `atol`. Values outside [0, 1]
            mean that the decomposition violates the active constraints.
        """
        positions = {}
        for label in self._lattice.labels:
            interval = self.get_pi(label)
            value = float(pid.get_pi(label))
            positions[label] = (
                (value - interval.lower) / interval.width
                if np.isfinite(interval.width) and interval.width > self._atol
                else float("nan")
            )
        return positions

    def to_string(self, digits=4):
        """
        A table of the intervals.

        Parameters
        ----------
        digits : int
            The number of decimal places.

        Returns
        -------
        table : str
        """
        self._warn_full_table()
        if not self.feasible:
            return self._infeasible_message()
        if self._prop_set == {"SR", "LP"}:
            title = "nonnegative PIDs"
        elif self.properties:
            title = f"PID bounds ({', '.join(self.properties)})"
        else:
            title = "PID bounds (unconstrained)"
        columns = ["node", "I_r min", "I_r max", "pi min", "pi max"]
        table = build_table(columns, title=title)
        for column in columns[1:]:
            table.float_format[column] = f"{digits + 2}.{digits}"
        for label in self._lattice.labels:
            table.add_row([_label(label), *self.get_red(label), *self.get_pi(label)])
        return table.get_string()

    def __str__(self):
        return self.to_string()

    def _forced_overlap(self, pairs):
        """
        The least total overlap on `pairs`; see :func:`forced_overlap`.
        """
        self._check_feasible()
        lattice = self._lattice
        masks = lattice.pairs(pairs)
        nodes = [lattice.index[_group_node(lattice.sources, pair)] for pair in masks]
        floors = [max(0.0, self._coinformation(*pair)) for pair in masks]
        point = self._solve(sum(lattice.below(j) for j in nodes))
        overlaps = {
            lattice.labels[j]: max(0.0, float(lattice.below(j) @ point) - floor)
            for j, floor in zip(nodes, floors, strict=True)
        }
        return ForcedOverlap(
            total=sum(overlaps.values()) * self._scale,
            overlaps={label: value * self._scale for label, value in overlaps.items()},
            witness={lattice.labels[j]: float(point[j]) * self._scale for j in np.flatnonzero(point > _ZERO)},
        )


def forced_overlap(dist, sources=None, target=None, pairs="hifi"):
    r"""
    The least total overlap of redundancy and synergy that a nonnegative decomposition can
    have on pairs of groups of sources.

    Merging the sources of two disjoint groups :math:`A` and :math:`B` gives a two-source
    decomposition, with redundancy :math:`R_{A,B} = I_\cap(\{A\}\{B\})` and overlap
    :math:`\delta_{A,B} = R_{A,B} - [I(X_A : X_B : Y)]_+`. Hi-Fi takes every overlap to be
    zero, but with three or more sources that is often impossible: the pairs share atoms
    :cite:`vansanten2026between`. The least total overlap is a linear program; it is zero
    exactly when one nonnegative decomposition has zero overlap on every pair. Its
    minimizers, minimal-overlap decompositions, generally are not unique, so the witness is
    one of them.

    Parameters
    ----------
    dist : Distribution
        The distribution.
    sources : iterable of iterables, None
        The sources, at most five. If None, every variable but the target.
    target : iterable, None
        The target. If None, the last variable.
    pairs : str, iterable
        ``'hifi'`` for the pairs that Hi-Fi examines, which have a single source on one
        side (each pair of single sources once), ``'all'`` for every pair of disjoint groups,
        or an iterable of the lattice nodes of the pairs.

    Returns
    -------
    result : ForcedOverlap
        In the units of the distribution.

    Examples
    --------
    For a copy and a partner, every nonnegative decomposition has a bit of overlap between
    the first source and the other two:

    >>> from dit.pid import forced_overlap
    >>> from dit.pid.distributions import trivariates
    >>> result = forced_overlap(trivariates['copy partner'])
    >>> round(result.total, 6), {pair: round(value, 6) for pair, value in result.overlaps.items() if value > 1e-9}
    (1.0, {((0,), (1, 2)): 1.0})
    """
    return PIDBounds(dist, sources, target)._forced_overlap(pairs)


def zero_overlap_conditions(dist, sources=None, target=None, atol=1e-9):
    r"""
    The conditions of :cite:`vansanten2026between`, Proposition 8, that rule out zero overlap
    on every pair Hi-Fi examines.

    For disjoint groups :math:`A`, :math:`B` and :math:`B'` of sources, with
    :math:`C_{A,B} = I(X_A : X_B : Y)`, every nonnegative decomposition has

    .. math::

        \text{(M)} \quad \delta_{A,B \cup B'} &\geq [C_{A,B}]_+ - [C_{A,B \cup B'}]_+ , \\
        \text{(S)} \quad \delta_{A,B} + \delta_{A,B'} + \delta_{B,B'} &\geq
            [C_{A,B \cup B'}]_+ - [C_{A,B}]_+ - [C_{A,B'}]_+ - [-C_{B,B'}]_+ .

    (M) holds because redundancy with a group cannot shrink as the group grows, and (S)
    because what :math:`X_A` shares with :math:`(X_B, X_{B'})` but with neither alone is
    synergy of :math:`X_B` and :math:`X_{B'}`. The conditions are checked for every single
    source :math:`A` and disjoint :math:`B`, :math:`B'` of the others. For three sources no
    violation means that a decomposition with zero overlap on all six pairs exists (Theorem
    2); for more sources the conditions are necessary but not sufficient.

    Parameters
    ----------
    dist : Distribution
        The distribution.
    sources : iterable of iterables, None
        The sources. If None, every variable but the target.
    target : iterable, None
        The target. If None, the last variable.
    atol : float
        Conditions forcing at most this much overlap are not reported.

    Returns
    -------
    violations : tuple of OverlapCondition
        The violated conditions, with the overlap each forces, in the units of `dist`.

    Examples
    --------
    >>> from dit.pid import zero_overlap_conditions
    >>> from dit.pid.distributions import trivariates
    >>> [(c.condition, c.pairs, round(c.amount, 6)) for c in zero_overlap_conditions(trivariates['copy partner'])]
    [('M', (((0,), (1, 2)),), 1.0)]
    """
    sources, target = _sources_and_target(dist, sources, target)
    linear, scale = _linear_and_scale(dist)
    return _conditions(_informations(linear, sources, target), sources, scale, atol)


def _conditions(informations, sources, scale, atol):
    """
    The violated conditions (M) and (S) for a set function in place of the mutual
    informations, in bits; see :func:`zero_overlap_conditions`.
    """
    n = len(sources)
    f = informations
    scale = float(scale)

    def pos(value):
        return max(0.0, float(value))

    def c(first, second):
        return f[first] + f[second] - f[first | second]

    def pair(first, second):
        return _group_node(sources, (first, second))

    violations = []
    for i in range(n):
        a = 1 << i
        rest = ((1 << n) - 1) & ~a
        for b in range(1, 1 << n):
            if b & ~rest:
                continue
            for b_prime in range(1, 1 << n):
                if b_prime & ~rest or b_prime & b:
                    continue
                amount = (pos(c(a, b)) - pos(c(a, b | b_prime))) * scale
                if amount > atol:
                    violations.append(OverlapCondition("M", (pair(a, b | b_prime),), amount))
                if b < b_prime:
                    amount = (pos(c(a, b | b_prime)) - pos(c(a, b)) - pos(c(a, b_prime)) - pos(-c(b, b_prime))) * scale
                    if amount > atol:
                        violations.append(
                            OverlapCondition("S", (pair(a, b), pair(a, b_prime), pair(b, b_prime)), amount)
                        )
    return tuple(violations)

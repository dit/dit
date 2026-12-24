"""
Searches for sub-variable factorizations beyond exhaustive enumeration.

Two strategies are provided for problems whose grids are too numerous to try
exhaustively. Neither certifies its answer.

Meet seeds
----------
The Gács–Körner common variable (the *meet*) of a set of variables is a
function of each of them that does not depend on how the symbols are labeled.
In a sub-variable factorization, a wire or copy factor on a set ``S`` shows up
in the meet of ``S``, so each meet induces a partition of every alphabet in
``S`` that the right grid typically exposes directly: the meet is the joint
value of some subset of the variable's micro-variables. The seeded search keeps
only the grids with that property (falling back to every grid for a variable
when none has it) and searches their combinations exhaustively. The property
can fail when a meet is a coarse function of a micro-variable, so the answer is
the best found, not a certificate.

Annealing
---------
For alphabets too large even to enumerate their grids, a grid is represented
by a bijection between the alphabet and a product of micro alphabets, and a
stochastic local search moves through bijections by transposing two symbols
(in one variable, or in several at once, since splitting one variable alone
often separates nothing) and occasionally changing the micro-variable sizes.
The objective prefers more factors, then more concentrated pairwise
dependence between micro-variables, which rewards grids that isolate shared
labels.
"""

from itertools import combinations
from math import exp, prod

import numpy as np

from .grids import grids, multiplicative_partitions
from .independence import _finest_partition

__all__ = ()


def evaluate(system, choice, tol):
    """
    Score one combination of grids.

    Parameters
    ----------
    system : _System
        The prepared distribution.
    choice : sequence of tuple
        For each variable, its micro-variables.
    tol : float
        The independence tolerance.

    Returns
    -------
    score : tuple
        ``(-factors, largest factor entropy, micro-variables)``; smaller is
        better.
    blocks : list of tuple of int
        The finest blocks, as indices into the flattened micro-variables.
    """
    micros = [(v, values) for v, grid in enumerate(choice) for values in grid]
    blocks = _finest_partition(len(micros), lambda S: system.entropy([micros[i] for i in S]), tol)
    largest = max((system.entropy([micros[i] for i in b]) for b in blocks), default=0.0)
    return (-len(blocks), round(largest, 9), len(micros)), blocks


def _union_find_meet(system, subset):
    """
    The meet of a set of variables, as a block label for each of their symbols.

    Two symbols are in the same block when they are linked by a chain of
    outcomes, each sharing a symbol with the next on some variable of `subset`.
    """
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for row in system.symbols:
        nodes = [(v, int(row[v])) for v in subset]
        root = find(nodes[0])
        for node in nodes[1:]:
            other = find(node)
            if other != root:
                parent[other] = root
    return {v: tuple(find((v, s)) for s in range(len(system.alphabets[v]))) for v in subset}


def _canonical(labels):
    """Relabel a partition (one label per symbol) by order of first appearance."""
    index = {}
    return tuple(index.setdefault(label, len(index)) for label in labels)


def meet_seeds(system):
    """
    The partitions of each alphabet induced by the meets of variable subsets.

    Parameters
    ----------
    system : _System
        The prepared distribution.

    Returns
    -------
    seeds : list of set of tuple
        For each variable, the distinct nontrivial partitions (more than one
        block) of its symbols induced by the meet of some subset of two or
        more variables containing it.
    """
    seeds = [set() for _ in range(system.n)]
    for k in range(2, system.n + 1):
        for subset in combinations(range(system.n), k):
            for v, labels in _union_find_meet(system, subset).items():
                labels = _canonical(labels)
                if len(set(labels)) > 1:
                    seeds[v].add(labels)
    return seeds


def _joints(grid):
    """The partitions of the alphabet given by the joint values of subsets of a grid's micro-variables."""
    out = set()
    d = len(grid[0]) if grid else 1
    for k in range(1, len(grid) + 1):
        for subset in combinations(grid, k):
            out.add(_canonical(tuple(tuple(values[s] for values in subset) for s in range(d))))
    return out


def seeded_options(system, seeds):
    """
    The grids of each variable that expose all of its meet seeds.

    Parameters
    ----------
    system : _System
        The prepared distribution.
    seeds : list of set of tuple
        The output of :func:`meet_seeds`.

    Returns
    -------
    options : list of list
        For each variable, the grids in which every seed is the joint value
        of some subset of micro-variables; every grid if there are none.
    """
    options = []
    for v, d in enumerate(system.sizes):
        everything = grids(d)
        keep = [g for g in everything if seeds[v] <= _joints(g)]
        options.append(keep or everything)
    return options


def _conditional_isomorphism(table, subset, blocks, m, m0, budget):
    """
    Relabelings within blocks that carry the slice ``M = m`` of a table onto the slice ``M = m0``.

    Parameters
    ----------
    table : dict
        Maps outcomes (tuples of symbol indices) to probabilities.
    subset : tuple of int
        The variables the meet ``M`` is shared by.
    blocks : dict
        Maps each variable of `subset` and each meet value to the sorted
        symbols of that block.
    m, m0 : int
        The two meet values.
    budget : int
        The maximum number of relabelings to try.

    Returns
    -------
    maps : dict, None
        For each variable of `subset`, a dict from the symbols of block `m`
        to those of block `m0`, or None if no relabeling works.
    """
    from itertools import permutations

    def slice_of(value):
        part = {o: p for o, p in table.items() if all(o[v] in blocks[v][value] for v in subset)}
        total = sum(part.values())
        return {o: p / total for o, p in part.items()}

    source, target = slice_of(m), slice_of(m0)
    if len(source) != len(target):
        return None

    def marginal(dist, keep, maps=None):
        out = {}
        for o, p in dist.items():
            key = tuple((maps[v][o[v]] if maps is not None and v in maps else o[v]) for v in keep)
            out[key] = out.get(key, 0.0) + p
        return out

    def same(a, b):
        return a.keys() == b.keys() and all(abs(a[k] - b[k]) <= 1e-9 for k in a)

    # variables outside the subset are not relabeled; their marginals must already agree
    outside = [v for v in range(len(next(iter(table)))) if v not in subset]
    order = list(subset)
    nodes = [0]

    def extend(i, maps):
        if i == len(order):
            return dict(maps)
        v = order[i]
        keep = sorted([*outside, *order[: i + 1]])
        goal = marginal(target, keep)
        for perm in permutations(blocks[v][m0]):
            nodes[0] += 1
            if nodes[0] > budget:
                return None
            maps[v] = dict(zip(blocks[v][m], perm, strict=True))
            if same(marginal(source, keep, maps), goal):
                found = extend(i + 1, maps)
                if found is not None:
                    return found
            del maps[v]
        return None

    return extend(0, {})
    return None


def peel(outcomes, probs, sizes, tol, budget, search):
    """
    Find grids by splitting off meets that are independent factors, recursively.

    If the meet ``M`` of a set of variables ``S`` is an independent factor, then
    the conditional tables given ``M = m`` are the same table up to relabeling
    the symbols inside each block of ``M``. Each variable of ``S`` is then
    ``(M, R)``, where ``R`` identifies its symbol with one of the reference
    block, and the search recurses on the smaller conditional table. Problems
    small enough for `search` are handed to it directly.

    Parameters
    ----------
    outcomes : list of tuple of int
        Outcomes as symbol indices.
    probs : list of float
        Their probabilities.
    sizes : list of int
        The alphabet size of each variable.
    tol : float
        The independence tolerance.
    budget : int
        The budget for each exhaustive step.
    search : callable
        ``search(outcomes, probs, sizes)`` returns grids for a small problem,
        or None if the problem is too large.

    Returns
    -------
    choice : list of tuple, None
        A grid for every variable, or None if neither peeling nor `search`
        applies.
    """
    direct = search(outcomes, probs, sizes)
    if direct is not None:
        return direct
    n = len(sizes)
    table = {}
    for o, p in zip(outcomes, probs, strict=True):
        table[o] = table.get(o, 0.0) + p
    for k in range(n, 1, -1):
        for subset in combinations(range(n), k):
            labels = _meet_labels(table, subset, sizes)
            values = sorted(set(labels[subset[0]]))
            if len(values) < 2:
                continue
            blocks = {v: {m: [s for s in range(sizes[v]) if labels[v][s] == m] for m in values} for v in subset}
            if any(len({len(b) for b in blocks[v].values()}) != 1 for v in subset):
                continue
            m0 = values[0]
            maps = {}
            for m in values[1:]:
                found = _conditional_isomorphism(table, subset, blocks, m, m0, budget)
                if found is None:
                    break
                maps[m] = found
            else:
                maps[m0] = {v: {s: s for s in blocks[v][m0]} for v in subset}
                return _compose(table, subset, blocks, values, maps, sizes, tol, budget, search)
    return None


def _meet_labels(table, subset, sizes):
    """The meet of `subset`, as a canonical block label for every symbol of its variables."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for o in table:
        nodes = [(v, o[v]) for v in subset]
        root = find(nodes[0])
        for node in nodes[1:]:
            other = find(node)
            if other != root:
                parent[other] = root
    roots = {}
    return {v: [roots.setdefault(find((v, s)), len(roots)) for s in range(sizes[v])] for v in subset}


def _prime_sizes(d):
    """The prime factors of d, with multiplicity, in increasing order."""
    out, k = [], 2
    while d > 1:
        while d % k == 0:
            out.append(k)
            d //= k
        k += 1
    return tuple(out)


def _single_grid(probs, tol, budget, search):
    """
    The finest grid of a single variable with the given distribution.

    A uniform variable splits into independent micro-variables of prime size
    under any bijection. Otherwise `search` is used if the problem is small
    enough, and the trivial grid if not.
    """
    k = len(probs)
    if max(probs) - min(probs) <= tol:
        return _grid_from_bijection(list(range(k)), _prime_sizes(k))
    found = search([(i,) for i in range(k)], list(probs), [k])
    return found[0] if found is not None else (tuple(range(k)),)


def _compose(table, subset, blocks, values, maps, sizes, tol, budget, search):
    """Recurse on the meet and on the reference slice, and combine their grids."""
    m0 = values[0]
    meet_probs = [0.0] * len(values)
    for o, p in table.items():
        meet_probs[next(i for i, m in enumerate(values) if o[subset[0]] in blocks[subset[0]][m])] += p
    meet_grid = _single_grid(meet_probs, tol, budget, search)

    index = {v: {s: i for i, s in enumerate(blocks[v][m0])} for v in subset}
    rest_outcomes, rest_probs = [], []
    for o, p in table.items():
        if all(o[v] in index[v] for v in subset):
            rest_outcomes.append(tuple(index[v][s] if v in index else s for v, s in enumerate(o)))
            rest_probs.append(p)
    total = sum(rest_probs)
    rest_sizes = [len(blocks[v][m0]) if v in index else sizes[v] for v in range(len(sizes))]
    rest = peel(rest_outcomes, [p / total for p in rest_probs], rest_sizes, tol, budget, search)
    if rest is None:
        rest = [(tuple(range(d)),) if d > 1 else () for d in rest_sizes]

    choice = []
    for v, d in enumerate(sizes):
        if v not in index:
            choice.append(rest[v])
            continue
        micro = [[] for _ in range(len(meet_grid) + len(rest[v]))]
        for s in range(d):
            i = next(i for i, m in enumerate(values) if s in blocks[v][m])
            r = index[v][maps[values[i]][v][s]]
            codes = [values_[i] for values_ in meet_grid] + [values_[r] for values_ in rest[v]]
            for j, c in enumerate(codes):
                micro[j].append(c)
        grid = [_canonical(tuple(values_)) for values_ in micro]
        choice.append(tuple(sorted(grid, key=lambda values_: (max(values_), values_))))
    return choice


def _grid_from_bijection(perm, sizes):
    """
    The micro-variables of the grid sending symbol ``s`` to the digits of ``perm[s]``.

    The digits are taken in mixed radix with the given sizes, and the result is
    put in canonical form so that equivalent grids share cache entries.
    """
    micro = []
    for j in range(len(sizes)):
        stride = prod(sizes[j + 1 :])
        micro.append(_canonical(tuple((int(p) // stride) % sizes[j] for p in perm)))
    return tuple(sorted(micro, key=lambda values: (max(values), values)))


def _concentration(system, choice):
    """The sum of squared pairwise mutual informations between micro-variables of different variables."""
    micros = [(v, values) for v, grid in enumerate(choice) for values in grid]
    total = 0.0
    for a, b in combinations(micros, 2):
        if a[0] != b[0]:
            mi = system.entropy([a]) + system.entropy([b]) - system.entropy([a, b])
            total += mi * mi
    return total


def anneal(system, tol, budget, rng, start=None):
    """
    Stochastic local search over grids.

    Parameters
    ----------
    system : _System
        The prepared distribution.
    tol : float
        The independence tolerance.
    budget : int
        The number of proposals to evaluate.
    rng : np.random.Generator
        The source of randomness.
    start : list of tuple, None
        For each variable, a ``(sizes, bijection)`` pair to start from. If
        None, each variable starts from a random bijection onto its finest
        split into prime sizes.

    Returns
    -------
    choice : list of tuple
        The best combination of grids found.
    score : tuple
        Its score, as returned by :func:`evaluate`.
    blocks : list of tuple of int
        Its finest blocks.
    """
    sizes_options = [multiplicative_partitions(d) for d in system.sizes]
    if start is None:
        state = [(max(opts, key=len), rng.permutation(d)) for opts, d in zip(sizes_options, system.sizes, strict=True)]
    else:
        state = [(tuple(s), np.asarray(p)) for s, p in start]

    def realize(st):
        return [_grid_from_bijection(perm, sizes) for sizes, perm in st]

    def objective(choice):
        score, blocks = evaluate(system, choice, tol)
        return -score[0] + 0.1 * _concentration(system, choice) / (1 + system.n**2), score, blocks

    current = realize(state)
    value, score, blocks = objective(current)
    best = (score, current, blocks)
    movable = [v for v, d in enumerate(system.sizes) if d > 2]
    if not movable:
        return best[1], best[0], best[2]
    temperature = 1.0
    for step in range(budget):
        temperature = max(0.01, 1.0 - step / max(1, budget))
        proposal = list(state)
        k = 1 if rng.random() < 0.5 else int(rng.integers(1, len(movable) + 1))
        for v in rng.choice(movable, size=k, replace=False):
            sizes, perm = proposal[v]
            if rng.random() < 0.1 and len(sizes_options[v]) > 1:
                sizes = sizes_options[v][int(rng.integers(len(sizes_options[v])))]
            perm = perm.copy()
            i, j = rng.choice(len(perm), size=2, replace=False)
            perm[i], perm[j] = perm[j], perm[i]
            proposal[v] = (sizes, perm)
        candidate = realize(proposal)
        new_value, new_score, new_blocks = objective(candidate)
        if new_value >= value or rng.random() < exp((new_value - value) / temperature):
            state, value = proposal, new_value
            if new_score < best[0]:
                best = (new_score, candidate, new_blocks)
    return best[1], best[0], best[2]

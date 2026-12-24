"""
Tests for dit.factorizations.subvariable and the Factorization result.
"""

import time
from itertools import permutations, product

import numpy as np
import pytest

import dit
from dit.divergences import kullback_leibler_divergence
from dit.example_dists import Xor, dyadic, giant_bit, triadic
from dit.exceptions import ditException
from dit.factorizations import finest_independent_partition, kronecker_defect, subvariable_factorization
from dit.shannon import entropy as shannon_entropy

WIRES = [(2, 2, 1), (1, 2, 2), (2, 1, 2)]
LAYERS = [(2, 2, 2), (2, 2, 2)]
NAMES = ["apple", "kiwi", "fig", "plum"]


def _scramble(dist, seed, names=NAMES):
    """Relabel every variable by an independent random bijection onto `names`."""
    rng = np.random.default_rng(seed)
    maps = [dict(zip(a, rng.permutation(names).tolist(), strict=True)) for a in dist.alphabet]
    outcomes = [tuple(maps[i][s] for i, s in enumerate(o)) for o in dist.outcomes]
    return dit.Distribution(outcomes, dist.pmf)


def _micro_partition(f, var):
    """The partitions a variable's micro-variables induce on its alphabet, as a set."""
    codes = f.encodings[var]
    n = len(next(iter(codes.values())))
    return frozenset(
        frozenset(frozenset(s for s, c in codes.items() if c[j] == b) for b in {c[j] for c in codes.values()})
        for j in range(n)
    )


def _check_dyadic(f):
    assert f.exact
    assert f.status == "certified finest"
    assert f.types() == ["wire"] * 3
    assert f.hypergraph() == [(0, 1), (0, 2), (1, 2)]
    assert all(np.isclose(factor.entropy, 1.0) for factor in f.factors)


def _check_triadic(f):
    assert f.exact
    assert sorted(f.types()) == ["copy", "parity"]
    assert f.hypergraph() == [(0, 1, 2), (0, 1, 2)]
    entropies = {factor.type: factor.entropy for factor in f.factors}
    assert np.isclose(entropies["copy"], 1.0)
    assert np.isclose(entropies["parity"], 2.0)


def test_dyadic():
    """The dyadic distribution is three binary wires."""
    _check_dyadic(subvariable_factorization(dyadic))


def test_triadic():
    """The triadic distribution is a copied bit and a parity bit."""
    _check_triadic(subvariable_factorization(triadic))


def test_scrambled_dyadic_and_triadic():
    """Arbitrary relabelings, with arbitrary symbol names, give the same structures."""
    for seed in range(200):
        dy = _scramble(dyadic, seed)
        tri = _scramble(triadic, 10_000 + seed)
        fd, ft = subvariable_factorization(dy), subvariable_factorization(tri)
        _check_dyadic(fd)
        _check_triadic(ft)
        assert fd.reconstruct().is_approx_equal(dy)
        assert ft.reconstruct().is_approx_equal(tri)


def test_dyadic_wires_match_planted_bits():
    """The micro-variables found for dyadic are its planted bits, up to relabeling."""
    f = subvariable_factorization(dyadic)
    # dyadic's symbols are 2 * a + b for bits a, b; each variable splits by its two bits
    planted = frozenset(
        {
            frozenset({frozenset({"0", "1"}), frozenset({"2", "3"})}),
            frozenset({frozenset({"0", "2"}), frozenset({"1", "3"})}),
        }
    )
    for v in range(3):
        assert _micro_partition(f, v) == planted


def test_giant_bit():
    """Two copied bits."""
    f = subvariable_factorization(giant_bit(3, 4))
    assert f.types() == ["copy", "copy"]


def test_xor():
    """XOR is a single parity factor."""
    f = subvariable_factorization(Xor())
    assert f.types() == ["parity"]
    assert len(f) == 1


def test_xor_tensor_xor():
    """Two independent XORs on 4-symbol variables, which have no Gacs-Korner meets at all."""
    outcomes = [
        f"{2 * a + c}{2 * b + d}{2 * (a ^ b) + (c ^ d)}" for a in (0, 1) for b in (0, 1) for c in (0, 1) for d in (0, 1)
    ]
    f = subvariable_factorization(_scramble(dit.uniform(outcomes), 3))
    assert f.types() == ["parity", "parity"]


def test_product_and_constant():
    """Independent variables are local factors; uniform ones split into bits; constants vanish."""
    x = dit.Distribution(["0", "1", "2", "3"], [0.1, 0.2, 0.3, 0.4])
    w = dit.uniform(["00", "11"])
    u = dit.uniform(["0", "1", "2", "3"])
    c = dit.Distribution(["k"], [1.0])
    outcomes, probs = [], []
    for (a, p), (b, q), (e, r), (g, _) in product(x.zipped(), w.zipped(), u.zipped(), c.zipped()):
        outcomes.append(a + b + e + g)
        probs.append(p * q * r)
    d = dit.Distribution(outcomes, probs)
    f = subvariable_factorization(d)
    assert f.exact
    assert f.types() == ["local", "local", "local", "wire"]
    assert f.hypergraph() == [(0,), (3,), (3,), (1, 2)]
    assert f.encodings[4] == {"k": ()}
    assert f.reconstruct().is_approx_equal(d)


def test_all_constant():
    """A point mass has no factors at all."""
    d = dit.Distribution(["ab"], [1.0])
    f = subvariable_factorization(d)
    assert len(f) == 0
    assert f.exact
    assert f.encodings == {0: {"a": ()}, 1: {"b": ()}}
    assert f.reconstruct().is_approx_equal(d)
    assert f.micro_distribution().outcome_length() == 0
    assert finest_independent_partition(d) == [[0], [1]]


def test_random_stays_whole():
    """A generic distribution has no factorization."""
    f = subvariable_factorization(dit.random_distribution(3, 4, rng=1))
    assert len(f) == 1
    assert f.types() == ["generic"]
    assert f.defect == 0.0


def test_rvs_and_names():
    """Coalesced variables and variable names are respected."""
    d = Xor()
    d.set_rv_names("XYZ")
    f = subvariable_factorization(d)
    assert f.variables == ("X", "Y", "Z")
    assert f.factors[0].labels == ("X.a", "Y.a", "Z.a")
    g = subvariable_factorization(dyadic, rvs=[[0, 1], [2]])
    assert g.types() == ["local", "wire", "wire"]


def test_micro_distribution():
    """The micro distribution is a relabeling of the original."""
    f = subvariable_factorization(_scramble(triadic, 7))
    micro = f.micro_distribution()
    assert micro.outcome_length() == 6
    assert np.isclose(shannon_entropy(micro), 3.0)
    assert micro.get_rv_names() == ("0.a", "0.b", "1.a", "1.b", "2.a", "2.b")


def test_table(monkeypatch):
    """The table lists every factor."""
    text = str(subvariable_factorization(dyadic))
    assert "3 factors" in text
    assert text.count("wire") == 3
    f = subvariable_factorization(triadic)
    monkeypatch.setitem(dit.ditParams, "repr.print", False)
    assert "Factorization" in repr(f)
    monkeypatch.setitem(dit.ditParams, "repr.print", True)
    assert "copy" in repr(f)


def test_speed():
    """A 4 x 4 x 4 table is searched exhaustively in well under a second."""
    subvariable_factorization(triadic)  # warm the grid cache
    start = time.perf_counter()
    subvariable_factorization(_scramble(dyadic, 1))
    assert time.perf_counter() - start < 0.5


def test_budget_and_method():
    """Exhaustive searches beyond the budget, and unknown methods, are refused."""
    with pytest.raises(ditException, match="budget"):
        subvariable_factorization(dyadic, method="exhaustive", budget=10)
    with pytest.raises(ditException, match="method"):
        subvariable_factorization(dyadic, method="magic")


@pytest.mark.parametrize(
    ("dist", "shape", "defect"),
    [(dyadic, WIRES, 0.0), (dyadic, LAYERS, 1.0), (triadic, WIRES, 2.0), (triadic, LAYERS, 0.0)],
)
def test_kronecker_defect_values(dist, shape, defect):
    """The defects verified in the review."""
    f = kronecker_defect(_scramble(dist, 5), shape)
    assert np.isclose(f.defect, defect)
    assert f.exact == (defect == 0.0)
    assert f.status == "minimum for shape"


def _brute_defect(dist, shape):
    """The minimum defect over all 24^3 relabelings, with a fixed bit split."""
    syms = np.array([[dist.alphabet[i].index(o[i]) for i in range(3)] for o in dist.outcomes])
    probs = np.asarray(dist.pmf)
    perms = np.array(list(permutations(range(4))))  # (24, 4)
    # bits[v][k, outcome, slot]: the value of slot (high, low) under the k-th relabeling of variable v
    bits = [np.stack([perms[:, syms[:, v]] // 2, perms[:, syms[:, v]] % 2], axis=-1) for v in range(3)]
    slot_of = []
    for v in range(3):
        slots = [f for f, s in enumerate(shape) if s[v] > 1]
        slot_of.append({f: k for k, f in enumerate(slots)})
    total = np.zeros((24, 24, 24))
    for f in range(len(shape)):
        vs = [v for v in range(3) if f in slot_of[v]]
        code = np.zeros([24] * len(vs) + [len(probs)], dtype=int)
        for axis, v in enumerate(vs):
            b = bits[v][:, :, slot_of[v][f]]
            shape_b = [1] * len(vs) + [len(probs)]
            shape_b[axis] = 24
            code = code * 2 + b.reshape(shape_b)
        onehot = (code[..., None] == np.arange(2 ** len(vs))).astype(float)
        p = (onehot * probs[:, None]).sum(axis=-2)
        h = -(np.where(p > 0, p * np.log2(np.where(p > 0, p, 1)), 0)).sum(axis=-1)
        expand = [slice(None) if v in vs else None for v in range(3)]
        total = total + h[tuple(expand)]
    return float(total.min() - shannon_entropy(dist))


@pytest.mark.parametrize("dist", [dyadic, triadic, dit.random_distribution(3, 4, rng=2)])
@pytest.mark.parametrize("shape", [WIRES, LAYERS, [(2, 2, 2), (2, 2, 1), (1, 1, 2)]])
def test_kronecker_defect_oracle(dist, shape):
    """The gauge-reduced search agrees with brute force over every relabeling."""
    assert np.isclose(kronecker_defect(dist, shape).defect, _brute_defect(dist, shape))


def test_kronecker_mixed_sizes():
    """An 8-symbol copy splits into a binary and a 4-ary wire."""
    d = dit.uniform([(i, i) for i in range(8)])
    f = kronecker_defect(d, [(2, 2), (4, 4)])
    assert np.isclose(f.defect, 0.0)
    assert f.types() == ["wire", "wire"]
    assert sorted(round(factor.entropy, 9) for factor in f.factors) == [1.0, 2.0]


def test_kronecker_defect_errors():
    """Malformed shapes are refused."""
    with pytest.raises(ditException, match="one size per variable"):
        kronecker_defect(dyadic, [(2, 2)])
    with pytest.raises(ditException, match="multiply"):
        kronecker_defect(dyadic, [(2, 2, 2)])


def test_kronecker_reconstruct():
    """An exact shaped factorization reconstructs the distribution."""
    f = kronecker_defect(triadic, LAYERS)
    assert f.reconstruct().is_approx_equal(triadic)
    g = kronecker_defect(dyadic, LAYERS)
    assert not g.reconstruct().is_approx_equal(dyadic)
    assert np.isclose(kullback_leibler_divergence(dyadic, g.reconstruct()), g.defect)

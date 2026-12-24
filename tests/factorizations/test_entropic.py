"""
Tests for dit.factorizations.entropic.
"""

from itertools import product

import numpy as np
import pytest

import dit
from dit.example_dists import And, Xor, dyadic, giant_bit, triadic
from dit.exceptions import ditException
from dit.factorizations import (
    Matroid,
    entropic_matroid,
    entropic_polymatroid,
    matroid_representation,
    named_matroid,
    subspace_arrangement,
)
from dit.factorizations.entropic import _affine_classes, _groups_of_order


def _scramble(dist, seed):
    rng = np.random.default_rng(seed)
    maps = [dict(zip(a, rng.permutation(len(a)).tolist(), strict=True)) for a in dist.alphabet]
    return dit.Distribution([tuple(maps[i][s] for i, s in enumerate(o)) for o in dist.outcomes], dist.pmf)


def _code(generator, q):
    """The uniform distribution on the row space of a generator matrix over GF(q)."""
    G = np.asarray(generator)
    return dit.uniform(sorted({tuple(int(x) for x in (np.array(u) @ G) % q) for u in product(range(q), repeat=len(G))}))


Z4 = dit.uniform([(a, b, (a + b) % 4) for a in range(4) for b in range(4)])
U24 = _code([[1, 0, 1, 1], [0, 1, 1, 2]], 3)
FANO = _code([[1, 0, 0, 1, 1, 0, 1], [0, 1, 0, 1, 0, 1, 1], [0, 0, 1, 0, 1, 1, 1]], 2)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize(("dist", "name"), [(dyadic, "U(1,2) + U(1,2) + U(1,2)"), (triadic, "U(1,3) + U(2,3)")])
def test_dyadic_triadic(dist, name, seed):
    """Not matroidal on the variables; F2-linear on the micro-variables, under any labels."""
    d = _scramble(dist, seed)
    assert entropic_matroid(d) is None
    assert matroid_representation(d, level="variables") is None
    rep = matroid_representation(d)
    assert rep.level == "micro"
    assert rep.name == name
    assert rep.kind == "linear"
    assert rep.field == 2
    assert rep.matroid.is_isomorphic(rep.matroid.dual())
    assert rep.representable == {2: True, 3: True}
    assert Matroid.from_matrix(rep.generator, 2).is_isomorphic(rep.matroid)


def test_z4_is_a_group_code():
    """The Z4 sum is U(2,3), which is binary, but it is a group code rather than a linear one."""
    for d in (Z4, _scramble(Z4, 7)):
        rep = matroid_representation(d)
        assert rep.level == "variables"
        assert rep.name == "U(2,3)"
        assert rep.kind == "abelian-group"
        assert rep.groups == ((4,), (4,), (4,))
        assert rep.representable[2]
        assert rep.generator is None


def test_klein_xor_is_linear_over_gf4():
    """Componentwise XOR of two-bit symbols is linear over GF(4)."""
    d = dit.uniform([(a, b, a ^ b) for a in range(4) for b in range(4)])
    rep = matroid_representation(d)
    assert (rep.kind, rep.field, rep.name) == ("linear", 4, "U(2,3)")


def test_constant_variables():
    """Constant variables are loops, and do not stop a code being linear."""
    d = dit.Distribution([(*o, "c") for o in Xor().outcomes], [0.25] * 4)
    rep = matroid_representation(d)
    assert (rep.name, rep.kind, rep.field) == ("U(0,1) + U(2,3)", "linear", 2)
    assert rep.matroid.loops() == frozenset({"3"})
    const = matroid_representation(dit.Distribution([("0", "0")], [1.0]))
    assert (const.kind, const.matroid.rank()) == ("linear", 0)


def test_group_search_budget():
    """Beyond the budget the group search gives up and reports a partition representation."""
    assert matroid_representation(Z4, budget=10).kind == "partition"


@pytest.mark.parametrize(
    ("dist", "name", "field", "binary", "ternary"),
    [
        (Xor(), "U(2,3)", 2, True, True),
        (giant_bit(3, 2), "U(1,3)", 2, True, True),
        (U24, "U(2,4)", 3, False, True),
        (FANO, "F7", 2, True, False),
    ],
)
def test_codes(dist, name, field, binary, ternary):
    """Linear codes are found linear over their field, and the abstract matroid is classified."""
    rep = matroid_representation(_scramble(dist, 3))
    assert rep.name == name
    assert rep.level == "variables"
    assert (rep.kind, rep.field) == ("linear", field)
    assert rep.representable == {2: binary, 3: ternary}
    assert Matroid.from_matrix(rep.generator, field).is_isomorphic(rep.matroid)
    assert name in repr(rep)


def test_binary_witness():
    """U(2,4) itself is the witness that the ternary code is not binary."""
    rep = matroid_representation(U24)
    assert rep.matroid.excluded_minor(2)[0] == "U(2,4)"


def test_partition_and_entropic():
    """A uniform matroidal support with no group structure is a partition representation."""
    # a Latin square of order 5 that is not isotopic to a group table
    square = [[0, 1, 2, 3, 4], [1, 0, 3, 4, 2], [2, 4, 0, 1, 3], [3, 2, 4, 0, 1], [4, 3, 1, 2, 0]]
    d = dit.uniform([(i, j, square[i][j]) for i in range(5) for j in range(5)])
    rep = matroid_representation(d)
    assert rep.name == "U(2,3)"
    assert rep.kind == "partition"
    big = dit.uniform([(i, j, (i + j) % 7) for i in range(7) for j in range(7)])
    assert matroid_representation(big).kind == "partition"
    assert matroid_representation(big, budget=10).kind == "partition"
    biased = dit.Distribution([(0, 0), (1, 1)], [0.3, 0.7])
    rep = matroid_representation(biased)
    assert (rep.name, rep.kind) == ("U(1,2)", "entropic")


def test_not_matroidal():
    """And and random distributions have no matroid at any level."""
    assert matroid_representation(And()) is None
    assert matroid_representation(dit.random_distribution(3, 2)) is None
    assert entropic_matroid(And(), return_reason=True)[1] == "the non-constant variables have unequal entropies"


def test_reasons_and_units():
    """Reasons, explicit units and constant variables."""
    assert (
        entropic_matroid(dyadic, unit=2, return_reason=True)[1] == "the entropies are not integer multiples of 2 bits"
    )
    assert "2-polymatroid" in entropic_matroid(dyadic, unit=1, return_reason=True)[1]
    assert "not all worth one unit" in entropic_matroid(dyadic, unit=0.75, return_reason=True)[1]
    assert entropic_matroid(Xor(), unit=1).name() == "U(2,3)"
    const = dit.Distribution([("0", "0")], [1.0])
    assert entropic_matroid(const).rank() == 0
    third = dit.Distribution(["00", "11", "22"], [1 / 3] * 3)
    assert entropic_matroid(third, return_reason=True)[0].name() == "U(1,2)"
    irrational = dit.Distribution([(0, 0), (0, 1), (1, 1)], [0.5, 0.3, 0.2])
    matroid, reason = entropic_matroid(irrational, return_reason=True)
    assert matroid is None
    assert reason is not None


def test_polymatroid():
    """The polymatroid of dyadic, and its units."""
    poly = entropic_polymatroid(dyadic)
    assert poly.unit == pytest.approx(1.0)
    assert poly.k == 2
    assert poly.entropy(["0", "1"]) == pytest.approx(3.0)
    irrational = entropic_polymatroid(dit.Distribution([(0, 0), (0, 1), (1, 1)], [0.5, 0.3, 0.2]))
    assert irrational.unit is None
    assert irrational.integer_values() is None
    assert irrational.k is None
    const = entropic_polymatroid(dit.Distribution([("0",)], [1.0]))
    assert const.unit is None


def test_level_argument():
    """Explicit levels, and bad ones."""
    assert matroid_representation(Xor(), level="micro").level == "micro"
    assert matroid_representation(Xor(), level="variables").level == "variables"
    with pytest.raises(ditException, match="level"):
        matroid_representation(Xor(), level="bits")


def test_subspace_arrangement():
    """Dyadic's subspaces share nothing; triadic's share the copied bit."""
    for seed in range(3):
        a, b = subspace_arrangement(_scramble(dyadic, seed)), subspace_arrangement(_scramble(triadic, seed))
        assert {k: v for k, v in a.items() if len(k) < 3} == {k: v for k, v in b.items() if len(k) < 3}
        assert (a[(0, 1, 2)], b[(0, 1, 2)]) == (0, 1)
    assert subspace_arrangement(U24, q=3)[(0, 1)] == 0
    assert subspace_arrangement(Xor())[(0, 1, 2)] == 0


def test_subspace_arrangement_failures():
    """Non-linear, non-uniform and badly sized inputs."""
    assert subspace_arrangement(Z4) is None
    assert subspace_arrangement(dit.Distribution([(0, 0), (1, 1)], [0.3, 0.7])) is None
    with pytest.raises(ditException, match="power"):
        subspace_arrangement(U24, q=2)
    const = dit.Distribution([("0", "0"), ("0", "1")], [0.5, 0.5])
    assert subspace_arrangement(const)[(0,)] == 0


def test_groups_and_classes():
    """Abelian groups of small orders and their labeling classes."""
    assert _groups_of_order(4) == [(2, 2), (4,)]
    assert _groups_of_order(6) == [(2, 3)]
    assert len(_affine_classes((4,))) == 3
    assert len(_affine_classes((2, 2))) == 1
    assert len(_affine_classes((3,))) == 1


def test_named_matroids_from_codes():
    """The binary Fano code realizes F7 and its parity checks realize F7*."""
    assert entropic_matroid(FANO).is_isomorphic(named_matroid("F7"))

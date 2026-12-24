"""
Tests for dit.factorizations.matroids.
"""

import numpy as np
import pytest

from dit.exceptions import ditException
from dit.factorizations import Matroid, named_matroid

NAMES = ["U(2,4)", "F7", "F7*", "M(K4)", "F7-"]


@pytest.mark.parametrize(
    ("name", "binary", "ternary"),
    [("U(2,4)", False, True), ("F7", True, False), ("F7*", True, False), ("M(K4)", True, True), ("F7-", False, True)],
)
def test_representability(name, binary, ternary):
    """Known representability of small matroids, with matrices that realize them."""
    M = named_matroid(name)
    assert M.name() == name
    for q, expected in ((2, binary), (3, ternary)):
        A = M.representation(q)
        assert (A is not None) == expected
        if A is not None:
            assert Matroid.from_matrix(A, q) == Matroid(range(M.n), M.ranks)
        witness = M.excluded_minor(q)
        assert (witness is None) == expected


def test_uniform_over_larger_fields():
    """U(2,5) needs a field with at least four elements."""
    M = named_matroid("U(2,5)")
    assert M.representation(3) is None
    assert Matroid.from_matrix(M.representation(5), 5) == M


def test_axioms():
    """Rank tables that break the axioms are refused."""
    with pytest.raises(ditException, match="empty set"):
        Matroid("a", [1, 1])
    with pytest.raises(ditException, match="changes the rank"):
        Matroid("a", [0, 2])
    with pytest.raises(ditException, match="submodular"):
        Matroid("ab", [0, 0, 0, 1])
    with pytest.raises(ditException, match="Expected 4"):
        Matroid("ab", [0, 1, 1])


def test_from_rank_function():
    """A rank function on label sets builds the same matroid."""
    M = Matroid.from_rank_function("abc", lambda s: min(len(s), 2))
    assert Matroid.uniform(2, 3).__class__("abc", Matroid.uniform(2, 3).ranks) == M
    assert M.rank({"a", "b"}) == 2
    assert M.rank() == 2


def test_structure_of_uniform():
    """Bases, circuits, flats, closure, loops and coloops of U(2,3) plus a loop and a coloop."""
    M = Matroid.from_rank_function("abcde", lambda s: min(len(s & set("abc")), 2) + ("e" in s))
    assert len(M.bases()) == 3
    assert {frozenset("abc"), frozenset("d")} <= set(M.circuits())
    assert M.loops() == frozenset("d")
    assert M.coloops() == frozenset("e")
    assert M.closure({"a"}) == frozenset("ad")
    assert frozenset("abcd") in M.flats()
    assert M.components() == [frozenset("abc"), frozenset("d"), frozenset("e")]
    assert not M.is_connected()


def test_minors_and_duality():
    """Deletion and contraction are dual, and U(2,4) is self-dual."""
    F = named_matroid("F7")
    for e in F.labels:
        assert F.delete([e]).dual() == F.dual().contract([e])
    U = named_matroid("U(2,4)")
    assert U.is_isomorphic(U.dual())
    assert U.restrict([0, 1, 2]).name() == "U(2,3)"


def test_direct_sum():
    """Direct sums, with clashing labels tagged."""
    U = Matroid.uniform(1, 2)
    S = U.direct_sum(U).direct_sum(Matroid.uniform(2, 3))
    assert S.name() == "U(1,2) + U(1,2) + U(2,3)"
    assert len(S.components()) == 3
    assert S.rank() == 4
    assert Matroid(["x"], [0, 1]).direct_sum(Matroid(["y"], [0, 0])).labels == ("x", "y")


def test_isomorphism():
    """Relabeled matroids are found isomorphic; different ones are not."""
    F = named_matroid("F7")
    perm = np.random.default_rng(0).permutation(7)
    G = Matroid.from_matrix(np.array([[1, 0, 0, 1, 1, 0, 1], [0, 1, 0, 1, 0, 1, 1], [0, 0, 1, 0, 1, 1, 1]])[:, perm], 2)
    mapping = F.isomorphism(G)
    assert mapping is not None
    for b in F.bases():
        assert frozenset(mapping[x] for x in b) in set(G.bases())
    assert not F.is_isomorphic(named_matroid("F7-"))
    assert not F.is_isomorphic(Matroid.uniform(3, 7))
    # same invariants per element class sizes but not isomorphic
    P = Matroid.from_rank_function(range(4), lambda s: min(len(s & {0, 1}), 1) + min(len(s & {2, 3}), 1))
    Q = Matroid.from_rank_function(range(4), lambda s: min(len(s & {0, 1, 2}), 1) + len(s & {3}))
    assert not P.is_isomorphic(Q)
    assert P != Q
    assert hash(P) == hash(Matroid(P.labels, P.ranks))


def test_find_minor():
    """Minors are found, and impossible ones are rejected at once."""
    U = named_matroid("U(2,4)")
    assert named_matroid("U(3,5)").find_minor(U) is not None
    assert U.find_minor(named_matroid("F7")) is None
    assert Matroid.uniform(1, 4).find_minor(Matroid.uniform(2, 2)) is None
    assert named_matroid("M(K4)").find_minor(U) is None


def test_unnamed_and_repr():
    """Matroids outside the library have no name."""
    M = Matroid.uniform(2, 3).direct_sum(Matroid.from_matrix([[1, 0, 1, 1, 0], [0, 1, 1, 0, 1]], 2))
    assert M.name() is None
    assert M.delete([(0, 0)]).rank() == 4
    W = Matroid.from_matrix([[1, 0, 1, 1, 0], [0, 1, 1, 0, 1]], 2)
    assert W.name() is None
    assert repr(W) == "<Matroid of rank 2 on 5 elements>"


def test_errors():
    """Bad names, fields and excluded-minor requests are refused."""
    with pytest.raises(ditException, match="Unknown"):
        named_matroid("P8")
    with pytest.raises(ditException, match="prime"):
        Matroid.uniform(1, 2).representation(4)
    with pytest.raises(ditException, match="GF"):
        Matroid.uniform(1, 2).excluded_minor(5)


def test_rank_zero():
    """A matroid of loops is represented by an empty matrix."""
    M = Matroid(range(2), [0, 0, 0, 0])
    A = M.representation(2)
    assert A.shape == (0, 2)
    assert M.is_representable(3)


def test_minor_skips_dependent_contractions():
    """Contracting a loop is never needed to find a minor."""
    M = Matroid(["loop"], [0, 0]).direct_sum(Matroid.uniform(2, 3))
    assert M.find_minor(Matroid.uniform(1, 2)) is not None

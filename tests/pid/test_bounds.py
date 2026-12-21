"""
Tests for dit.pid.bounds: intervals over the nonnegative decompositions, and forced overlap.
"""

from itertools import product

import numpy as np
import pytest

from dit import Distribution
from dit.exceptions import ditException
from dit.multivariate import coinformation, entropy
from dit.pid import (
    BOUND_PROPERTIES,
    PID_MMI,
    PID_WB,
    ForcedOverlap,
    Interval,
    PID_dep_b,
    PIDBounds,
    forced_overlap,
    hifi,
    pid_overlap,
    pid_overlaps,
    zero_overlap_conditions,
)
from dit.pid.bounds import _antichains, _conditions, _Lattice
from dit.pid.distributions import bivariates, trivariates
from dit.pid.pid import _lattice_of


def _uniform(outcomes):
    return Distribution([tuple(outcome) for outcome in outcomes], [1 / len(outcomes)] * len(outcomes))


def _random(n_sources, seed, concentration=1.0):
    rng = np.random.default_rng(seed)
    size = 2 ** (n_sources + 1)
    return Distribution.from_ndarray(rng.dirichlet(np.full(size, concentration)).reshape((2,) * (n_sources + 1)))


PARITY = _uniform([(a, b, c, a ^ b ^ c) for a, b, c in product((0, 1), repeat=3)])
NOISY_COPY = _uniform([(a, a ^ n, n, a) for a, n in product((0, 1), repeat=2)])

# arXiv:2611.08131, Appendix: f({i}) = 0 and f({1, 3}) = 0 (here 0-based), 1 on the other
# pairs and on every triple, and 2 on all four sources
APPENDIX_SET_FUNCTION = np.array([0.0] + [{1: 0.0, 2: 1.0, 3: 1.0, 4: 2.0}[bin(g).count("1")] for g in range(1, 16)])
APPENDIX_SET_FUNCTION[0b1010] = 0.0
FOUR = tuple((i,) for i in range(4))


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_lattice_matches_dit(n):
    """The bitmask lattice has the nodes of dit's redundancy lattice."""
    sources = tuple((i,) for i in range(n))
    assert set(_Lattice(sources).labels) == set(_lattice_of(sources)) if n > 1 else len(_antichains(1)) == 1


def test_lattice_sizes():
    """D(n) - 2 nodes, and the 2^n - 1 Shannon equations are independent."""
    assert [len(_antichains(n)) for n in (2, 3, 4, 5)] == [4, 18, 166, 7579]
    lattice = _Lattice(tuple((i,) for i in range(5)))
    assert np.linalg.matrix_rank(lattice.incidence) == 31


def test_lattice_composite_sources():
    """Groups of composite sources are labelled by their variables."""
    lattice = _Lattice(((0, 1), (2,)))
    assert set(lattice.labels) == {((2,), (0, 1)), ((0, 1),), ((2,),), ((0, 1, 2),)}


def test_lattice_indistinct_groups():
    with pytest.raises(ditException, match="distinct"):
        _Lattice(((0, 1), (1,), (0,)))


@pytest.mark.parametrize("name", sorted(bivariates))
def test_two_sources_segment(name):
    """For two sources every interval is the segment from Hi-Fi to MMI (Proposition 1)."""
    d = bivariates[name]
    bounds = PIDBounds(d)
    overlap = pid_overlap(PID_MMI(d))
    assert bounds.get_pi(((0,), (1,))) == pytest.approx(overlap.redundancy_bounds, abs=1e-9)
    assert bounds.get_pi(((0, 1),)) == pytest.approx(overlap.synergy_bounds, abs=1e-9)
    for source, unique in zip(((0,), (1,)), overlap.unique_bounds, strict=True):
        assert bounds.get_pi((source,)) == pytest.approx(unique, abs=1e-9)


@pytest.mark.parametrize("seed", range(4))
def test_extremes_three_sources(seed):
    """MMI attains the largest redundancy of every node and Hi-Fi the largest unique
    information of every source (Theorem 1); nonnegative measures lie inside."""
    d = _random(3, seed)
    bounds = PIDBounds(d)
    mmi, wb = PID_MMI(d), PID_WB(d)
    drivers = hifi(d)
    for node in bounds.nodes:
        atom, red = bounds.get_pi(node), bounds.get_red(node)
        assert red.upper == pytest.approx(mmi.get_red(node), abs=1e-9)
        assert red.lower <= mmi.get_red(node) + 1e-9
        for pid in (mmi, wb):
            assert atom.lower - 1e-8 <= pid.get_pi(node) <= atom.upper + 1e-8
    for i in range(3):
        assert bounds.get_pi(((i,),)).upper == pytest.approx(drivers[(i,)].unique, abs=1e-8)
    synergy = min(coinformation(d, [[i], [3]], [j for j in range(3) if j != i]) for i in range(3))
    assert bounds.get_pi(((0, 1, 2),)).upper == pytest.approx(synergy, abs=1e-8)


def test_extremes_four_sources():
    d = _random(4, 7)
    bounds = PIDBounds(d)
    drivers = hifi(d)
    for i in range(4):
        assert bounds.get_pi(((i,),)).upper == pytest.approx(drivers[(i,)].unique, abs=1e-8)
    mmi = PID_MMI(d)
    for node in bounds.nodes[:30]:
        assert bounds.get_red(node).upper == pytest.approx(mmi.get_red(node), abs=1e-9)


def test_five_sources():
    """Five sources are evaluated node by node."""
    d = _random(5, 3, concentration=0.5)
    bounds = PIDBounds(d)
    drivers = hifi(d)
    for i in range(5):
        assert bounds[((i,),)].upper == pytest.approx(drivers[(i,)].unique, abs=1e-8)
    assert bounds.get_red(((0,), (1,), (2,), (3,), (4,))).lower == pytest.approx(0.0, abs=1e-12)
    with pytest.warns(UserWarning, match="minutes"):
        bounds._warn_full_table()


def test_six_sources():
    d = _random(6, 0)
    with pytest.raises(ValueError, match="at most 5"):
        PIDBounds(d)


@pytest.mark.parametrize("seed", range(3))
def test_identity_target_zero_overlap(seed):
    """With an identity target and a nonnegative information diagram, the decomposition with
    zero overlap on every pair Hi-Fi examines is unique: the diagram (Proposition 9)."""
    rng = np.random.default_rng(seed)
    pmf = rng.dirichlet(np.ones(8)).reshape((2, 2, 2))
    while coinformation(Distribution.from_ndarray(pmf)) < 0:
        pmf = rng.dirichlet(np.ones(8)).reshape((2, 2, 2))
    sources = Distribution.from_ndarray(pmf)
    outcomes = [(*o, "".join(map(str, o))) for o in sources.outcomes]
    d = Distribution(outcomes, sources.pmf)
    bounds = PIDBounds(d, zero_overlap="hifi")
    assert bounds.feasible
    assert bounds.identified == frozenset(bounds.nodes)
    for i in range(3):
        j, k = (m for m in range(3) if m != i)
        assert bounds[((i,),)].lower == pytest.approx(entropy(d, [i], [j, k]), abs=1e-8)
        if i < j:
            assert bounds[((i,), (j,))].lower == pytest.approx(coinformation(d, [[i], [j]], [k]), abs=1e-8)
    assert bounds[((0,), (1,), (2,))].lower == pytest.approx(coinformation(d, [[0], [1], [2]]), abs=1e-8)


def test_identity_target_negative_diagram():
    """For Rauh et al.'s distribution, C(X0 : X1 : X2) = -1, so zero overlap is impossible."""
    bounds = PIDBounds(trivariates["xor cat"], zero_overlap="hifi")
    assert not bounds.feasible
    assert "No nonnegative decomposition" in str(bounds)
    with pytest.raises(ditException, match="No nonnegative decomposition"):
        bounds.get_pi(((0,), (1,)))


@pytest.mark.parametrize(
    "name, d, total, pair",
    [
        ("copy partner", trivariates["copy partner"], 1.0, ((0,), (1, 2))),
        ("xor cat", trivariates["xor cat"], 1.0, None),
        ("parity", PARITY, 0.0, None),
        ("noisy copy", NOISY_COPY, 0.0, None),
    ],
)
def test_forced_overlap(name, d, total, pair):
    """Examples 1 and 2 force a bit of overlap; parity and the noisy copy force none."""
    result = forced_overlap(d)
    assert isinstance(result, ForcedOverlap)
    assert result.total == pytest.approx(total, abs=1e-9)
    assert sum(result.overlaps.values()) == pytest.approx(total, abs=1e-9)
    assert len(result.overlaps) == 6
    if pair is not None:
        assert result.overlaps[pair] == pytest.approx(1.0, abs=1e-9)
    assert min(result.witness.values()) > 0


def test_forced_overlap_given_pairs():
    """On a single pair of Example 1 the overlap can vanish, except on the forced one."""
    d = trivariates["copy partner"]
    assert forced_overlap(d, pairs=[((0,), (1,))]).total == pytest.approx(0.0, abs=1e-9)
    assert forced_overlap(d, pairs=[((0,), (1, 2))]).total == pytest.approx(1.0, abs=1e-9)
    with pytest.raises(ditException, match="disjoint"):
        forced_overlap(d, pairs=[((0, 1), (1, 2))])


@pytest.mark.parametrize("seed", range(24))
def test_conditions_decide_three_sources(seed):
    """For three sources, zero overlap on all six pairs is possible exactly when no condition
    (M) or (S) is violated (Theorem 2)."""
    d = _random(3, 100 + seed, concentration=0.4)
    violations = zero_overlap_conditions(d)
    bounds = PIDBounds(d, zero_overlap="hifi")
    assert bounds.feasible == (not violations)
    assert (forced_overlap(d).total <= 1e-9) == (not violations)
    if violations:
        # every condition is a valid lower bound on the forced overlap
        assert forced_overlap(d).total >= max(v.amount for v in violations) - 1e-9


def test_conditions_examples():
    """Example 1 violates (M), Example 2 violates (S)."""
    (copy,) = zero_overlap_conditions(trivariates["copy partner"])
    assert copy.condition == "M"
    assert copy.pairs == (((0,), (1, 2)),)
    assert copy.amount == pytest.approx(1.0)
    rauh = zero_overlap_conditions(trivariates["xor cat"])
    assert {v.condition for v in rauh} == {"S"}
    assert all(v.amount == pytest.approx(1.0) for v in rauh)
    assert zero_overlap_conditions(bivariates["and"]) == ()


def test_appendix_set_function():
    """A four-source set function that satisfies (M) and (S) yet forces two bits of overlap
    over all 25 pairs, while zero overlap on the 22 pairs Hi-Fi examines is possible."""
    assert _conditions(APPENDIX_SET_FUNCTION, FOUR, 1.0, 1e-9) == ()
    bounds = PIDBounds._from_informations(APPENDIX_SET_FUNCTION, FOUR)
    assert bounds._forced_overlap("all").total == pytest.approx(2.0, abs=1e-9)
    assert bounds._forced_overlap("hifi").total == pytest.approx(0.0, abs=1e-9)
    assert PIDBounds._from_informations(APPENDIX_SET_FUNCTION, FOUR, zero_overlap="hifi").feasible
    assert not PIDBounds._from_informations(APPENDIX_SET_FUNCTION, FOUR, zero_overlap="all").feasible


def test_fixed():
    """Fixing a redundancy narrows the other intervals; an impossible value is infeasible."""
    d = bivariates["and"]
    bounds = PIDBounds(d, fixed={((0,), (1,)): 0.1})
    assert bounds.get_red(((0,), (1,))) == pytest.approx((0.1, 0.1))
    assert bounds.get_pi(((0, 1),)) == pytest.approx((0.1 + 0.188722, 0.1 + 0.188722), abs=1e-6)
    assert not PIDBounds(d, fixed={((0,), (1,)): 0.5}).feasible


def test_zero_overlap_two_sources_is_hifi():
    """With zero overlap the two-source decomposition is Hi-Fi's."""
    bounds = PIDBounds(bivariates["and"], zero_overlap="all")
    assert bounds.identified == frozenset(bounds.nodes)
    assert bounds[((0,), (1,))] == pytest.approx((0.0, 0.0), abs=1e-9)
    assert bounds.get_red(((0,), (1,))) == pytest.approx((0.0, 0.0), abs=1e-9)


def test_positions():
    """MMI sits at the upper end of the redundancy interval of two sources, and atoms that
    every decomposition shares have no position."""
    d = bivariates["and"]
    bounds = PIDBounds(d)
    positions = bounds.positions(PID_MMI(d))
    assert positions[((0,), (1,))] == pytest.approx(1.0)
    assert positions[((0,),)] == pytest.approx(0.0)
    assert np.isnan(PIDBounds(bivariates["redundant"]).positions(PID_MMI(bivariates["redundant"]))[((0,), (1,))])


def test_interval():
    interval = Interval(0.25, 1.0)
    assert interval.width == pytest.approx(0.75)
    assert interval == (0.25, 1.0)


def test_units():
    reference = PIDBounds(bivariates["and"])
    scaled = PIDBounds(bivariates["and"].copy(base="e"))
    assert scaled[((0, 1),)] == pytest.approx(tuple(v * np.log(2) for v in reference[((0, 1),)]))
    assert scaled.get_red(((0,),)).lower == pytest.approx(reference.get_red(((0,),)).lower * np.log(2))
    assert forced_overlap(trivariates["copy partner"].copy(base="e")).total == pytest.approx(np.log(2))


def test_table():
    table = PIDBounds(bivariates["and"]).to_string()
    assert "{0}{1}" in table
    assert "0.3113" in table


def test_unknown_node():
    with pytest.raises(ditException, match="not a node"):
        PIDBounds(bivariates["and"]).get_pi(((0,), (2,)))


def test_symbolic():
    sympy = pytest.importorskip("sympy")
    p = sympy.Symbol("p", positive=True)
    with pytest.raises(NotImplementedError, match="symbolic"):
        PIDBounds(Distribution(["000", "111"], [p, 1 - p]))


def test_pid_overlaps_mmi():
    """MMI has the largest overlap on every pair at once (Theorem 1(i))."""
    for name in ("anddup", "sum", "copy partner"):
        overlaps = pid_overlaps(PID_MMI(trivariates[name]), pairs="all")
        assert len(overlaps) == 6
        for overlap in overlaps.values():
            assert overlap.delta == pytest.approx(overlap.delta_max, abs=1e-9)


def test_pid_overlap_pair_two_sources():
    """For two sources the pair of the sources gives the default."""
    pid = PID_MMI(bivariates["and"])
    assert pid_overlap(pid, pair=((0,), (1,))) == pid_overlap(pid)


def test_pid_overlap_pair_errors():
    pid = PID_MMI(trivariates["anddup"])
    with pytest.raises(ValueError, match="two sources, or a pair"):
        pid_overlap(pid)
    with pytest.raises(ValueError, match="disjoint groups"):
        pid_overlap(pid, pair=((0, 1), (1, 2)))
    with pytest.raises(ValueError, match="disjoint groups"):
        pid_overlap(pid, pair=((0,), (0, 1)))
    with pytest.raises(TypeError, match="target"):
        pid_overlaps(object())


def test_pid_overlap_pair_requires_finite_consistent():
    pid = PID_MMI(trivariates["anddup"])
    pid._reds[((0,), (1,))] = np.nan
    with pytest.raises(ValueError, match="finite"):
        pid_overlap(pid, pair=((0,), (1,)))
    with pytest.raises(ValueError, match="consistent"):
        pid_overlap(PID_dep_b(bivariates["simple"], pis={((0, 1),): 0.0}), pair=((0,), (1,)))


def test_bad_pairs():
    d = trivariates["copy partner"]
    with pytest.raises(ValueError, match="kind of pairs"):
        forced_overlap(d, pairs="some")
    with pytest.raises(ditException, match="disjoint groups"):
        forced_overlap(d, pairs=[((0,), (5,))])
    with pytest.raises(ditException, match="disjoint groups"):
        forced_overlap(d, pairs=[((0,), (1,), (2,))])


def test_cached_intervals():
    bounds = PIDBounds(trivariates["anddup"])
    node = ((0,), (1,))
    assert bounds.get_red(node) is bounds.get_red(node)
    assert bounds.get_pi(node) is bounds[node]


# ---------------------------------------------------------------------------
# Property-driven PIDBounds
# ---------------------------------------------------------------------------


def _assert_minimal_conflict(dist, conflict, *, sources=None, target=None, fixed=None, zero_overlap=None):
    """Verify `conflict` is infeasible and every proper subset omitting one property is feasible."""
    assert not PIDBounds(dist, sources, target, properties=conflict, fixed=fixed, zero_overlap=zero_overlap).feasible
    for i in range(len(conflict)):
        reduced = conflict[:i] + conflict[i + 1 :]
        assert PIDBounds(dist, sources, target, properties=reduced, fixed=fixed, zero_overlap=zero_overlap).feasible


def test_property_normalization_and_errors():
    d = bivariates["and"]
    assert PIDBounds(d).properties == ("SR", "LP")
    assert PIDBounds(d, properties="SR").properties == ("SR",)
    assert PIDBounds(d, properties=["self_redundancy", "local_positivity", "SR"]).properties == ("SR", "LP")
    assert PIDBounds(d, properties=("SR", "TCR")).properties == ("SR", "TC")
    assert "TC" in BOUND_PROPERTIES and "SCR" in BOUND_PROPERTIES
    with pytest.raises(ValueError, match="single-distribution LP constraint"):
        PIDBounds(d, properties=("SR", "CO"))
    with pytest.raises(ValueError, match="single-distribution LP constraint"):
        PIDBounds(d, properties=("SR", "AD"))
    with pytest.raises(ValueError, match="unknown property"):
        PIDBounds(d, properties=("SR", "NOT_A_PROP"))


def test_property_lb_tightens_rdn_xor():
    """LB pins R >= I(meet : Y) = 1 on 'rdn xor', identifying every atom."""
    d = bivariates["rdn xor"]
    unconstrained = PIDBounds(d)
    assert unconstrained[((0,), (1,))].width > 0.5
    bounds = PIDBounds(d, properties=("SR", "LP", "LB"))
    assert bounds.feasible
    assert bounds.identified == frozenset(bounds.nodes)
    assert bounds[((0,), (1,))] == pytest.approx((1.0, 1.0), abs=1e-9)
    assert bounds[((0,),)] == pytest.approx((0.0, 0.0), abs=1e-9)
    assert bounds[((1,),)] == pytest.approx((0.0, 0.0), abs=1e-9)
    assert bounds[((0, 1),)] == pytest.approx((1.0, 1.0), abs=1e-9)


def test_property_id_and_rauh_impossibility():
    """ID pins two-source copy targets and detects Rauh's 3-source impossibility."""
    # Two-source correlated copy: I_cap({0}{1} : (X0, X1)) = I(X0 : X1)
    copy_corr = Distribution(
        [(0, 0, 0, 0), (0, 1, 0, 1), (1, 0, 1, 0), (1, 1, 1, 1)],
        [0.4, 0.1, 0.1, 0.4],
    )
    b = PIDBounds(copy_corr, sources=[[0], [1]], target=[2, 3], properties=("SR", "LP", "ID"))
    expected = coinformation(copy_corr, [[0], [1]])
    assert b.feasible
    assert b[((0,), (1,))] == pytest.approx((expected, expected), abs=1e-9)

    # Rauh's 3-source counterexample: LP + ID is infeasible
    d = trivariates["xor cat"]
    rauh = PIDBounds(d, properties=("SR", "LP", "ID", "S0"))
    assert not rauh.feasible
    conflict = rauh.conflict()
    assert conflict == ("LP", "ID")
    _assert_minimal_conflict(d, conflict)

    # With IID (independent pairs only), SR + LP + IID is also infeasible
    rauh_iid = PIDBounds(d, properties=("SR", "LP", "IID"))
    assert not rauh_iid.feasible
    _assert_minimal_conflict(d, rauh_iid.conflict())


def test_property_scr_gutknecht_impossibility():
    """SCR + LP + SR is infeasible on Gutknecht's 'max min', but GP + M0 + SCR is feasible."""
    d = trivariates["max min"]
    bounds = PIDBounds(d, properties=("SR", "LP", "SCR", "S0"))
    assert not bounds.feasible
    conflict = bounds.conflict()
    assert conflict == ("SR", "LP", "SCR")
    _assert_minimal_conflict(d, conflict)

    # Dropping LP allows negative atoms while keeping redundancies nonnegative & monotone
    signed = PIDBounds(d, properties=("SR", "GP", "M0", "SCR"))
    assert signed.feasible
    assert signed.conflict() is None
    assert signed.get_red(((0, 2), (1, 2))) == pytest.approx((0.0, 0.0), abs=1e-9)


def test_property_tc_recursive_and_impossibility():
    """TC/TCR recurses over multi-variable targets and detects SR + LP + TC impossibility."""
    # 2-variable target: feasible
    and_xor = Distribution([(a, b, a & b, a ^ b) for a, b in product((0, 1), repeat=2)], [0.25] * 4)
    b2 = PIDBounds(and_xor, sources=[[0], [1]], target=[2, 3], properties=("SR", "LP", "TCR"))
    assert b2.feasible
    assert b2.witness() is not None

    # 3-variable target T = (X0, X1, X0 xor X1): SR + LP + TC is infeasible
    copy_xor = Distribution([(a, b, a, b, a ^ b) for a, b in product((0, 1), repeat=2)], [0.25] * 4)
    b3 = PIDBounds(copy_xor, sources=[[0], [1]], target=[2, 3, 4], properties=("SR", "LP", "TC"))
    assert not b3.feasible
    conflict = b3.conflict()
    assert conflict == ("SR", "LP", "TC")
    _assert_minimal_conflict(copy_xor, conflict, sources=[[0], [1]], target=[2, 3, 4])


def test_property_tm_and_iid():
    """TM recurses on sub-targets, and TM + IID forces R = 0 on deterministic functions of indep. sources."""
    b_and = PIDBounds(bivariates["and"], properties=("SR", "LP", "TM", "IID"))
    assert b_and.feasible
    assert b_and[((0,), (1,))] == pytest.approx((0.0, 0.0), abs=1e-9)

    copy_xor = Distribution([(a, b, a, b, a ^ b) for a, b in product((0, 1), repeat=2)], [0.25] * 4)
    b_tm = PIDBounds(copy_xor, sources=[[0], [1]], target=[2, 3, 4], properties=("SR", "LP", "TM"))
    assert b_tm.feasible


def test_property_bp_strict_and_s1_impossibility():
    """BP enforces strict positivity of unique info for non-inferior sources and conflicts with S1 on 'sum'."""
    # X0 = (a, b), X1 = a, T = (a, b): X1 <= X0, X0 not <= X1
    asym = Distribution([(a, b, a, a, b) for a, b in product((0, 1), repeat=2)], [0.25] * 4)
    b = PIDBounds(asym, sources=[[0, 1], [2]], target=[3, 4], properties=("SR", "LP", "BP"))
    assert b.feasible
    w = b.witness()
    assert w[((0, 1),)] > 0.0
    assert w[((2,),)] == pytest.approx(0.0, abs=1e-9)

    # Forcing pi({0}) = 0 via fixed redundancy violates BP's strict inequality
    # On 'rdn xor', neither source is Blackwell inferior to the other; fixing R = 1 forces U_0 = U_1 = 0
    # Actually on 'xor' (T = X0 ^ X1), neither source has any MI with T, so both are Blackwell equivalent.
    # On asymmetric partial noise: X0 = a, X1 = b, T = (a, b): neither is inferior, so both U_i > 0.
    indep_copy = Distribution([(a, b, a, b) for a, b in product((0, 1), repeat=2)], [0.25] * 4)
    b_ok = PIDBounds(indep_copy, sources=[[0], [1]], target=[2, 3], properties=("SR", "LP", "BP"))
    assert b_ok.feasible
    w_ok = b_ok.witness()
    assert w_ok[((0,),)] > 0.0 and w_ok[((1,),)] > 0.0
    # Fixing R = 1.0 forces U_0 = U_1 = 0, violating BP's strict inequalities
    b_bad = PIDBounds(
        indep_copy, sources=[[0], [1]], target=[2, 3], properties=("SR", "LP", "BP"), fixed={((0,), (1,)): 1.0}
    )
    assert not b_bad.feasible

    # BP + S1 + SR is infeasible on 'sum'
    d_sum = bivariates["sum"]
    b_sum = PIDBounds(d_sum, properties=("SR", "LP", "BP", "S1"))
    assert not b_sum.feasible
    conflict = b_sum.conflict()
    assert conflict == ("SR", "BP", "S1")
    _assert_minimal_conflict(d_sum, conflict)


def test_property_s0_symmetry():
    """S0 equates symmetric atoms on a permutation-invariant 3-source distribution."""
    # Symmetric 3-source AND gate
    and3 = Distribution([(a, b, c, a & b & c) for a, b, c in product((0, 1), repeat=3)], [1 / 8] * 8)
    b_sym = PIDBounds(and3, properties=("SR", "LP", "S0"))
    assert b_sym.feasible
    w = b_sym.witness()
    assert w[((0,),)] == pytest.approx(w[((1,),)], abs=1e-9)
    assert w[((1,),)] == pytest.approx(w[((2,),)], abs=1e-9)
    assert w[((0,), (1,))] == pytest.approx(w[((0,), (2,))], abs=1e-9)
    assert b_sym[((0,),)].upper <= PIDBounds(and3)[((0,),)].upper + 1e-9


def test_property_se_without_lp():
    """SE enforces I_cap(beta) = I_cap(beta \\ {B}) when A is a function of B, even without LP."""
    # X0 = a, X1 = (a, b), T = a & b -> X0 is a function of X1, so I_cap({0}{1}) = I_cap({0}) = I(X0 : T)
    d = Distribution([(a, a, b, a & b) for a, b in product((0, 1), repeat=2)], [0.25] * 4)
    b = PIDBounds(d, sources=[[0], [1, 2]], target=[3], properties=("SR", "SE"))
    assert b.feasible
    mi0 = coinformation(d, [[0], [3]])
    assert b.get_red(((0,), (1, 2))) == pytest.approx((mi0, mi0), abs=1e-9)


def test_property_te_and_m1():
    """TE and M1 work for <= 4 sources and raise ValueError for 5 sources."""
    b_m1 = PIDBounds(bivariates["and"], properties=("SR", "LP", "M1"))
    assert b_m1.feasible
    b_te = PIDBounds(trivariates["anddup"], properties=("SR", "LP", "TE"))
    assert b_te.feasible
    with pytest.raises(ValueError, match="at most 5 sources"):
        PIDBounds(_random(5, 0), properties=("SR", "LP", "TE"))


def test_property_assumption_star():
    """Assumption (*) rules out zero overlap on AND (where Hi-Fi violates (*))."""
    d = bivariates["and"]
    b_star = PIDBounds(d, properties=("SR", "LP", "*"))
    assert b_star.feasible
    assert b_star[((0,), (1,))].lower > 0.0
    b_conflict = PIDBounds(d, properties=("SR", "LP", "*"), zero_overlap="all")
    assert not b_conflict.feasible
    _assert_minimal_conflict(d, b_conflict.conflict(), zero_overlap="all")


def test_property_lp0_lp1_gp_m0_and_unbounded():
    """LP0/LP1 scope to n=2 / n>=3; omitting LP can yield negative or unbounded intervals."""
    d2 = bivariates["and"]
    d3 = trivariates["anddup"]

    # SR only is unbounded
    b_sr = PIDBounds(d2, properties=("SR",))
    assert b_sr.feasible
    assert b_sr[((0,), (1,))] == Interval(-np.inf, np.inf)
    assert np.isnan(b_sr.positions(PID_MMI(d2))[((0,), (1,))])
    assert "PID bounds (SR)" in str(b_sr)

    # Empty properties: completely unconstrained
    b_empty = PIDBounds(d2, properties=())
    assert b_empty.feasible
    assert b_empty.get_red(((0,),)) == Interval(-np.inf, np.inf)
    assert "unconstrained" in str(b_empty)

    # GP + M0 without LP bounds redundancies to [0, min(I_i)]
    b_signed = PIDBounds(d2, properties=("SR", "GP", "M0"))
    assert b_signed.feasible
    mi0 = coinformation(d2, [[0], [2]])
    assert b_signed.get_red(((0,), (1,))) == pytest.approx((0.0, mi0), abs=1e-9)

    # LP1 does not constrain 2 sources; LP0 does not constrain 3 sources
    assert PIDBounds(d2, properties=("SR", "LP1"))[((0,), (1,))] == Interval(-np.inf, np.inf)
    assert PIDBounds(d3, properties=("SR", "LP0"))[((0,), (1,), (2,))] == Interval(-np.inf, np.inf)


def test_witness_and_conflict_edge_cases():
    """witness() respects units and raises when infeasible; conflict() handles fixed-only infeasibility."""
    d_nats = bivariates["and"].copy(base="e")
    b = PIDBounds(d_nats, properties=("SR", "LP"))
    w = b.witness()
    assert b.conflict() is None
    assert sum(w.values()) == pytest.approx(coinformation(d_nats, [[0, 1], [2]]), abs=1e-9)
    assert all(v >= -1e-12 for v in w.values())

    # Fixed constraint contradicting itself without any properties -> empty conflict ()
    b_infeas = PIDBounds(bivariates["and"], properties=("SR",), fixed={((0,),): 99.0})
    assert not b_infeas.feasible
    assert b_infeas.conflict() == ("SR",)
    assert "No decomposition satisfies" in str(b_infeas)
    with pytest.raises(ditException, match="No decomposition satisfies"):
        b_infeas.witness()

    # Contradictory fixed + zero_overlap is infeasible even with properties=()
    b_empty_conflict = PIDBounds(
        bivariates["and"], properties=("SR", "LP"), fixed={((0,), (1,)): 0.5}, zero_overlap="all"
    )
    assert not b_empty_conflict.feasible
    assert b_empty_conflict.conflict() == ()


def test_property_coverage_edge_cases():
    """Cover 1-source S0, non-deterministic target ID, and 4-var target TC deduplication."""
    # 1-source S0
    d1 = Distribution(["00", "11"], [0.5, 0.5])
    assert PIDBounds(d1, sources=[[0]], target=[1], properties=("SR", "LP", "S0")).feasible

    # Non-deterministic target with ID (H(Y | X0, X1) > 0)
    d_noisy = Distribution(["000", "001", "110", "111"], [0.4, 0.1, 0.1, 0.4])
    assert PIDBounds(d_noisy, properties=("SR", "LP", "ID")).feasible

    # 4-variable target TC reaches the same 2-var conditional via two peel orders
    d4 = Distribution([(a, b, a, b, a, b) for a, b in product((0, 1), repeat=2)], [0.25] * 4)
    assert PIDBounds(d4, sources=[[0], [1]], target=[2, 3, 4, 5], properties=("SR", "LP", "TC")).feasible


def test_from_informations_properties():
    """_from_informations accepts set-function properties and rejects distribution-only ones."""
    b = PIDBounds._from_informations(APPENDIX_SET_FUNCTION, FOUR, properties=("SR", "GP", "M0"))
    assert b.feasible
    with pytest.raises(ValueError, match="require a distribution"):
        PIDBounds._from_informations(APPENDIX_SET_FUNCTION, FOUR, properties=("SR", "LB"))

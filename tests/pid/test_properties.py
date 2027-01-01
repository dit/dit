"""
Tests for dit.pid.properties.
"""

from itertools import product

import numpy as np
import pytest
from hypothesis import given, settings

from dit import Distribution
from dit.multivariate.secret_key_agreement import intrinsic_mutual_information, one_way_skar
from dit.multivariate.secret_key_agreement.two_way_skar import two_way_skar_bounds
from dit.pid import (
    PID_BROJA,
    PID_CCS,
    PID_CI,
    PID_CT,
    PID_GH,
    PID_GK,
    PID_IG,
    PID_LN,
    PID_MMI,
    PID_PM,
    PID_PR,
    PID_RAV,
    PID_RDR,
    PID_RR,
    PID_SX,
    PID_WB,
    PID_Deg,
    PID_Delta,
    PID_dep,
    PID_Do,
    PID_HiFi,
    PID_Prec,
    PID_Proj,
    PID_SKAR_tw_UI,
)
from dit.pid import measures as pid_measures
from dit.pid.distributions import bivariates, trivariates
from dit.pid.helpers import property_table
from dit.pid.measures import __all_pids
from dit.pid.properties import (
    _CLAIMS,
    _DISJUNCTION_COPIES,
    PROPERTIES,
    PropertyReport,
    _copy_redundancy,
    _disjunction_information,
    claims_for,
)
from dit.shannon import mutual_information
from dit.utils.testing import distributions

# correlated sources, and a target copying both
COPY = Distribution(
    [("0", "0", "0", "0"), ("0", "1", "0", "1"), ("1", "0", "1", "0"), ("1", "1", "1", "1")], [0.4, 0.1, 0.1, 0.4]
)
# independent sources, and the target (X0 and X1, X0 xor X1)
AND_XOR = Distribution([(a, b, str(int(a) & int(b)), str(int(a) ^ int(b))) for a in "01" for b in "01"], [1 / 4] * 4)
# identical sources, and a noisy copy of them
SAME = Distribution([("0", "0", "0"), ("0", "0", "1"), ("1", "1", "0"), ("1", "1", "1")], [0.4, 0.1, 0.1, 0.4])
# S2 decides which of S0, S1 copies the target (gutknecht2026partial)
MAX_MIN = trivariates["max min"]


def test_check_truthiness():
    """
    A check is truthy exactly when the property holds.
    """
    check = PID_WB(bivariates["and"]).check("SR")
    assert check
    assert check.holds is True
    assert check.tested == 3
    assert not check.violations


@pytest.mark.parametrize("name", ["SCR", "scr", "source_chain_rule", "source chain rule", "Source-Chain-Rule"])
def test_aliases(name):
    """
    Properties can be given by key or by name.
    """
    assert PID_SX(MAX_MIN).check(name).key == "SCR"


def test_unknown_property():
    """
    Unknown properties are rejected.
    """
    with pytest.raises(ValueError, match="unknown property"):
        PID_WB(bivariates["and"]).check("XYZ")


@pytest.mark.parametrize("key", ["CO", "DI"])
def test_uncheckable(key):
    """
    Continuity and differentiability cannot be checked on one distribution.
    """
    check = PID_WB(bivariates["and"]).check(key)
    assert check.holds is None
    assert not check


def test_check_str():
    """
    The string form of a check lists its violations.
    """
    text = str(PID_WB(MAX_MIN).check("SCR"))
    assert "fails" in text
    assert "{0:2}{1:2}" in text


def test_report():
    """
    A report checks every property, next to the claims for the measure.
    """
    report = PID_WB(bivariates["and"]).check_properties()
    assert isinstance(report, PropertyReport)
    assert len(report) == len(PROPERTIES)
    assert report["self_redundancy"]
    assert report["IID"].holds is False
    text = str(report)
    assert "Properties of I_min" in text
    assert "SCR" in text


def test_report_subset():
    """
    A report can be restricted to some properties.
    """
    report = PID_SX(MAX_MIN).check_properties(props=["SCR", "LP"])
    assert [check.key for check in report] == ["SCR", "LP"]
    assert report["SCR"]
    assert not report["LP"]


def test_report_two_source_claims():
    """
    The claims for a two-source measure do not cover a decomposition of three sources.
    """
    report = PID_RR(MAX_MIN).check_properties(props=["SR"])
    assert "claims concern two sources" in report.title


def test_report_two_source_measure():
    """
    I_dep is defined for two sources, and dit fills a lattice of three from its unique
    informations. That is not monotone on 'max min', but Table 5's monotonicity concerns
    two sources.
    """
    report = PID_dep(MAX_MIN).check_properties(props=["M0"])
    assert not report["M0"]
    assert "claims concern two sources" in report.title
    assert "claims concern two sources" not in PID_CT(MAX_MIN).check_properties(props=["SR"]).title
    assert "claims concern two sources" not in PID_Prec(MAX_MIN).check_properties(props=["SR"]).title


def test_scr_counterexample():
    """
    I_min violates the source chain rule on the counterexample of Gutknecht (2026).
    """
    check = PID_WB(MAX_MIN).check("SCR")
    assert not check
    assert check.max_violation == pytest.approx(0.5)
    assert check.violations[0].lhs == pytest.approx(0.5)
    assert check.violations[0].rhs == pytest.approx(0.0)


@pytest.mark.parametrize("pid", [PID_SX, PID_PM, PID_GK])
def test_scr_holds(pid):
    """
    I_sx, I_pm, and I_wedge satisfy the source chain rule.
    """
    assert pid(MAX_MIN).check("SCR", atol=1e-9)
    rng = np.random.default_rng(0)
    outcomes = [f"{a}{b}{c}{t}" for a in "01" for b in "01" for c in "01" for t in "01"]
    for _ in range(5):
        k = rng.integers(5, 17)
        d = Distribution(list(rng.choice(outcomes, size=k, replace=False)), rng.dirichlet(np.ones(k)))
        assert pid(d).check("SCR", atol=1e-9)


@pytest.mark.parametrize("pid", [PID_Prec, PID_Deg])
def test_scr_prec(pid):
    """
    I_prec fails the source chain rule on the counterexample, where it also has a negative atom.
    """
    pid = pid(MAX_MIN)
    assert pid.check("SCR").max_violation == pytest.approx(0.5)
    assert not pid.check("LP1")


def test_rdr_degenerate_conditionals():
    """
    I_rdr handles the constant sources and targets of conditional decompositions.
    """
    assert PID_RDR(AND_XOR, [[0], [1]], [2, 3]).check("TC")
    assert not PID_RDR(MAX_MIN).check("SCR")


def test_gh_monotonicity():
    """
    I_GH violates weak monotonicity with three sources: adding the source {1:2}, which
    contains {1}, lowers the redundancy of {0}{1}.
    """
    check = PID_GH(MAX_MIN).check("M0")
    assert not check
    violation = next(v for v in check.violations if v.where == "I_cap({0}{1}) <= I_cap({0}{1:2})")
    assert violation.lhs == pytest.approx(0.0817, abs=1e-4)
    assert violation.rhs == pytest.approx(0.0488, abs=1e-4)
    assert PID_GH._measure(MAX_MIN, ((0,), (1,), (1, 2)), (3,)) == pytest.approx(0.0, abs=1e-9)
    assert str(PID_GH.claims()["M0"]) == "✗!"
    assert str(PID_GH.claims()["M1"]) == "✗!"


def test_ln_degenerate_conditionals():
    """
    I_ln handles the constant targets of conditional decompositions.
    """
    assert PID_LN(AND_XOR, [[0], [1]], [2, 3], rng=0).check("TC")


def test_scr_context():
    """
    A single context can be checked.
    """
    pid = PID_WB(MAX_MIN)
    check = pid.check("SCR", context=[2])
    assert not check
    assert check.tested == 4
    with pytest.raises(ValueError, match="not one of the sources"):
        pid.check("SCR", context=[3])


def test_scr_two_sources():
    """
    The source chain rule has no content for two sources.
    """
    check = PID_WB(bivariates["and"]).check("SCR")
    assert check.holds is True
    assert check.tested == 0


@pytest.mark.parametrize("pid", [PID_SX, PID_PM])
def test_tc_holds(pid):
    """
    The pointwise measures satisfy the target chain rule.
    """
    assert pid(AND_XOR, [[0], [1]], [2, 3]).check("TC", atol=1e-9)
    assert pid(COPY, [[0], [1]], [2, 3]).check("TC", atol=1e-9)


def test_tc_fails():
    """
    I_mmi violates the target chain rule.
    """
    assert not PID_MMI(COPY, [[0], [1]], [2, 3]).check("TC")


def test_tc_split():
    """
    The target can be split in other ways.
    """
    pid = PID_SX(AND_XOR, [[0], [1]], [2, 3])
    assert pid.check("TC", split=([3], [2]), atol=1e-9)
    with pytest.raises(ValueError, match="does not partition"):
        pid.check("TC", split=([2], [0]))


def test_target_univariate():
    """
    The target chain rule and target monotonicity need a target of several variables.
    """
    pid = PID_WB(bivariates["and"])
    assert pid.check("TC").holds is None
    assert pid.check("TM").holds is None


def test_tm():
    """
    I_mmi satisfies target monotonicity; I_ccs does not.
    """
    assert PID_MMI(AND_XOR, [[0], [1]], [2, 3]).check("TM")
    assert not PID_CCS(AND_XOR, [[0], [1]], [2, 3]).check("TM")


def test_te_and_m1():
    """
    I_min satisfies target equality and strong monotonicity; I_wedge does not.
    """
    assert PID_WB(bivariates["and"]).check("TE")
    assert PID_WB(bivariates["and"]).check("M1")
    assert not PID_GK(bivariates["and"]).check("TE")
    assert not PID_GK(bivariates["and"]).check("M1")


@pytest.mark.parametrize("pid", [PID_WB, PID_SX])
def test_symmetry_and_relabeling(pid):
    """
    Measures are invariant under reordering sources and relabeling outcomes.
    """
    decomposition = pid(MAX_MIN)
    assert decomposition.check("S0", orders="all")
    assert decomposition.check("EI")


def test_s0_orders():
    """
    Orders must be permutations of the sources.
    """
    with pytest.raises(ValueError, match="not an ordering"):
        PID_WB(MAX_MIN).check("S0", orders=[(0, 0, 1)])


def test_s1():
    """
    I_min violates strong symmetry.
    """
    assert not PID_WB(bivariates["and"]).check("S1")


def test_assumption_star():
    """
    I_min depends only on the source-target marginals; I_ccs does not.
    """
    assert PID_WB(bivariates["and"]).check("*")
    assert not PID_CCS(bivariates["and"]).check("star")


def test_blackwell():
    """
    I_prec has the Blackwell property; I_min does not.
    """
    assert PID_Prec(bivariates["and"]).check("BP")
    assert not PID_WB(COPY, [[0], [1]], [2, 3]).check("BP")
    assert PID_WB(MAX_MIN).check("BP").holds is None


def test_additivity():
    """
    I_wedge is additive; I_min is not.
    """
    assert PID_GK(bivariates["rdn xor"]).check("AD")
    assert PID_GK(bivariates["and"]).check("AD", other=bivariates["rdn xor"])
    assert not PID_WB(MAX_MIN).check("AD")


def test_positivity_and_monotonicity():
    """
    I_sx has negative atoms and is not monotone on the counterexample; I_min is both.
    """
    pid = PID_SX(MAX_MIN)
    assert not pid.check("GP")
    assert not pid.check("LP")
    assert not pid.check("LP1")
    assert not pid.check("M0")
    assert pid.check("LP0").holds is None
    good = PID_WB(MAX_MIN)
    assert good.check("GP")
    assert good.check("LP")
    assert good.check("M0")
    assert PID_WB(bivariates["and"]).check("LP1").holds is None


def test_subset_equality():
    """
    I_do changes redundancy when a source duplicates another.
    """
    assert PID_WB(SAME).check("SE")
    check = PID_Do(SAME).check("SE")
    assert not check
    assert check.tested == 2


def test_lower_bound():
    """
    I_rr is 0.5 on 'rdn xor', but the common bit of the sources carries a bit about the target.
    """
    assert PID_WB(MAX_MIN).check("LB")
    check = PID_RR(bivariates["rdn xor"]).check("LB")
    assert not check
    assert check.max_violation == pytest.approx(0.5)


def test_identity():
    """
    I_min violates both identity properties; I_wedge only the strong one.
    """
    and_ = bivariates["and"]
    assert not PID_WB(and_).check("IID")
    assert not PID_WB(and_).check("ID")
    assert PID_GK(and_).check("IID")
    assert not PID_GK(and_).check("ID")
    assert PID_Do(and_).check("ID")


def test_disjunction_information():
    """
    On independent fair bits the disjunction information is log2(4/3).
    """
    fair = {(a, b): 0.25 for a in "01" for b in "01"}
    assert _disjunction_information(fair) == pytest.approx(np.log2(4 / 3))


@settings(max_examples=50, deadline=None)
@given(dist=distributions(alphabets=((2, 4), (2, 4))))
def test_disjunction_information_bounds_mutual_information(dist):
    """
    The disjunction information of two sources is at least their mutual information.
    """
    joint = {tuple(o): p for o, p in zip(dist.outcomes, dist.pmf, strict=True) if p > 0}
    assert mutual_information(dist, [0], [1]) <= _disjunction_information(joint) + 1e-9


def test_weak_identities():
    """
    Monotone identity and the disjunction bound weaken identity: I_wedge satisfies both, I_min
    neither, and I_sx only the bound, which its copy redundancy attains.
    """
    and_ = bivariates["and"]
    assert not PID_WB(and_).check("MID")
    assert not PID_WB(and_).check("DB")
    assert PID_GK(and_).check("MID")
    assert PID_GK(and_).check("DB")
    assert not PID_SX(and_).check("MID")
    assert PID_SX(and_).check("DB")
    sx = PID_SX(and_)
    for name, joint in _DISJUNCTION_COPIES:
        assert _copy_redundancy(sx, joint) == pytest.approx(_disjunction_information(joint)), name
    assert PID_RR(and_).check("MID").max_violation == pytest.approx(0.600 - 0.567, abs=1e-3)
    assert PID_RR(and_).check("DB").max_violation == pytest.approx(0.910 - 0.886, abs=1e-3)
    assert PID_IG(and_).check("DB").max_violation == pytest.approx(0.118 - 0.060, abs=1e-3)


def test_copy_redundancy_common_information():
    """
    For a target copying both sources, I_GK, I_prec and I_GH give the Gács-Körner common
    information, here whether the sources are 2.
    """
    joint = {("0", "0"): 0.25, ("0", "1"): 0.05, ("1", "0"): 0.05, ("1", "1"): 0.25, ("2", "2"): 0.4}
    common = -(0.4 * np.log2(0.4) + 0.6 * np.log2(0.6))
    for pid in (PID_GK, PID_Prec, PID_GH):
        assert _copy_redundancy(pid(bivariates["and"]), joint) == pytest.approx(common, abs=1e-6), pid.__name__


def test_weak_identity_implications():
    """
    Identity implies monotone identity and the disjunction bound; monotone identity, subset
    equality and global positivity imply independent identity. No claims contradict these.
    """
    for measure, claims in _CLAIMS.items():
        holds = {key for key, claim in claims.items() if claim.holds}
        if "ID" in holds:
            assert {"MID", "DB"} <= holds, measure
        if {"MID", "SE", "GP"} <= holds:
            assert claims["IID"].holds is not False, measure


def test_units():
    """
    Checks compare values in the units of the distribution.
    """
    d = MAX_MIN.copy(base=np.e)
    assert PID_WB(d).check("SR")
    assert PID_WB(d).check("SCR").max_violation == pytest.approx(0.5 * np.log(2))


def test_claims():
    """
    Claims merge the published table with exact finite evidence and scope.
    """
    assert PID_WB.claims()["LP1"].holds is True
    assert PID_WB.claims()["SCR"].holds is False
    assert PID_SX.claims()["SCR"].holds is True
    assert PID_BROJA.claims()["LP1"].holds is None
    assert PID_RAV.claims()["M0"].holds is False
    assert "two-source theorem" in PID_RAV.claims()["M0"].caveat
    assert str(PID_IG.claims()["TM"]) == "✗!"
    assert PID_Proj.claims()["CO"].holds is False
    assert "full-support CO is not refuted" in PID_Proj.claims()["CO"].caveat
    assert str(PID_WB.claims()["DI"]) == "✗"
    assert str(PID_SX.claims()["GP"]) == "✗‡"
    assert claims_for("PID_WB") == PID_WB.claims() == claims_for(PID_WB(bivariates["and"]))


def test_claim_scopes():
    """
    The exact default formulas get their Lean scope, including exceptional cases.
    """
    ccs = PID_CCS.claims()
    assert ccs["S0"].formal_scope == "bivariate"
    assert not ccs["LP1"].formal_revision
    assert PID_CT.claims()["S0"].formal_scope == "list"
    ci = claims_for("PID_CI")
    assert ci["SR"].formal_scope == "coordinate" and ci["SR"].formal_revision
    assert all(not c.formal_revision for key, c in ci.items() if key != "SR")
    assert "penalty weight 1" in claims_for("PID_DeltaLambda")["AD"].caveat
    assert not any(c.formal_revision for c in claims_for("PID_SKAR_tw_UI").values())


def test_claims_corrections():
    """
    Entries of Table 5 contradicted by its appendix or by a counterexample are corrected.
    """
    assert str(PID_Prec.claims()["*"]) == "✓!"
    assert str(PID_GK.claims()["*"]) == "✗!"
    assert str(PID_RR.claims()["LB"]) == "✗!"
    assert str(PID_RDR.claims()["BP"]) == "✗!"
    assert str(PID_Proj.claims()["BP"]) == "✗!"
    assert not PID_GK(SAME).check("*")
    assert not PID_RR(bivariates["rdn xor"]).check("LB")
    check = PID_RDR(COPY, [[0], [1]], [2, 3]).check("BP")
    assert not check
    assert "must not vanish" in str(check)
    # BSC(0.1) against BEC(0.3): the BSC's posteriors lie in the hull of the BEC's
    proj = PID_Proj(LESS_NOISY)
    assert proj.get_pi(((1,),)) == pytest.approx(0.0, abs=1e-9)
    assert PID_BROJA(LESS_NOISY).get_pi(((1,),)) == pytest.approx(0.0245, abs=1e-3)
    check = proj.check("BP")
    assert not check
    assert "must not vanish" in str(check)


def test_claims_delta():
    """
    PID_Delta is the UI construction of the weighted output KL deficiency (Proposition 5 of
    Banerjee 2025), which is at most the BROJA unique information and vanishes with it
    (Lemma 8 and Proposition 6 there).
    """
    claims = PID_Delta.claims()
    for key in ("*", "BP", "GP", "LP0", "LP", "M0", "IID", "ID", "SE", "LB", "TE", "M1"):
        assert claims[key].holds is True, key
    assert claims["BP"].source == claims["LP0"].source == "banerjee2025unique"


def test_claims_degradation():
    """
    PID_Deg is the measure of PID_Prec, so it takes the claims for I_prec.
    """
    deg, prec = PID_Deg.claims(), PID_Prec.claims()
    assert list(deg) == list(prec)
    assert str(deg["*"]) == "✓!"
    assert deg["LP1"].holds is False
    for key in prec:
        assert deg[key].holds == prec[key].holds
        assert deg[key].formal_revision == prec[key].formal_revision
        assert deg[key].caveat.endswith("same exact formula as PID_Prec in this scope")


def test_claims_local_positivity():
    """
    LP is claimed when both LP0 and LP1 are.
    """
    assert PID_WB.claims()["LP"].holds is True
    assert PID_BROJA.claims()["LP"].holds is True
    assert PID_CT.claims()["LP"].holds is False


def test_claims_uncovered():
    """
    Every measure has claims; an unknown name has none.
    """
    assert claims_for("PID_not_a_measure") == {}
    assert {pid.__name__ for pid in __all_pids} <= set(_CLAIMS)


def test_claims_determined():
    """
    Properties the literature leaves open are determined, without a source: failures by
    counterexamples and successes by arguments, both given in the caveat.
    """
    ra = claims_for("PID_RA")
    assert ra["GP"].holds is False
    assert ra["GP"].source == ""
    assert "'sum'" in ra["GP"].caveat
    assert ra["AD"].holds is True
    assert ra["LP"].holds is False
    assert claims_for("PID_CI")["SR"].source == "gomes2024measure"
    assert claims_for("PID_LN")["ID"].source == "gomes2023orders"
    # the literature comes first: Hi-Fi's claims from van Santen et al. are kept
    assert PID_HiFi.claims()["M0"].source == "vansanten2026between"
    assert PID_HiFi.claims()["AD"].source == ""


def test_claims_corrections_niu_quinn_and_ince():
    """
    Theorem 4.2 of Niu & Quinn does not hold, even at full support, and the sign condition
    of I_ccs breaks subset equality; Table 5 is corrected accordingly.
    """
    for key in ("GP", "LP0", "LP", "LB"):
        assert str(PID_IG.claims()[key]) == "✗!"
    assert str(PID_CCS.claims()["SE"]) == "✗!"
    outcomes = ["".join(o) for o in product("01", repeat=3)]
    pmf = [0.01 / 8 + (0.99 / 3 if o in ("001", "010", "100") else 0.0) for o in outcomes]
    full = PID_IG(Distribution(outcomes, pmf))
    assert full.get_red(((0,), (1,))) == pytest.approx(-0.0108, abs=1e-4)
    assert "Prop. 37" in PID_RAV.claims()["TE"].caveat


def _distribution(outcomes, pmf=None):
    """
    A distribution of string outcomes, merging repeated outcomes.
    """
    pmf = [1 / len(outcomes)] * len(outcomes) if pmf is None else pmf
    merged = {}
    for outcome, p in zip(outcomes, pmf, strict=True):
        outcome = tuple(str(x) for x in outcome)
        merged[outcome] = merged.get(outcome, 0.0) + p
    return Distribution(list(merged), list(merged.values()))


BITS = [(a, b) for a in (0, 1) for b in (0, 1)]
EQUAL = [0.4, 0.1, 0.1, 0.4]  # bits equal with probability 0.8
# bits equal with probability 0.8, and the target (X0 or X1, X0 xor X1)
OR_XOR = _distribution([(a, b, a | b, a ^ b) for a, b in BITS], EQUAL)
# independent fair bits X0, X1, N, and the target (X0 xor X1, X1 and N)
XOR_AND_NOISE = _distribution([(a, b, a ^ b, b & n) for a, b in BITS for n in (0, 1)])
# independent fair bits, and the target (X0, X0 or X1)
COPY_OR = _distribution([(a, b, a, a | b) for a, b in BITS])
# independent fair bits, copied into the target
INDEPENDENT_COPY = _distribution([(a, b, a, b) for a, b in BITS])
# X0 = a, X1 = (a, b), and T = a and b, for independent fair bits a, b
SUBSOURCE_AND = _distribution([(a, f"{a}{b}", a & b) for a, b in BITS])
# a fair bit T, an erasure X0 of it with probability 0.3, and an independent flip X1 of it with
# probability 0.1: X0 is less noisy than X1, but not Blackwell superior to it
LESS_NOISY = _distribution(
    [(x0, x1, t) for t in (0, 1) for x0 in (t, 2) for x1 in (0, 1)],
    [(0.7 if x0 == t else 0.3) * (0.9 if x1 == t else 0.1) / 2 for t in (0, 1) for x0 in (t, 2) for x1 in (0, 1)],
)
TWO = ([[0], [1]], [2, 3])


def _swapped(dist):
    """
    `dist` with its two sources exchanged.
    """
    return Distribution([(o[1], o[0], o[2]) for o in dist.outcomes], dist.pmf)


# independent fair bits, and the target (X0 xor X1, X0)
PARITY_COPY = _distribution([(a, b, a ^ b, a) for a, b in BITS])
# (A, E, B) for fair bits A, B equal with probability 3/4 and E = (A, B) erased with probability
# 1/5: A and B have no two-way secret key against E, while E and B have I(E : B | A)
PAIR_ERASURE = _distribution(
    [(a, f"{a}{b}" if kept else "e", b) for a, b in BITS for kept in (True, False)],
    [(3 / 8 if a == b else 1 / 8) * (4 / 5 if kept else 1 / 5) for a, b in BITS for kept in (True, False)],
)


def _either_way(w=1 / 2):
    """
    (X0, X1, C, T): the pair erasure, or with probability w (C = 1) the pair erasure with its
    sources exchanged. The alphabets of A and E differ, so each source knows C.
    """
    outcomes = [(o[0], o[1], 0, o[2]) for o in PAIR_ERASURE.outcomes]
    outcomes += [(o[1], o[0], 1, o[2]) for o in PAIR_ERASURE.outcomes]
    return _distribution(outcomes, [*((1 - w) * PAIR_ERASURE.pmf), *(w * PAIR_ERASURE.pmf)])


EITHER_WAY = _either_way()
# C known to all three
EITHER_WAY_SHARED = _distribution([(c + x0, c + x1, c + t) for x0, x1, c, t in EITHER_WAY.outcomes], EITHER_WAY.pmf)
# and T = ((C, B), whether E is erased)
EITHER_WAY_FLAGGED = _distribution(
    [(x0, x1, t, int("e" in x0 + x1)) for x0, x1, t in EITHER_WAY_SHARED.outcomes], EITHER_WAY_SHARED.pmf
)


# The counterexample behind each failure claimed without a source and each corrected
# entry: the distribution, its sources and target if not the default, and the keyword
# arguments of the check.
COUNTEREXAMPLES = {
    ("PID_GK", "*"): (SAME, None, {}),
    ("PID_RR", "LB"): (bivariates["rdn xor"], None, {}),
    ("PID_RR", "MID"): (bivariates["and"], None, {}),
    ("PID_RR", "DB"): (bivariates["and"], None, {}),
    ("PID_RDR", "BP"): (COPY, TWO, {}),
    ("PID_Proj", "BP"): (LESS_NOISY, None, {}),
    ("PID_GH", "M0"): (MAX_MIN, None, {}),
    ("PID_GH", "M1"): (MAX_MIN, None, {}),
    ("PID_CT", "M0"): (MAX_MIN, None, {}),
    ("PID_CT", "TE"): (bivariates["prob. 1"], None, {}),
    ("PID_CT", "M1"): (bivariates["prob. 1"], None, {}),
    ("PID_CT", "TM"): (Distribution(["0000", "0001", "0100", "1110"], [0.25] * 4), TWO, {}),
    ("PID_RAV", "TE"): (bivariates["uniform"], None, {}),
    ("PID_RAV", "M0"): (MAX_MIN, None, {}),
    ("PID_IG", "TM"): (Distribution(["0010", "0100", "1000"], [1 / 3] * 3), TWO, {}),
    ("PID_IG", "GP"): (bivariates["w"], None, {}),
    ("PID_IG", "LP0"): (bivariates["w"], None, {}),
    ("PID_IG", "LP"): (bivariates["w"], None, {}),
    ("PID_IG", "LB"): (bivariates["w"], None, {}),
    ("PID_IG", "DB"): (bivariates["and"], None, {}),
    ("PID_CCS", "SE"): (SUBSOURCE_AND, None, {}),
    ("PID_CCS", "SCR"): (trivariates["anddup"], None, {}),
    ("PID_Prec", "SCR"): (MAX_MIN, None, {}),
    ("PID_Deg", "SCR"): (MAX_MIN, None, {}),
    ("PID_RA", "GP"): (bivariates["sum"], None, {}),
    ("PID_RA", "LP0"): (bivariates["sum"], None, {}),
    ("PID_RA", "LP"): (bivariates["sum"], None, {}),
    ("PID_RA", "TM"): (AND_XOR, TWO, {}),
    ("PID_RA", "TC"): (XOR_AND_NOISE, TWO, {}),
    ("PID_RA", "LB"): (bivariates["sum"], None, {}),
    ("PID_RA", "*"): (bivariates["sum"], None, {}),
    ("PID_RA", "BP"): (bivariates["sum"], None, {}),
    ("PID_PR", "TM"): (OR_XOR, TWO, {}),
    ("PID_PR", "TC"): (OR_XOR, TWO, {}),
    ("PID_PR", "LB"): (bivariates["gband"], None, {}),
    ("PID_PR", "BP"): (bivariates["gband"], None, {}),
    ("PID_PR", "AD"): (bivariates["boom"], None, {"other": bivariates["sum"]}),
    ("PID_HiFi", "TM"): (OR_XOR, TWO, {}),
    ("PID_HiFi", "TC"): (OR_XOR, TWO, {}),
    ("PID_HiFi", "LB"): (bivariates["rdn xor"], None, {}),
    ("PID_HiFi", "AD"): (bivariates["redundant"], None, {"other": bivariates["synergy"]}),
    ("PID_IPID", "TM"): (COPY_OR, TWO, {}),
    ("PID_IPID", "TC"): (XOR_AND_NOISE, TWO, {}),
    ("PID_IPID", "S1"): (bivariates["sum"], None, {}),
    ("PID_Delta", "TM"): (COPY_OR, TWO, {}),
    ("PID_Delta", "TC"): (XOR_AND_NOISE, TWO, {}),
    ("PID_Delta", "S1"): (bivariates["sum"], None, {}),
    ("PID_Delta", "AD"): (bivariates["prob. 1"], None, {"other": _swapped(bivariates["prob. 1"])}),
    ("PID_DeltaLambda", "IID"): (bivariates["and"], None, {}),
    ("PID_DeltaLambda", "ID"): (bivariates["and"], None, {}),
    ("PID_DeltaLambda", "TC"): (INDEPENDENT_COPY, TWO, {}),
    ("PID_DeltaLambda", "DB"): (bivariates["and"], None, {}),
    ("PID_SKAR_nw", "S0"): (bivariates["wb 2"], None, {}),
    ("PID_SKAR_nw", "M0"): (bivariates["prob. 1"], None, {}),
    ("PID_SKAR_nw", "M1"): (bivariates["prob. 1"], None, {}),
    ("PID_SKAR_owa", "S0"): (bivariates["prob. 2"], None, {}),
    ("PID_SKAR_owa", "M0"): (bivariates["prob. 1"], None, {}),
    ("PID_SKAR_owa", "M1"): (bivariates["prob. 1"], None, {}),
    ("PID_SKAR_owa", "*"): (bivariates["simple"], None, {}),
    ("PID_SKAR_owa", "BP"): (bivariates["sum"], None, {}),
    ("PID_SKAR_tw", "*"): (bivariates["simple"], None, {}),
    ("PID_SKAR_tw", "BP"): (bivariates["sum"], None, {}),
    ("PID_SKAR_owa_UI", "*"): (bivariates["simple"], None, {}),
    ("PID_SKAR_owa_UI", "BP"): (bivariates["sum"], None, {}),
    ("PID_SKAR_owb_UI", "BP"): (LESS_NOISY, None, {}),
    ("PID_SKAR_tw_UI", "TM"): (EITHER_WAY_FLAGGED, TWO, {}),
    ("PID_SKAR_tw_UI", "TC"): (PARITY_COPY, TWO, {}),
    ("PID_SKAR_tw_UI", "S1"): (EITHER_WAY_SHARED, None, {}),
    ("PID_SKAR_tw_UI", "*"): (bivariates["simple"], None, {}),
    ("PID_SKAR_tw_UI", "BP"): (bivariates["sum"], None, {}),
    ("PID_SKAR_tw_UI", "AD"): (PAIR_ERASURE, None, {"other": _swapped(PAIR_ERASURE)}),
    ("PID_SKAR_tw_UI", "SCR"): (EITHER_WAY, None, {"context": [2]}),
    ("PID_CI", "M0"): (trivariates["anddup"], None, {}),
    ("PID_CI", "GP"): (trivariates["xor cat"], None, {}),
    ("PID_CI", "LP1"): (trivariates["xor cat"], None, {}),
    ("PID_CI", "LP"): (trivariates["xor cat"], None, {}),
    ("PID_CI", "TM"): (COPY_OR, TWO, {}),
    ("PID_CI", "TC"): (AND_XOR, TWO, {}),
    ("PID_CI", "LB"): (trivariates["xor cat"], None, {}),
    ("PID_CI", "SE"): (trivariates["anddup"], None, {}),
    ("PID_CI", "M1"): (trivariates["anddup"], None, {}),
    ("PID_CI", "S1"): (bivariates["pnt. unq."], None, {}),
    ("PID_CI", "*"): (bivariates["simple"], None, {}),
    ("PID_CI", "BP"): (bivariates["sum"], None, {}),
    ("PID_CI", "AD"): (bivariates["simple"], None, {"other": bivariates["synergy"]}),
    ("PID_CI", "SCR"): (trivariates["dbl xor"], None, {}),
    ("PID_dep_a", "TM"): (COPY_OR, TWO, {}),
    ("PID_dep_a", "TC"): (AND_XOR, TWO, {}),
    ("PID_dep_a", "S1"): (bivariates["pnt. unq."], None, {}),
    ("PID_dep_a", "*"): (bivariates["simple"], None, {}),
    ("PID_dep_a", "BP"): (bivariates["sum"], None, {}),
    ("PID_dep_b", "LP0"): (bivariates["erase"], None, {}),
    ("PID_dep_b", "LP"): (bivariates["erase"], None, {}),
    ("PID_dep_b", "TM"): (COPY_OR, TWO, {}),
    ("PID_dep_b", "TC"): (AND_XOR, TWO, {}),
    ("PID_dep_b", "S1"): (bivariates["pnt. unq."], None, {}),
    ("PID_dep_b", "BP"): (bivariates["sum"], None, {}),
    ("PID_MC", "LP0"): (bivariates["wb 1"], None, {}),
    ("PID_MC", "LP"): (bivariates["wb 1"], None, {}),
    ("PID_MC", "ID"): (bivariates["and"], None, {}),
    ("PID_LN", "LP0"): (bivariates["wb 1"], None, {}),
    ("PID_LN", "LP"): (bivariates["wb 1"], None, {}),
    ("PID_LN", "ID"): (bivariates["and"], None, {}),
}
# measures too slow to recompute in the default run
SLOW = {
    "PID_SKAR_nw",
    "PID_SKAR_owa",
    "PID_SKAR_tw",
    "PID_SKAR_owa_UI",
    "PID_SKAR_owb_UI",
    "PID_SKAR_tw_UI",
    "PID_MC",
    "PID_LN",
    "PID_IPID",
    "PID_DeltaLambda",
}


def _small_auxiliary_bounds(dist, rvs, crvs):
    """
    The two-way secret key rate lies between the one-way rates and the intrinsic information.
    One-way protocols with auxiliaries of at most three letters often meet the least intrinsic
    information of three seeded searches, and then pin the rate in seconds, where dit's search
    over auxiliaries as large as the cardinality bounds allow takes hours on ten letters. Where
    they do not meet, dit's bounds.
    """
    upper = min(intrinsic_mutual_information(dist, rvs, crvs, rng=seed) for seed in range(3))
    lower = max(one_way_skar(dist, x, y, crvs, bound_u=3, bound_v=3) for x, y in (rvs, rvs[::-1]))
    return (lower, upper) if abs(upper - lower) <= 1e-6 else two_way_skar_bounds(dist, rvs, crvs)


def test_counterexamples_complete():
    """
    Every dit-only failure without a literature source has an executable witness.
    Refuted Lean cells already have witnesses in their respective scorecards. No single
    distribution refutes continuity or differentiability; their failures have tests of
    their own.
    """
    for measure, claims in _CLAIMS.items():
        for key, claim in claims.items():
            checkable = PROPERTIES[key].check is not None
            if claim.holds is False and not claim.formal_revision and (not claim.source or claim.mark == "!"):
                assert (measure, key) in COUNTEREXAMPLES or not checkable, (measure, key)


def test_blackwell_property_excludes_target_monotonicity():
    """
    No decomposition of two sources has both the Blackwell property and target
    monotonicity, the left monotonicity of Rauh et al. (Proposition 14 of
    Banerjee 2025), so no measure claims both.
    """
    for measure, claims in _CLAIMS.items():
        bp, tm = claims.get("BP"), claims.get("TM")
        assert not (bp and bp.holds and tm and tm.holds), measure


@pytest.mark.parametrize(
    ("measure", "key"),
    [pytest.param(*k, marks=pytest.mark.slow) if k[0] in SLOW else k for k in COUNTEREXAMPLES],
)
def test_counterexamples(measure, key, monkeypatch):
    """
    Each listed counterexample fails its property, and the claim says so. Each check computes
    only the redundancies it compares, and bounds two-way secret key rates with small
    auxiliaries first.
    """
    monkeypatch.setattr("dit.pid.measures.iskar.two_way_skar_bounds", _small_auxiliary_bounds)
    assert claims_for(measure)[key].holds is False
    dist, layout, kwargs = COUNTEREXAMPLES[measure, key]
    pid_class = getattr(pid_measures, measure)
    pid = pid_class(dist, compute=False) if layout is None else pid_class(dist, *layout, compute=False)
    assert pid.check(key, **kwargs).holds is False


def test_ci_continuity():
    """
    For fair bits X0, X1, T = (X0 and X1), and X2 = X0 flipped with probability e, the
    redundancy of PID_CI is continuous at e = 0, where X2 becomes a function of X0, since such
    a source is not removed.
    """

    def redundancy(e):
        flips = (0, 1) if e else (0,)
        outcomes = [(a, b, a ^ f, a & b) for a, b in BITS for f in flips]
        pmf = [(e if f else 1 - e) / 4 for _ in BITS for f in flips]
        return PID_CI(_distribution(outcomes, pmf), [[0], [1], [2]], [3]).get_red(((0,), (1,), (2,)))

    assert claims_for("PID_CI")["CO"].holds is True
    assert redundancy(1e-7) == pytest.approx(0.222, abs=1e-3)
    assert redundancy(0) == pytest.approx(0.222, abs=1e-3)


def test_ci_differentiability_fails():
    """
    A fair bit T read by two binary symmetric channels with crossover 0.1, with mass c
    moved to the outcomes where both readings are right or both wrong: at c = 0 the union
    information of PID_CI switches between its two terms, and the redundancy kinks.
    """

    def redundancy(c):
        outcomes = [(x0, x1, t) for t, x0, x1 in product((0, 1), repeat=3)]
        pmf = [
            ((0.9 if x0 == t else 0.1) * (0.9 if x1 == t else 0.1) + (c if x0 == x1 else -c)) / 2
            for x0, x1, t in outcomes
        ]
        return PID_CI(_distribution(outcomes, pmf)).get_red(((0,), (1,)))

    h = 1e-6
    assert claims_for("PID_CI")["DI"].holds is False
    assert (redundancy(0) - redundancy(-h)) / h == pytest.approx(0, abs=1e-2)
    assert (redundancy(h) - redundancy(0)) / h == pytest.approx(4.375, abs=1e-2)


@pytest.mark.slow
def test_skar_tw_ui_differentiability_fails(monkeypatch):
    """
    On the pair erasure with its sources exchanged with probability w, the redundancy of
    PID_SKAR_tw_UI is the smaller of two terms affine in w, which cross at w = 1/2: these
    difference quotients are its one-sided derivatives there.
    """
    monkeypatch.setattr("dit.pid.measures.iskar.two_way_skar_bounds", _small_auxiliary_bounds)

    def redundancy(w):
        return PID_SKAR_tw_UI(_either_way(w), [[0], [1]], [3]).get_red(((0,), (1,)))

    assert claims_for("PID_SKAR_tw_UI")["DI"].holds is False
    middle = redundancy(1 / 2)
    assert (middle - redundancy(1 / 4)) * 4 == pytest.approx(0.0377, abs=1e-3)
    assert (redundancy(3 / 4) - middle) * 4 == pytest.approx(-0.0377, abs=1e-3)


def test_claims_cover_known_measures_and_properties():
    """
    Claims name existing measures and properties.
    """
    assert set(_CLAIMS) <= {pid.__name__ for pid in __all_pids}
    for claims in _CLAIMS.values():
        assert set(claims) <= set(PROPERTIES)


@pytest.mark.parametrize(
    "pid",
    [pytest.param(p, marks=pytest.mark.slow) if p.__name__ in SLOW | {"PID_RAV", "PID_GH"} else p for p in __all_pids],
)
def test_claims_agree_with_checks(pid):
    """
    No property claimed to hold without a mark fails on small examples of two sources.
    """
    keys = [key for key, claim in pid.claims().items() if claim.holds and not claim.mark and PROPERTIES[key].check]
    for d in (bivariates["and"], bivariates["rdn xor"], SAME):
        decomposition = pid(d)
        for key in keys:
            check = decomposition.check(key)
            assert check.holds is not False, str(check)


def test_pairwise_reference_claims():
    """
    The claims for two-source PID_PR: Proposition 6 of van Santen et al., including those
    marked as holding only for two sources, and those determined here, agree with the
    checks on two-source examples. It is defined for two sources, so local positivity is
    that of two sources.
    """
    claims = PID_PR.claims()
    paper = {key for key, claim in claims.items() if claim.holds and claim.source == "vansanten2026between"}
    assert paper == {"SR", "S0", "GP", "LP0", "LP", "IID", "ID", "S1"}
    assert claims["*"].holds is False
    assert claims["LP1"].holds is None
    assert claims["LP"].holds is True
    assert claims["M0"].holds is True
    assert claims["AD"].holds is False
    for d in (bivariates["and"], bivariates["rdn xor"], bivariates["pnt. unq."], SAME):
        for check in PID_PR(d).check_properties():
            claim = claims.get(check.key)
            if claim is not None and claim.holds:
                assert check.holds is not False, str(check)
    star = {check.key: check.holds for check in PID_PR(bivariates["and"]).check_properties()}["*"]
    assert star is False


def test_property_table(capsys):
    """
    The claims of several measures print as a table.
    """
    property_table(pids=[PID_WB, PID_SX], props=["LP", "SCR"])
    out = capsys.readouterr().out
    assert "I_min" in out
    assert "SCR" in out
    assert "Lean scope" in out and "source list" in out
    property_table()
    assert "I_∧" in capsys.readouterr().out

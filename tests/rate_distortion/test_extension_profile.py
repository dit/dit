"""
Tests for dit.rate_distortion.gray_wyner.extension.
"""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import dit
from dit.example_dists import erasure_channel
from dit.exceptions import ditException
from dit.other import functional_information_pmf
from dit.rate_distortion import (
    ExtensionProfile,
    excess_functional_information,
    excess_functional_information_bounds,
    korner_graph_entropy,
)
from dit.rate_distortion.gray_wyner.extension import _certify_perfect, _inf_h_given_independent, _reduced_blocks


def _h(p):
    return float(-(p * np.log2(p) + (1 - p) * np.log2(1 - p)))


def dsbs(c):
    """A doubly-symmetric binary source with crossover c."""
    return dit.Distribution(["00", "01", "10", "11"], [(1 - c) / 2, c / 2, c / 2, (1 - c) / 2])


def giant_bit():
    """X == Y, a fair bit."""
    return dit.Distribution(["00", "11"], [0.5, 0.5])


def within_ext_max(profile, p, tol=1e-6):
    """Lemma 3.2.F of Matveev & Romashchenko: the Shannon outer bound."""
    x, y, z = p
    return (
        -tol <= z <= min(x, y) + tol
        and x <= profile.h_x + tol
        and y <= profile.h_y + tol
        and x - z <= profile.h_x_given_y + tol
        and y - z <= profile.h_y_given_x + tol
    )


def test_needs_a_pair():
    d = dit.Distribution(["000", "111"], [0.5, 0.5])
    with pytest.raises(ditException):
        ExtensionProfile(d)
    with pytest.raises(ditException):
        ExtensionProfile(d, rvs=[[0], [1], [2]])
    assert ExtensionProfile(d, rvs=[[0], [1, 2]]).h_y == pytest.approx(1)


def test_probes_are_vertices_of_ext_max():
    ep = ExtensionProfile(dsbs(0.1))
    verts, _ = ep.ext_max
    for p in ep.probes.values():
        assert np.min(np.linalg.norm(verts - p, axis=1)) < 1e-9


def test_support_point_shannon_forced():
    """S(1/2, 1/2) = (H[X|Y] + H[Y|X]) / 2 for every pair."""
    ep = ExtensionProfile(dsbs(0.2), rng=0)
    p = ep.support_point((0.5, 0.5, -1))
    assert 0.5 * p[0] + 0.5 * p[1] - p[2] == pytest.approx((ep.h_x_given_y + ep.h_y_given_x) / 2, abs=1e-6)
    assert within_ext_max(ep, p)


@pytest.mark.parametrize("c", [0.05, 0.1, 0.3])
def test_excess_functional_information_dsbs(c):
    """For a binary Y, Prop. 1 of Li & El Gamal is tight: inf_{W indep X} H[Y|W] = 1 - 2c."""
    psi, height = excess_functional_information(ExtensionProfile(dsbs(c)).pxy)
    assert height == pytest.approx(1 - 2 * c, abs=1e-8)
    assert psi == pytest.approx(1 - 2 * c - (1 - _h(c)), abs=1e-8)


@settings(max_examples=25, deadline=None)
@given(st.lists(st.floats(0.01, 1.0), min_size=6, max_size=6))
def test_excess_functional_information_bounds(weights):
    """0 <= Psi <= log(I + 1) + 4 (the strong functional representation lemma)."""
    pxy = np.reshape(weights, (2, 3)) / np.sum(weights)
    psi, _ = excess_functional_information(pxy)
    mi = sum(pxy[i, j] * np.log2(pxy[i, j] / pxy[i].sum() / pxy[:, j].sum()) for i in range(2) for j in range(3))
    assert -1e-9 <= psi <= np.log2(mi + 1) + 4


def test_korner_graph_entropy():
    # Full support: the characteristic graph is complete, so H_K = H[X].
    assert korner_graph_entropy(ExtensionProfile(dsbs(0.2)).pxy) == pytest.approx(1, abs=1e-6)
    # A common bit plus independent private bits: two cliques, so H_K = H[X] - 1.
    d = dit.Distribution([(g, a, g, b) for g in "01" for a in "01" for b in "01"], [1 / 8] * 8)
    assert korner_graph_entropy(ExtensionProfile(d, rvs=[[0, 1], [2, 3]]).pxy) == pytest.approx(1, abs=1e-6)


def _layered(*pmfs):
    """p(x, y) of independent layers, X and Y each the tuple of the layer variables."""
    p = np.ones((1, 1))
    for q in pmfs:
        p = np.einsum("ab,cd->acbd", p, q).reshape(p.shape[0] * q.shape[0], p.shape[1] * q.shape[1])
    return p


def _dsbs_pmf(c):
    return np.array([[1 - c, c], [c, 1 - c]]) / 2


def _cyclic(eps, p_x=(1 / 3, 1 / 3, 1 / 3)):
    """p(x, y) for the cyclic channel of Proposition 8 of Flamich et al."""
    channel = np.array([[1 - eps, 0, eps], [eps, 1 - eps, 0], [0, eps, 1 - eps]])
    return np.asarray(p_x)[:, None] * channel


def _symmetric(q, eps, p_x=None):
    """p(x, y) for the q-ary symmetric channel with crossover probability eps."""
    channel = np.full((q, q), eps / (q - 1))
    np.fill_diagonal(channel, 1 - eps)
    p_x = np.full(q, 1 / q) if p_x is None else np.asarray(p_x)
    return p_x[:, None] * channel


def _q_erasure(p_x, eps):
    """p(x, y) for the erasure channel on len(p_x) inputs, its last output the erasure."""
    channel = np.hstack([(1 - eps) * np.eye(len(p_x)), np.full((len(p_x), 1), eps)])
    return np.asarray(p_x)[:, None] * channel


def _band(n):
    """p(x, y) for x uniform on an n-cycle and y uniform on x and its two neighbors."""
    pxy = np.zeros((n, n))
    for x in range(n):
        pxy[x, [(x - 1) % n, x, (x + 1) % n]] = 1 / (3 * n)
    return pxy


@settings(max_examples=40, deadline=None)
@given(st.lists(st.sampled_from([0.0, 0.0, 0.1, 0.3, 0.5, 1.0]), min_size=9, max_size=9))
def test_reductions_match_brute_force(weights):
    """The exact reductions agree with the raw programs (sparse supports exercise them)."""
    pxy = np.reshape(weights, (3, 3))
    if pxy.sum() == 0:
        return
    pxy = pxy / pxy.sum()
    psi, _ = excess_functional_information(pxy)
    raw, _ = excess_functional_information(pxy, reduce=False)
    assert psi == pytest.approx(raw, abs=1e-7)
    assert korner_graph_entropy(pxy) == pytest.approx(korner_graph_entropy(pxy, reduce=False), abs=1e-6)


def test_reductions_on_layered_source():
    """A giant bit times a DSBS: small enough for the raw programs to check the reductions."""
    pxy = _layered(np.diag([0.5, 0.5]), _dsbs_pmf(0.2))
    assert excess_functional_information(pxy)[0] == pytest.approx(excess_functional_information(pxy, reduce=False)[0])
    assert korner_graph_entropy(pxy) == pytest.approx(korner_graph_entropy(pxy, reduce=False), abs=1e-6)


def test_reductions_scale_to_the_witness():
    """giant (x) DSBS(0.1) (x) DSBS(0.3) (x) private bits: 16 x 16, far too big unreduced.

    Psi is strictly subadditive here (0.520 < 0.550, the sum over layers), and the
    characteristic graph is two cliques, so H_K = H[X] - 1 = 3.
    """
    pxy = _layered(np.diag([0.5, 0.5]), _dsbs_pmf(0.1), _dsbs_pmf(0.3), np.full((2, 2), 0.25))
    psi, height = excess_functional_information(pxy)
    assert height == pytest.approx(1 + 1.16980, abs=1e-4)
    assert psi == pytest.approx(0.52009, abs=1e-4)
    assert psi < (0.8 - (1 - _h(0.1))) + (0.4 - (1 - _h(0.3))) - 1e-3
    assert korner_graph_entropy(pxy) == pytest.approx(3, abs=1e-6)


def test_named_points_dsbs():
    c = 0.3
    ep = ExtensionProfile(dsbs(c), rng=1)
    # Gács-Körner: no common part, so W = const.
    assert np.allclose(ep.gacs_korner, ep.probes["W = const"])
    # Kamath: the MSS of Y for X is Y itself.
    _, values = ep.kamath
    assert values["G Y -> X"] == pytest.approx(1)
    assert values["necessary conditional entropy Y -> X"] == pytest.approx(_h(c))
    # DSBS(0.3) is maximally non-extractable: E = I.
    _, e = ep.entanglement
    assert e == pytest.approx(ep.mutual_information, abs=1e-5)
    # The interaction informations all reach min{H[X|Y], H[Y|X]} = h(c) via W = X xor Y, at (1, 1, 1).
    points, values = ep.interaction_information
    for key, value in values.items():
        assert value == pytest.approx(_h(c), abs=1e-4), key
        assert np.allclose(points[key], [1, 1, 1], atol=1e-4), key


def test_perfect_privacy():
    # A DSBS has an invertible p(x|y): nothing about Y can be revealed independently of X.
    (_, _), values = ExtensionProfile(dsbs(0.2)).perfect_privacy
    assert values["X -> Y"] == pytest.approx(0, abs=1e-8)
    # Give Y an extra fair bit independent of everything: exactly that bit is free.
    d = dit.Distribution(
        [(x, y, b) for x in "01" for y in "01" for b in "01"],
        [(0.4 if x == y else 0.1) / 2 for x in "01" for y in "01" for b in "01"],
    )
    ep = ExtensionProfile(d, rvs=[[0], [1, 2]])
    points, values = ep.perfect_privacy
    assert values["X -> Y"] == pytest.approx(1, abs=1e-8)
    assert np.allclose(points[0], [ep.h_x, ep.h_y - 1, ep.mutual_information])


def test_channel_synthesis():
    """C(0) is Wyner's common information; enough common randomness brings C(t) down to I[X:Y]."""
    c = 0.1
    ep = ExtensionProfile(dsbs(c), rng=7)
    low = ep.lower_boundary(num_theta=8, num_radii=9)
    ts, curves = ep.channel_synthesis(low)
    q = (1 - np.sqrt(1 - 2 * c)) / 2
    for values, points in curves:
        assert values[0] == pytest.approx(1 + _h(c) - 2 * _h(q), abs=1e-3)
        assert values[-1] == pytest.approx(ep.mutual_information, abs=1e-6)
        assert np.all(np.diff(values) <= 1e-12)
        assert np.all(points[:, 2] == 0)


def test_channel_synthesis_erasure_curve():
    """
    The profile's C(t) tracks the closed-form erasure-channel curve of Cuff (2013), Section II-F, from above: the
    sampled bottom face is an inner approximation, so the curve can only overestimate the rate.
    """
    p = 0.3
    ep = ExtensionProfile(erasure_channel(p), rng=11)
    ts, curves = ep.channel_synthesis(ep.lower_boundary(num_theta=16, num_radii=9))
    rs = np.linspace(1 - p, min(2 * (1 - p), 1), 2001)
    exact = np.array([min(max(r, _h(p) + r * (1 - _h(min((1 - p) / r, 1 - 1e-12))) - t) for r in rs) for t in ts])
    gap = curves[0][0] - exact
    assert gap.min() >= -1e-6
    assert gap.max() <= 3e-2


def test_public_channel_synthesis():
    """The public curve runs from the Wyner point to U = Y, where the rate is I[X:Y]."""
    c = 0.1
    ep = ExtensionProfile(dsbs(c), rng=12)
    ts, curves = ep.public_channel_synthesis(ep.lower_boundary(num_theta=8, num_radii=9))
    q = (1 - np.sqrt(1 - 2 * c)) / 2
    assert ts[0] == pytest.approx(1 + _h(c) - 2 * _h(q), abs=1e-3)
    for values, points in curves:
        assert values[0] == pytest.approx(1 - _h(q), abs=1e-3)
        assert values[-1] == pytest.approx(ep.mutual_information, abs=1e-6)
        assert np.all(np.diff(values) <= 1e-12)
        assert np.all(points[:, 2] == 0)


def test_wyner_point_dsbs():
    c = 0.3
    ep = ExtensionProfile(dsbs(c), rng=2)
    p = ep.wyner(niter=2)
    q = (1 - np.sqrt(1 - 2 * c)) / 2
    assert p[2] == pytest.approx(0, abs=1e-6)
    assert ep.h_xy - p[0] - p[1] == pytest.approx(1 + _h(c) - 2 * _h(q), abs=1e-3)


def test_lower_boundary_reaches_wyner_rim():
    c = 0.1
    ep = ExtensionProfile(dsbs(c), rng=3)
    low = ep.lower_boundary(num_theta=8, num_radii=9).reshape(-1, 3)  # 8 angles include theta = pi/4
    assert all(within_ext_max(ep, p) for p in low)
    q = (1 - np.sqrt(1 - 2 * c)) / 2
    bottom = low[low[:, 2] == 0]
    assert bottom[:, :2].sum(1).max() == pytest.approx(2 * _h(q), abs=1e-3)


def test_information_bottleneck_is_mrs_gerber():
    """On a DSBS the IB arc is the Mrs. Gerber curve x = h(c * h^{-1}(y))."""
    c = 0.1
    ep = ExtensionProfile(dsbs(c), rng=4)
    arc = ep.information_bottleneck(num=8)[0]

    def mgl(s):
        lo, hi = 1e-15, 0.5
        for _ in range(100):
            q = (lo + hi) / 2
            lo, hi = (q, hi) if _h(q) < s else (lo, q)
        return _h(c * (1 - q) + q * (1 - c))

    for x, y, z in arc:
        if 1e-6 < y < 1 - 1e-6:
            assert x == pytest.approx(mgl(y), abs=1e-5)
        assert x - z == pytest.approx(ep.h_x_given_y, abs=1e-6)


def _quick(ep):
    return ep.compute(lower={"num_theta": 8, "num_radii": 5}, upper={"num": 20}, curves={"num": 5}, slow=False)


def test_plot():
    pytest.importorskip("plotly")
    ep = ExtensionProfile(dsbs(0.2), rng=5)
    fig = ep.plot(_quick(ep))
    names = {t.name for t in fig.data}
    for name in (
        "lower boundary of Ext",
        "upper boundary of Ext",
        "Gács–Körner",
        "Kamath edges",
        "bottom-face rim",
        "information bottleneck (both zero-leakage faces)",
        "privacy funnel (both zero-leakage faces)",
        "excess functional information Ψ",
        "Körner graph entropy",
        "channel synthesis C(t)",
        "public channel synthesis C_pub(t)",
        "probe W's",
    ):
        assert name in names
    cs = next(t for t in fig.data if t.name == "channel synthesis C(t)")
    assert "decoder local randomness H[Y|W]" in cs.text[0]


def test_plot_degenerate_body():
    """X = Y: the profile is the segment {(t, t, t)}, so there is no surface to draw."""
    pytest.importorskip("plotly")
    ep = ExtensionProfile(giant_bit(), rng=6)
    names = {t.name for t in ep.plot(_quick(ep)).data}
    assert "lower boundary of Ext" not in names
    assert "Gács–Körner" in names


def test_plot_mutual_information_region():
    pytest.importorskip("plotly")
    ep = ExtensionProfile(dsbs(0.2), rng=8)
    features = _quick(ep)
    fig = ep.plot_mutual_information_region(features)
    names = {t.name for t in fig.data}
    for name in (
        "image of Ext's lower boundary",
        "Gács–Körner",
        "privacy funnel (both zero-leakage faces)",
        "plane v_X + v_Y − v_XY = I (bottom face)",
        "plane v_Y = v_XY (X − Y − U)",
    ):
        assert name in names
    # The affine map sends W = const to the origin and W = XY to (H[X], H[Y], H[XY]).
    probes = next(t for t in fig.data if t.name == "probe W's")
    xyz = np.c_[probes.x, probes.y, probes.z]
    assert np.allclose(xyz[list(features["probes"]).index("W = const")], [0, 0, 0.008])
    assert np.allclose(xyz[list(features["probes"]).index("W = XY")], [ep.h_x, ep.h_y, ep.h_xy + 0.008])


def test_plot_tension_region():
    pytest.importorskip("plotly")
    c = 0.2
    ep = ExtensionProfile(dsbs(c), rng=9)
    fig = ep.plot_tension_region(_quick(ep))
    names = {t.name for t in fig.data}
    assert "region of tension (lower boundary)" in names
    # The channel-synthesis curve lies on tau_3 = 0, with the common randomness used read off tau_1.
    cs = next(t for t in fig.data if t.name == "channel synthesis C(t)")
    assert np.allclose(np.asarray(cs.z) - 0.008, 0, atol=1e-9)
    used = float(cs.text[0].split("I[Y:W|X] = ")[1].split("<br>")[0])
    assert used == pytest.approx(cs.x[0] - 0.008, abs=1e-3)  # the overlay lift also shifts tau_1
    intercepts = next(t for t in fig.data if t.name == "axis intercepts")
    xyz = np.c_[intercepts.x, intercepts.y, np.asarray(intercepts.z) - 0.008]
    # No common part, so tau_3 = I; the MSS of Y for X is Y, so tau_1 = H[Y|X] = h(c).
    assert np.allclose(xyz, [[0, 0, ep.mutual_information], [_h(c), 0, 0], [0, _h(c), 0]], atol=1e-6)


def test_region_plots_degenerate_body():
    pytest.importorskip("plotly")
    ep = ExtensionProfile(giant_bit(), rng=10)
    features = _quick(ep)
    assert ep.plot_mutual_information_region(features).data
    assert "region of tension (lower boundary)" not in {t.name for t in ep.plot_tension_region(features).data}


# ── Give-up limits, the exact and β-common points, and boundary relaxation ───


def independent_pair():
    """X ~ Bernoulli(0.7) and Y ~ Bernoulli(0.4), independent."""
    return dit.Distribution(["00", "01", "10", "11"], [0.18, 0.12, 0.42, 0.28])


def _nonperfect_four():
    """Four inputs, three outputs and no perfect representation."""
    return np.array([[1, 0, 1], [2, 0, 0], [1, 1, 0], [0, 1, 1]]) / 8


def test_excess_functional_information_gives_up_beyond_max_functions():
    """This 4 x 3 block has 3**4 = 81 candidate functions. The program runs at max_functions=81 and gives up at 80."""
    pxy = _nonperfect_four()
    _, height = excess_functional_information(pxy, max_functions=81)
    assert height == pytest.approx(excess_functional_information(pxy, reduce=False)[1], abs=1e-8)
    for reduce in (True, False):
        assert excess_functional_information(pxy, max_functions=80, reduce=reduce) == (None, None)


def test_excess_functional_information_certifies_perfect_blocks():
    """At eps = 0.2 the identity and four constant maps certify equality without the 256-function program."""
    pxy = _symmetric(4, 0.2)
    fi = functional_information_pmf(pxy)
    assert excess_functional_information(pxy, max_functions=255)[1] == pytest.approx(fi, abs=1e-12)
    assert excess_functional_information(pxy, max_functions=255, reduce=False) == (None, None)
    assert excess_functional_information(pxy, max_functions=3) == (None, None)


@pytest.mark.parametrize("eps", [0.2, 1 / 3, 0.4, 0.5])
def test_ternary_input_exact_without_enumeration(eps):
    """The median sum is 3 eps. The two smaller prior masses are in the ratio 2:1."""
    pxy = _cyclic(eps, p_x=(1 / 3, 1 / 2, 1 / 6))
    psi, height = excess_functional_information(pxy, max_functions=0)
    gap = max(0, 3 * eps - 1) * _h(1 / 3) / 2
    assert height == pytest.approx(functional_information_pmf(pxy) + gap, abs=1e-12)
    assert (psi, height) == pytest.approx(excess_functional_information(pxy, reduce=False), abs=1e-9)
    assert excess_functional_information_bounds(pxy, max_functions=0) == pytest.approx((psi, psi), abs=1e-12)
    assert excess_functional_information(pxy, max_functions=26, reduce=False) == (None, None)


def _dense_ternary():
    channel = np.array([[8, 1, 5, 2], [7, 5, 1, 3], [1, 8, 6, 1]]) / 16
    return channel * np.array([3, 1, 12])[:, None] / 16


def test_ternary_dense_majority():
    """Full support does not imply a perfect representation. Here M = 19/16 and p_max = 3/4."""
    pxy = _dense_ternary()
    exact = excess_functional_information(pxy, reduce=False)
    assert exact[1] - functional_information_pmf(pxy) == pytest.approx(3 / 64 * _h(1 / 4), abs=1e-12)
    assert excess_functional_information(pxy, max_functions=0) == pytest.approx(exact, abs=1e-12)
    assert excess_functional_information_bounds(pxy, max_functions=0) == pytest.approx((exact[0],) * 2, abs=1e-12)


def test_ternary_formula_applies_to_reduced_blocks():
    """A four-input channel with identical last two rows reduces to a ternary one."""
    pxy = _cyclic(0.4, p_x=(0.5, 0.3, 0.2))
    split = np.vstack([pxy[:2], pxy[2] / 2, pxy[2] / 2])
    exact = excess_functional_information(split, reduce=False)
    assert excess_functional_information(split, max_functions=0) == pytest.approx(exact, abs=1e-9)
    assert excess_functional_information_bounds(split, max_functions=0) == pytest.approx((exact[0],) * 2, abs=1e-9)


@pytest.mark.parametrize(
    "pxy",
    [_dense_ternary(), np.array([[4, 1, 2, 0], [1, 3, 1, 0], [0, 0, 0, 8]]) / 20],
    ids=["connected", "disconnected"],
)
def test_excess_functional_information_with_impossible_symbols(pxy):
    """After dropping impossible symbols, only the connected case needs the three-input formula."""
    padded = np.pad(pxy, ((1, 0), (0, 1)))
    exact = excess_functional_information(pxy, reduce=False)
    assert excess_functional_information(padded, max_functions=0) == pytest.approx(exact, abs=1e-9)
    assert excess_functional_information_bounds(padded, max_functions=0) == pytest.approx((exact[0],) * 2, abs=1e-9)


def test_ternary_formula_wide_output():
    """Each column has two positive entries. The median sum is 3 * sum(t) / sum(2*t + 1)."""
    t = np.arange(1, 33)
    block = np.array([t + 1, t, np.zeros_like(t)])
    pxy = np.hstack([np.roll(block, i, axis=0) for i in range(3)])
    pxy = pxy / pxy.sum()
    gap = (3 * t.sum() / (2 * t + 1).sum() - 1) * 2 / 3
    psi, height = excess_functional_information(pxy)
    # No constant map fits the support. Two-output maps split the uniform input into masses 1/3 and 2/3.
    assert height == pytest.approx(_h(1 / 3), abs=1e-12)
    assert height == pytest.approx(functional_information_pmf(pxy) + gap, abs=1e-12)
    assert excess_functional_information_bounds(pxy) == pytest.approx((psi, psi), abs=1e-12)
    assert excess_functional_information(pxy, reduce=False) == (None, None)


def test_excess_functional_information_binary_blocks_skip_the_program():
    """A binary alphabet is solved in closed form at any max_functions; the raw program still gives up."""
    pxy = _dsbs_pmf(0.2)
    assert excess_functional_information(pxy, max_functions=0)[1] == pytest.approx(1 - 2 * 0.2)
    assert excess_functional_information(pxy, max_functions=3, reduce=False) == (None, None)
    # A binary X with six outputs, which the raw program needs 6**2 = 36 functions for.
    pxy = np.array([[0.2, 0.1, 0.05, 0.1, 0.05, 0.0], [0.0, 0.05, 0.15, 0.1, 0.1, 0.1]])
    exact = excess_functional_information(pxy, reduce=False)
    assert excess_functional_information(pxy, max_functions=0) == pytest.approx(exact, abs=1e-8)


@pytest.mark.parametrize("eps", [0.2, 0.3, 0.4, 0.45])
def test_excess_functional_information_meets_functional_information_iff_perfect(eps):
    """
    The cyclic channel has no perfect functional representation for 1/3 < eps < 1/2 (Proposition 8 of Flamich et
    al.), so there inf H[Y|W] exceeds I_F. For eps <= 1/3 it is the mixture (1 - 3 eps) id + eps (M_0 + M_1 + M_2)
    of admissible maps (Proposition 6), M_k sending input k to its eps-output and fixing the others, so the two agree.
    """
    pxy = _cyclic(eps)
    fi = functional_information_pmf(pxy)
    _, height = excess_functional_information(pxy)
    if eps <= 1 / 3:
        assert height == pytest.approx(fi, abs=1e-8)
    else:
        assert fi + 1e-3 < height <= fi + np.log2(np.e)


@pytest.mark.parametrize("eps", [0.1, 0.5, 0.75, 0.9])
def test_excess_functional_information_symmetric_channels(eps):
    """
    For eps <= (q - 1) / q the q-ary symmetric channel is the mixture (1 - q eps / (q - 1)) id + eps / (q - 1) (the
    q constant maps), whose cells are upper level sets, so inf H[Y|W] = I_F. Past that, the only level set of column
    y holding input y is all of X, so only the constant maps remain, and the bound is strict. At q = 7 the certificate
    is exact where the program would need 7**7 functions; at q = 5 the program confirms both cases.
    """
    pxy = _symmetric(7, eps, p_x=np.arange(1, 8) / 28)
    if eps <= 6 / 7:
        psi, height = excess_functional_information(pxy)
        assert height == pytest.approx(functional_information_pmf(pxy), abs=1e-12)
        assert excess_functional_information_bounds(pxy) == pytest.approx((psi, psi), abs=1e-12)
    else:
        assert excess_functional_information(pxy) == (None, None)
    pxy = _symmetric(5, eps)
    gap = excess_functional_information(pxy, reduce=False)[1] - functional_information_pmf(pxy)
    if eps <= 4 / 5:
        assert gap == pytest.approx(0, abs=1e-7)
    else:
        assert gap > 1e-3


@pytest.mark.parametrize("pxy", [_q_erasure(np.arange(1, 9) / 36, 0.3), _band(33)], ids=["erasure", "band"])
def test_excess_functional_information_vanishes_on_perfect_singular_channels(pxy):
    """
    An 8-ary erasure channel, (1 - eps) id + eps (erase), and the band around a 33-cycle, the uniform mixture of its
    three tilings by arcs of three (each input sent to the center of its arc), are mixtures of maps whose cells are
    level sets. Each column of either channel is constant on its support, so I_F = I, and Psi = 0 exactly where the
    program would need 9**8 or 33**33 functions.
    """
    assert excess_functional_information(pxy)[0] == pytest.approx(0, abs=1e-12)
    assert excess_functional_information_bounds(pxy) == pytest.approx((0, 0), abs=1e-12)


def test_perfect_certificate_matches_the_program():
    """
    The certificate holds exactly when the random-function program meets I_F, on the blocks of dense channels and of
    sparse channels with ties. A column constant on its support (I_F = I) is not enough: with each output uniform on
    two of three equiprobable inputs, the program gives h(1/3) > log2(3) - 1 = I.
    """
    pairs = np.array([[1, 0, 1], [1, 1, 0], [0, 1, 1]]) / 6
    assert functional_information_pmf(pairs) == pytest.approx(np.log2(3) - 1, abs=1e-9)
    assert _inf_h_given_independent(pairs, 27) == pytest.approx(_h(1 / 3), abs=1e-8)
    assert not _certify_perfect(pairs, 10**6)
    rng = np.random.default_rng(0)
    seen = set()
    for _ in range(30):
        for weights in (rng.random((4, 4)), rng.choice([0, 0, 1, 1, 2, 3], size=(4, 4))):
            weights = weights[weights.sum(1) > 0][:, weights.sum(0) > 0]
            for _, block in _reduced_blocks(weights / weights.sum()):
                if min(block.shape) <= 2:
                    continue
                perfect = _certify_perfect(block, 10**6)
                gap = _inf_h_given_independent(block, 10**6) - functional_information_pmf(block)
                assert perfect == (gap < 1e-7), block
                seen.add(perfect)
    assert seen == {True, False}


def test_excess_functional_information_bounds_are_tight_when_exact():
    for pxy in (_dsbs_pmf(0.1), _cyclic(0.4), _layered(np.diag([0.5, 0.5]), _dsbs_pmf(0.2))):
        psi, _ = excess_functional_information(pxy)
        assert excess_functional_information_bounds(pxy) == pytest.approx((psi, psi), abs=1e-8)


def test_excess_functional_information_bounds_bracket_large_blocks():
    """Past max_functions a block contributes [I_F, min(I_F + log2 e, H[Y])], which holds the exact value."""
    pxy = _nonperfect_four()
    psi, _ = excess_functional_information(pxy)
    lower, upper = excess_functional_information_bounds(pxy, max_functions=80)
    p_x, p_y = pxy.sum(1), pxy.sum(0)
    mi = float((pxy[pxy > 0] * np.log2(pxy[pxy > 0] / np.outer(p_x, p_y)[pxy > 0])).sum())
    fi = functional_information_pmf(pxy)
    assert lower == pytest.approx(fi - mi)
    assert upper == pytest.approx(min(fi + np.log2(np.e), -(p_y * np.log2(p_y)).sum()) - mi)
    assert lower + 1e-3 < psi < upper


def test_excess_functional_information_bounds_beyond_the_program():
    """
    The band around a 32-cycle defeats the program. Its channel is singular (p(y|x) / p(y) = 32/3 on the band), so
    I_F = I and the bracket is [0, log2 e], since H[Y] - I = log2(3) is larger. Its level sets, arcs of three, cannot
    tile the 32-cycle, so there is no perfect functional representation to fall back on.
    """
    pxy = _band(32)
    assert excess_functional_information(pxy) == (None, None)
    assert excess_functional_information_bounds(pxy) == pytest.approx((0, np.log2(np.e)), abs=1e-9)


def test_korner_graph_entropy_on_a_prime_graph():
    """
    The characteristic graph a - b - c - d (a path) is prime: it and its complement are connected, so neither
    reduction applies and its maximal independent sets {a, c}, {a, d}, {b, d} are enumerated. The path is perfect
    and self-complementary, so for uniform p(x) H_K = H[X] / 2 = 1 bit (Csiszár et al., 1990).
    """
    pxy = np.array([[2, 0, 0], [1, 1, 0], [0, 1, 1], [0, 0, 2]]) / 8
    assert korner_graph_entropy(pxy) == pytest.approx(1, abs=1e-6)
    assert korner_graph_entropy(pxy, max_sets=3) == pytest.approx(1, abs=1e-6)
    assert korner_graph_entropy(pxy, max_sets=2) is None
    assert korner_graph_entropy(pxy, max_sets=2, reduce=False) is None


def test_profile_omits_points_beyond_exact_limits():
    """
    A band around the diagonal of a 32-cycle (x ~ y when |x - y| <= 1 mod 32) defeats both exact programs in both
    directions: the random-function program needs 32**32 functions, arcs of three cannot tile the 32-cycle into a
    perfect functional representation, and the characteristic graph, the square of the cycle, has over 5000 maximal
    independent sets. The profile reports None and draws no point.
    """
    n = 32
    outcomes = [(x, y % n) for x in range(n) for y in (x - 1, x, x + 1)]
    ep = ExtensionProfile(dit.Distribution(outcomes, [1 / len(outcomes)] * len(outcomes)), rng=0)
    points, values = ep.excess_functional_information
    assert points == []
    assert values == {"X -> Y": None, "Y -> X": None}
    points, values = ep.korner
    assert points == []
    assert values == {"X": None, "Y": None}


def test_exact_point():
    """The realizer of the exact common information lies on the bottom face, at or beyond the Wyner point."""
    ep = ExtensionProfile(independent_pair(), rng=0)
    # X and Y are already independent, so W = const is optimal.
    assert np.allclose(ep.exact(niter=1), [ep.h_x, ep.h_y, 0], atol=1e-3)

    c = 0.2
    ep = ExtensionProfile(dsbs(c), rng=0)
    p = ep.exact(niter=1)
    q = (1 - np.sqrt(1 - 2 * c)) / 2
    assert p[2] == pytest.approx(0, abs=1e-6)
    assert ep.h_xy - p[0] - p[1] >= 1 + _h(c) - 2 * _h(q) - 1e-6  # I[XY:W] >= Wyner's C
    assert within_ext_max(ep, p, tol=1e-3)


def test_beta_common_at_or_above_maximal_correlation():
    """
    For beta >= rho_m(X; Y) a constant W meets the constraint, so the point is W = const without optimizing: a DSBS
    has rho_m = 1 - 2c, and an independent pair has rho_m = 0, which makes every default beta trivial.
    """
    ep = ExtensionProfile(dsbs(0.2))
    betas, points = ep.beta_common(betas=[0.6, 0.9])
    assert np.allclose(betas, [0.6, 0.9])
    assert np.allclose(points, [ep.probes["W = const"]] * 2)

    ep = ExtensionProfile(independent_pair())
    betas, points = ep.beta_common()
    assert betas.shape == (9,)
    assert np.allclose(betas, 0, atol=1e-12)
    assert np.allclose(points, [[ep.h_x, ep.h_y, 0]] * 9, atol=1e-12)


def test_beta_common_below_maximal_correlation():
    """
    For beta < rho_m(X; Y) = 1 - 2c the point comes from the optimizer: W = const is infeasible, so I[XY:W] > 0,
    and relaxing the beta = 0 constraint (Wyner's common information) can only lower it.
    """
    c = 0.2
    ep = ExtensionProfile(dsbs(c), rng=0)
    betas, points = ep.beta_common(betas=[0.5, 0.6], niter=1)
    q = (1 - np.sqrt(1 - 2 * c)) / 2
    i_xyw = ep.h_xy - points[0][0] - points[0][1] + points[0][2]
    assert 1e-3 < i_xyw < 1 + _h(c) - 2 * _h(q)
    assert within_ext_max(ep, points[0], tol=1e-3)
    assert np.allclose(points[1], ep.probes["W = const"])


def test_lower_boundary_relaxation_only_improves():
    """max_passes=0 skips the neighbour relaxation; from the same seed, relaxing never lowers a support value."""
    kwargs = {"num_theta": 4, "num_radii": 3, "r_min": 0.1, "r_max": 10.0}
    raw = ExtensionProfile(dsbs(0.1), rng=0).lower_boundary(max_passes=0, **kwargs)
    relaxed = ExtensionProfile(dsbs(0.1), rng=0).lower_boundary(**kwargs)
    assert raw.shape == relaxed.shape == (4, 3, 3)

    thetas = np.linspace(0, 2 * np.pi, 4, endpoint=False)
    directions = np.array([[(np.cos(t), np.sin(t), -1 / r) for r in np.geomspace(0.1, 10.0, 3)] for t in thetas])
    assert np.all((directions * relaxed).sum(-1) >= (directions * raw).sum(-1) - 1e-7)
    ep = ExtensionProfile(dsbs(0.1))
    assert all(within_ext_max(ep, p) for p in raw.reshape(-1, 3))

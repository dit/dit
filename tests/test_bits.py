"""
Information measures report bits on a linear distribution.

Each value here is known in closed form, and a measure computed in nats would
be off by a factor of ln 2. A distribution with a log base reports that base's
units instead (see ``test_log_bases.py``), and the PID measures are checked in
``pid/test_bits.py``. Some quantities are not in bits at all:

- Unitless measures: distances and coefficients such as the variational and
  Hellinger distances, the maximum correlation, contraction coefficients and
  the Le Cam and Shannon deficiencies, and the Tsallis, Hellinger and alpha
  families away from order 1.
- Nats by design: the order-1 limits of those families, which keep them
  continuous, and the G² and log-likelihood statistics of the hypothesis tests
  in ``dit.inference``, whose chi-squared and information criteria need
  natural logarithms.
"""

from functools import partial

import numpy as np
import pytest

from dit import Distribution
from dit.algorithms import (
    channel_capacity,
    channel_capacity_cost,
    commitment_capacity,
    maximal_equivocation,
    sibson_capacity,
)
from dit.channelorder import (
    output_kl_deficiency,
    weighted_input_kl_deficiency,
    weighted_output_kl_deficiency,
    weighted_output_kl_deficiency_joint,
)
from dit.divergences import (
    alpha_divergence,
    bhattacharyya_distance,
    channel_simulation_divergence,
    chernoff_information,
    copy_mutual_information,
    cross_entropy,
    hellinger_divergence,
    hypothesis_testing_divergence,
    jeffreys_divergence,
    jensen_shannon_divergence,
    kullback_leibler_divergence,
    relative_entropy,
    renyi_divergence,
    smooth_max_divergence,
    tsallis_divergence,
)
from dit.example_dists import Xor
from dit.inference import (
    ENTROPY_ESTIMATORS,
    block_entropy,
    conditional_entropy_rate,
    conditional_mutual_information,
    cross_entropy_knn,
    differential_entropy_knn,
    entropy_from_counts,
    gaussian_copula_mutual_information,
    jensen_shannon_divergence_knn,
    kullback_leibler_divergence_knn,
    mutual_information_mixed_ksg,
    permutation_entropy,
    renyi_entropy_knn,
    total_correlation_ksg,
    weighted_permutation_entropy,
)
from dit.multivariate import (
    caekl_mutual_information,
    channel_synthesis_rate,
    coinformation,
    cross_total_correlation,
    delta_k,
    deweese_total_correlation,
    directed_kamath_common_information,
    dual_total_correlation,
    exact_common_information,
    exact_common_information_rate,
    functional_common_information,
    gamma_k,
    generalized_dual_total_correlation,
    gk_common_information,
    higher_order_common_information,
    interaction_information,
    interactive_intrinsic_mutual_information,
    intersection_entropy,
    intrinsic_total_correlation,
    iterated_discarding_skar,
    kamath_common_information,
    kirkwood_mutual_information,
    less_noisy_intrinsic_mutual_information,
    lower_intrinsic_mutual_information,
    m_information,
    max_synergistic_entropy,
    minimal_intrinsic_total_correlation,
    mss_common_information,
    necessary_intrinsic_mutual_information,
    no_communication_skar,
    o_information,
    one_way_skar,
    ouroboros_mutual_information,
    pairwise_frustration,
    pointwise_entropy,
    pointwise_mutual_information,
    quax_synergy,
    reduced_intrinsic_total_correlation,
    relaxed_two_part_intrinsic_mutual_information,
    renyi_caekl_mutual_information,
    renyi_dual_total_correlation,
    renyi_total_correlation,
    s_information,
    secrecy_capacity_skar,
    secret_key_capacity,
    secret_key_cost,
    synergistic_entropy,
    total_correlation,
    transmission,
    tse_complexity,
    two_way_skar,
    union_entropy,
    unique_entropy,
    upper_intrinsic_total_correlation,
    variation_of_information,
    w_information,
    wyner_common_information,
)
from dit.multivariate.necessary_conditional_entropy import necessary_conditional_entropy
from dit.other import (
    cumulative_residual_entropy,
    extropy,
    functional_information,
    lautum_information,
    maximal_leakage,
    negentropy,
    perplexity,
    renyi_entropy,
    sibson_mutual_information,
    tsallis_entropy,
)
from dit.profiles import ComplexityProfile, SchneidmanProfile, ShannonPartition
from dit.rate_distortion import (
    excess_functional_information,
    information_bottleneck_rate,
    korner_graph_entropy,
    privacy_funnel_rate,
)
from dit.shannon import conditional_entropy, entropy, mutual_information

LOG2_3 = np.log2(3)
H2 = 3 - LOG2_3  # the order-2 Rényi entropy of P
H_QUARTER = 2 - 3 / 4 * LOG2_3  # the binary entropy of 1/4
BC = 2**-0.5 + 1 / 4  # the Bhattacharyya coefficient of P and Q

PMF = [1 / 2, 1 / 4, 1 / 4]  # 1.5 bits of entropy


def _from_table(table):
    return Distribution(list(table), list(table.values()))


P = Distribution(["0", "1", "2"], PMF)
Q = Distribution(["0", "1", "2"], [1 / 4, 1 / 4, 1 / 2])
FAIR = Distribution([0, 1], [1 / 2, 1 / 2])
COPY = _from_table({(x, x): p for x, p in enumerate(PMF)})
GIANT = _from_table({(x, x, x): p for x, p in enumerate(PMF)})
UNQ = _from_table({(x, b, x): p / 2 for x, p in enumerate(PMF) for b in (0, 1)})
INDEP = _from_table({(x, b): p / 2 for x, p in enumerate(PMF) for b in (0, 1)})
QUAD = _from_table({(x, x): 1 / 4 for x in range(4)})
XOR = Xor()
AND = Distribution(["000", "010", "100", "111"], [1 / 4] * 4)
DSBS = Distribution(["00", "01", "10", "11"], [3 / 8, 1 / 8, 1 / 8, 3 / 8])  # a fair bit through BSC(1/4)
KEY = Distribution(["000", "001", "110", "111"], [1 / 4] * 4)  # a shared fair bit, an independent eavesdropper
COPY_AND_CONSTANT = _from_table({(x, x, 0): p for x, p in enumerate(PMF)})  # a source, its copy and a constant

BSC = np.array([[3 / 4, 1 / 4], [1 / 4, 3 / 4]])
CONSTANT = np.ones((3, 3)) / 3  # a channel that ignores its input
SAMPLES = [0, 0, 1, 2] * 5  # 1.5 bits per symbol
PERIODIC = np.tile([0, 0, 1, 1], 2500)  # 2 bits per pair, 1 bit per symbol given the one before

EXACT = [
    # Shannon and multivariate
    pytest.param(lambda: entropy(P), 1.5, id="entropy"),
    pytest.param(lambda: conditional_entropy(XOR, [0, 1], [2]), 1, id="conditional_entropy"),
    pytest.param(lambda: mutual_information(COPY, [0], [1]), 1.5, id="mutual_information"),
    pytest.param(lambda: coinformation(GIANT), 1.5, id="coinformation"),
    pytest.param(lambda: interaction_information(XOR), 1, id="interaction_information"),
    pytest.param(lambda: total_correlation(GIANT), 3, id="total_correlation"),
    pytest.param(lambda: dual_total_correlation(GIANT), 1.5, id="dual_total_correlation"),
    pytest.param(lambda: caekl_mutual_information(XOR), 0.5, id="caekl_mutual_information"),
    pytest.param(lambda: o_information(XOR), -1, id="o_information"),
    pytest.param(lambda: s_information(GIANT), 4.5, id="s_information"),
    pytest.param(lambda: tse_complexity(GIANT), 1.5, id="tse_complexity"),
    pytest.param(lambda: delta_k(GIANT, 1), 1.5, id="delta_k"),
    pytest.param(lambda: gamma_k(GIANT, 1), 3, id="gamma_k"),
    pytest.param(lambda: generalized_dual_total_correlation(XOR, 3), -1, id="generalized_dual_total_correlation"),
    pytest.param(lambda: variation_of_information(INDEP), 2.5, id="variation_of_information"),
    pytest.param(lambda: necessary_conditional_entropy(DSBS, [0], [1]), H_QUARTER, id="necessary_conditional_entropy"),
    pytest.param(lambda: kirkwood_mutual_information(XOR), 1, id="kirkwood_mutual_information"),
    pytest.param(lambda: ouroboros_mutual_information(XOR), 1, id="ouroboros_mutual_information"),
    pytest.param(lambda: transmission(GIANT), 3, id="transmission"),
    pytest.param(lambda: cross_total_correlation(GIANT, GIANT), 3, id="cross_total_correlation"),
    pytest.param(lambda: renyi_total_correlation(GIANT, 2), 2 * H2, id="renyi_total_correlation"),
    pytest.param(lambda: renyi_dual_total_correlation(GIANT, 2), H2, id="renyi_dual_total_correlation"),
    pytest.param(lambda: renyi_caekl_mutual_information(GIANT, 2), H2, id="renyi_caekl_mutual_information"),
    pytest.param(lambda: intersection_entropy(GIANT), 1.5, id="intersection_entropy"),
    pytest.param(lambda: union_entropy(XOR), 1, id="union_entropy"),
    pytest.param(lambda: synergistic_entropy(XOR), 1, id="synergistic_entropy"),
    pytest.param(lambda: unique_entropy(INDEP), 0.5, id="unique_entropy"),
    pytest.param(lambda: max_synergistic_entropy(XOR, [[0], [1]]), 1, id="max_synergistic_entropy"),
    pytest.param(lambda: pointwise_entropy(P).to_dict()[("1",)], 2, id="pointwise_entropy"),
    pytest.param(
        lambda: pointwise_mutual_information(COPY, [[0], [1]]).to_dict()[(1, 1)],
        2,
        id="pointwise_mutual_information",
    ),
    pytest.param(lambda: pairwise_frustration(AND), 3 / 4 * LOG2_3 - 1, id="pairwise_frustration"),
    pytest.param(lambda: gk_common_information(COPY), 1.5, id="gk_common_information"),
    pytest.param(lambda: mss_common_information(COPY), 1.5, id="mss_common_information"),
    pytest.param(lambda: functional_common_information(COPY), 1.5, id="functional_common_information"),
    pytest.param(lambda: kamath_common_information(COPY), 1.5, id="kamath_common_information"),
    pytest.param(
        lambda: directed_kamath_common_information(COPY, [0], [1]),
        1.5,
        id="directed_kamath_common_information",
    ),
    pytest.param(lambda: higher_order_common_information(GIANT), 1.5, id="higher_order_common_information"),
    # divergences
    pytest.param(lambda: kullback_leibler_divergence(P, Q), 1 / 4, id="kullback_leibler_divergence"),
    pytest.param(lambda: relative_entropy(P, Q), 1 / 4, id="relative_entropy"),
    pytest.param(lambda: cross_entropy(P, Q), 1.75, id="cross_entropy"),
    pytest.param(lambda: jeffreys_divergence(P, Q), 1 / 2, id="jeffreys_divergence"),
    pytest.param(lambda: jensen_shannon_divergence([P, Q]), 1.25 - 3 / 4 * LOG2_3, id="jensen_shannon_divergence"),
    pytest.param(lambda: renyi_divergence(P, Q, 1 / 2), -2 * np.log2(BC), id="renyi_divergence_half"),
    pytest.param(lambda: renyi_divergence(P, Q, 2), np.log2(11 / 8), id="renyi_divergence_2"),
    pytest.param(lambda: renyi_divergence(P, Q, np.inf), 1, id="renyi_divergence_inf"),
    pytest.param(lambda: chernoff_information(P, Q), -np.log2(BC), id="chernoff_information"),
    pytest.param(lambda: bhattacharyya_distance(P, Q), -np.log2(BC), id="bhattacharyya_distance"),
    pytest.param(lambda: hypothesis_testing_divergence(P, Q, 1 / 2), 2, id="hypothesis_testing_divergence"),
    pytest.param(lambda: smooth_max_divergence(P, P, 1 / 2), np.log2(3 / 4), id="smooth_max_divergence"),
    pytest.param(
        lambda: channel_simulation_divergence(Distribution("01", [1 / 5, 4 / 5]), Distribution("01", [1 / 2] * 2)),
        3 / 5,
        id="channel_simulation_divergence",
    ),
    pytest.param(lambda: copy_mutual_information(COPY, [0], [1]), 1.5, id="copy_mutual_information"),
    # other
    pytest.param(lambda: renyi_entropy(P, 0), LOG2_3, id="renyi_entropy_0"),
    pytest.param(lambda: renyi_entropy(P, 2), H2, id="renyi_entropy_2"),
    pytest.param(lambda: renyi_entropy(P, np.inf), 1, id="renyi_entropy_inf"),
    pytest.param(lambda: extropy(P), 3.5 - 1.5 * LOG2_3, id="extropy"),
    pytest.param(lambda: negentropy(P), LOG2_3 - 1.5, id="negentropy"),
    pytest.param(lambda: perplexity(P), 2**1.5, id="perplexity"),
    pytest.param(lambda: lautum_information(DSBS), 1 - LOG2_3 / 2, id="lautum_information"),
    pytest.param(lambda: sibson_mutual_information(DSBS, [0], [1], 2), np.log2(5 / 4), id="sibson_mutual_information"),
    pytest.param(lambda: maximal_leakage(DSBS, [0], [1]), np.log2(3 / 2), id="maximal_leakage"),
    pytest.param(lambda: functional_information(DSBS, [0], [1]), 1 / 2, id="functional_information"),
    pytest.param(lambda: cumulative_residual_entropy(FAIR), 1 / 2, id="cumulative_residual_entropy"),
    # channels
    pytest.param(lambda: channel_capacity(BSC)[0], 1 - H_QUARTER, id="channel_capacity"),
    pytest.param(lambda: channel_capacity_cost(BSC, [0, 1], 1 / 2)[0], 1 - H_QUARTER, id="channel_capacity_cost"),
    pytest.param(lambda: maximal_equivocation(BSC)[0], H_QUARTER, id="maximal_equivocation"),
    pytest.param(lambda: commitment_capacity(BSC)[0], H_QUARTER, id="commitment_capacity"),
    pytest.param(lambda: sibson_capacity(BSC, 2)[0], np.log2(5 / 4), id="sibson_capacity_2"),
    pytest.param(lambda: sibson_capacity(BSC, np.inf)[0], np.log2(3 / 2), id="sibson_capacity_inf"),
    pytest.param(lambda: output_kl_deficiency(CONSTANT, np.eye(3)), LOG2_3, id="output_kl_deficiency"),
    pytest.param(
        lambda: weighted_output_kl_deficiency(CONSTANT, np.eye(3), PMF),
        1.5,
        id="weighted_output_kl_deficiency",
    ),
    pytest.param(
        lambda: weighted_input_kl_deficiency(CONSTANT, np.eye(3), PMF),
        LOG2_3,
        id="weighted_input_kl_deficiency",
    ),
    pytest.param(
        lambda: weighted_output_kl_deficiency_joint(COPY_AND_CONSTANT, [0], [1], [2]),
        1.5,
        id="weighted_output_kl_deficiency_joint",
    ),
    pytest.param(
        lambda: excess_functional_information(DSBS.pmf.reshape(2, 2))[0],
        H_QUARTER - 1 / 2,
        id="excess_functional_information",
    ),
    pytest.param(lambda: korner_graph_entropy(np.outer(PMF, [1 / 2] * 2)), 1.5, id="korner_graph_entropy"),
    # profiles
    pytest.param(lambda: ShannonPartition(XOR)[(((0,), (1,)), (2,))], 1, id="ShannonPartition"),
    pytest.param(lambda: SchneidmanProfile(XOR).profile, {1: 0, 2: 0, 3: 1}, id="SchneidmanProfile"),
    pytest.param(lambda: ComplexityProfile(XOR).profile, {1: 2, 2: 2, 3: -1}, id="ComplexityProfile"),
    # estimators with exact values
    pytest.param(
        # the plug-in estimate plus (K - 1) / 2N nats
        lambda: entropy_from_counts([10, 5, 5], "miller_madow"),
        1.5 + 1 / (20 * np.log(2)),
        id="miller_madow",
    ),
    pytest.param(
        # (gamma - ln 2) + 2 ln N - digamma(N - K) nats, with N = 30 and K = 25
        lambda: entropy_from_counts([1] * 20 + [2] * 5, "ansb"),
        (2 * np.euler_gamma - np.log(2) + 2 * np.log(30) - 25 / 12) / np.log(2),
        id="ansb",
        marks=pytest.mark.filterwarnings("ignore::dit.inference.UndersamplingWarning"),
    ),
    pytest.param(lambda: block_entropy(PERIODIC, 2), 2, id="block_entropy"),
    pytest.param(lambda: conditional_entropy_rate(PERIODIC, 1), 1, id="conditional_entropy_rate"),
    pytest.param(lambda: conditional_mutual_information(SAMPLES, SAMPLES), 1.5, id="conditional_mutual_information"),
]

OPTIMIZED = [
    pytest.param(lambda: wyner_common_information(COPY, rng=0), 1.5, id="wyner_common_information"),
    pytest.param(lambda: exact_common_information(COPY, rng=0), 1.5, id="exact_common_information"),
    pytest.param(lambda: exact_common_information_rate(COPY), 1.5, id="exact_common_information_rate"),
    pytest.param(lambda: channel_synthesis_rate(COPY, [0], [1]), 1.5, id="channel_synthesis_rate"),
    pytest.param(lambda: deweese_total_correlation(GIANT, rng=0), 3, id="deweese_total_correlation"),
    pytest.param(lambda: quax_synergy(XOR, [[0], [1]], [2]), 1, id="quax_synergy"),
    pytest.param(lambda: w_information(UNQ, [[0], [1]], [[2]]), 1.5, id="w_information"),
    pytest.param(lambda: m_information(XOR, [[0], [1]], [[2]]), 1, id="m_information"),
    pytest.param(lambda: information_bottleneck_rate(QUAD, 1, rng=0), 1, id="information_bottleneck_rate"),
    pytest.param(lambda: privacy_funnel_rate(QUAD, 1), 1, id="privacy_funnel_rate"),
]

SECRET_KEY_RATES = {
    "no_communication_skar": partial(no_communication_skar, KEY, [0], [1], [2]),
    "one_way_skar": partial(one_way_skar, KEY, [0], [1], [2]),
    "two_way_skar": partial(two_way_skar, KEY, [[0], [1]], [2]),
    "secrecy_capacity_skar": partial(secrecy_capacity_skar, KEY, [[0], [1]], [2]),
    "secret_key_capacity": partial(secret_key_capacity, KEY, [[0], [1]], crvs=[2]),
    "secret_key_cost": partial(secret_key_cost, KEY, [[0], [1]], [2], rng=0),
    "iterated_discarding_skar": partial(iterated_discarding_skar, KEY, [[0], [1]], [2], rng=0),
    "intrinsic_total_correlation": partial(intrinsic_total_correlation, KEY, [[0], [1]], [2], rng=0),
    "reduced_intrinsic_total_correlation": partial(reduced_intrinsic_total_correlation, KEY, [[0], [1]], [2], rng=0),
    "minimal_intrinsic_total_correlation": partial(minimal_intrinsic_total_correlation, KEY, [[0], [1]], [2], rng=0),
    "less_noisy_intrinsic_mutual_information": partial(
        less_noisy_intrinsic_mutual_information, KEY, [[0], [1]], [2], rng=0
    ),
    "relaxed_two_part_intrinsic_mutual_information": partial(
        relaxed_two_part_intrinsic_mutual_information, KEY, [[0], [1]], [2]
    ),
    "interactive_intrinsic_mutual_information": partial(interactive_intrinsic_mutual_information, KEY, [[0], [1]], [2]),
    "necessary_intrinsic_mutual_information": partial(necessary_intrinsic_mutual_information, KEY, [[0], [1]], [2]),
    "lower_intrinsic_mutual_information": partial(lower_intrinsic_mutual_information, KEY, [[0], [1]], [2]),
    "upper_intrinsic_total_correlation": partial(upper_intrinsic_total_correlation, KEY, [[0], [1]], [2]),
}

_rng = np.random.default_rng(0)
UNIFORM = _rng.uniform(0, 4, size=(4000, 1))  # differential entropy log2(4)
NORMAL = _rng.normal(0, 1, size=(4000, 1))
SHIFTED = _rng.normal(1, 1, size=(4000, 1))
WIDE = _rng.normal(0, 2, size=(4000, 1))
DISTANT = _rng.normal(100, 1, size=(4000, 1))  # disjoint from NORMAL
CORRELATED = _rng.multivariate_normal([0, 0], [[1, 0.9], [0.9, 1]], size=4000)
NOISE = _rng.random(100_000)  # every ordinal pattern equally likely
GAUSSIAN_MI = -np.log2(1 - 0.9**2) / 2

SAMPLED = [
    pytest.param(lambda: differential_entropy_knn(UNIFORM, rng=0), 2, id="differential_entropy_knn"),
    pytest.param(lambda: renyi_entropy_knn(UNIFORM, 2, rng=0), 2, id="renyi_entropy_knn"),
    pytest.param(
        lambda: kullback_leibler_divergence_knn(NORMAL, SHIFTED, rng=0),
        np.log2(np.e) / 2,
        id="kullback_leibler_divergence_knn",
    ),
    pytest.param(
        lambda: cross_entropy_knn(NORMAL, WIDE, rng=0),
        np.log2(8 * np.pi) / 2 + np.log2(np.e) / 8,
        id="cross_entropy_knn",
    ),
    pytest.param(lambda: jensen_shannon_divergence_knn(NORMAL, DISTANT, rng=0), 1, id="jensen_shannon_divergence_knn"),
    pytest.param(
        lambda: mutual_information_mixed_ksg(CORRELATED[:, :1], CORRELATED[:, 1:]),
        GAUSSIAN_MI,
        id="mutual_information_mixed_ksg",
    ),
    pytest.param(lambda: total_correlation_ksg(CORRELATED, [[0], [1]], rng=0), GAUSSIAN_MI, id="total_correlation_ksg"),
    pytest.param(
        lambda: gaussian_copula_mutual_information(CORRELATED[:, 0], CORRELATED[:, 1]),
        GAUSSIAN_MI,
        id="gaussian_copula_mutual_information",
    ),
    pytest.param(lambda: permutation_entropy(NOISE), np.log2(6), id="permutation_entropy"),
    pytest.param(lambda: weighted_permutation_entropy(NOISE), np.log2(6), id="weighted_permutation_entropy"),
]


@pytest.mark.parametrize(("value", "expected"), EXACT)
def test_exact_in_bits(value, expected):
    assert value() == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize(("value", "expected"), OPTIMIZED)
def test_optimized_in_bits(value, expected):
    np.random.seed(0)  # optimizers given no rng draw from numpy's global state
    assert value() == pytest.approx(expected, abs=1e-4)


@pytest.mark.parametrize("name", list(SECRET_KEY_RATES))
def test_secret_key_rates_in_bits(name):
    """
    Every bound on the secret key rate of a bit that two parties share, and an
    eavesdropper knows nothing about, is that bit.
    """
    np.random.seed(0)
    assert SECRET_KEY_RATES[name]() == pytest.approx(1, abs=1e-4)


@pytest.mark.parametrize(("value", "expected"), SAMPLED)
def test_sampled_in_bits(value, expected):
    """
    Estimates from samples, within sampling error of the true value.
    """
    assert value() == pytest.approx(expected, abs=0.05)


@pytest.mark.parametrize("estimator", [estimator for estimator in ENTROPY_ESTIMATORS if estimator != "ansb"])
def test_entropy_estimators_in_bits(estimator):
    """
    Well-sampled, every estimator is near the entropy. The asymptotic NSB estimator is
    for undersampled data, and is checked against its formula above.
    """
    assert entropy_from_counts([200_000, 100_000, 100_000], estimator) == pytest.approx(1.5, abs=1e-3)


def test_order_one_limits_in_nats():
    """
    The unitless Tsallis, Hellinger and alpha families meet the Shannon measures
    at order 1 in nats, which keeps them continuous there.
    """
    assert tsallis_entropy(P, 1) == pytest.approx(1.5 * np.log(2))
    assert tsallis_entropy(P, 1 + 1e-6) == pytest.approx(1.5 * np.log(2), abs=1e-5)
    kl = kullback_leibler_divergence(P, Q) * np.log(2)
    assert tsallis_divergence(P, Q, 1) == pytest.approx(kl)
    assert hellinger_divergence(P, Q, 1) == pytest.approx(kl)
    assert alpha_divergence(P, Q, -1) == pytest.approx(kl)

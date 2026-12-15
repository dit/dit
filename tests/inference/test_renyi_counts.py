"""
Tests for discrete Rényi entropy estimation.
"""

from itertools import product
from math import lgamma, log, log2

import numpy as np
import pytest

from dit import Distribution
from dit.inference import (
    RENYI_ENTROPY_ESTIMATORS,
    UndersamplingWarning,
    entropy_from_counts,
    get_counts,
    renyi_entropy_from_counts,
)
from dit.other import renyi_entropy


@pytest.mark.parametrize("order", [0, 0.5, 1, 2, np.int64(3), 4.5, np.inf])
def test_plugin_matches_renyi_entropy(order):
    dist = Distribution([0.7, 0.2, 0.1])
    assert renyi_entropy_from_counts([28, 8, 0, 4], order) == pytest.approx(renyi_entropy(dist, order))


@pytest.mark.parametrize("order", [np.nextafter(1.0, 0.0), np.nextafter(1.0, 2.0)])
def test_plugin_near_one(order):
    counts = [28, 8, 4]
    assert renyi_entropy_from_counts(counts, order) == pytest.approx(entropy_from_counts(counts), rel=1e-13)


@pytest.mark.parametrize("order", [2000, np.finfo(float).max])
def test_plugin_large_order(order):
    assert renyi_entropy_from_counts([10, 10, 10, 10], order) == pytest.approx(2.0)


@pytest.mark.parametrize("order", [1, 2])
def test_plugin_with_low_precision_count_array(order):
    counts = np.array([40_000, 40_000], dtype=np.float16)
    assert renyi_entropy_from_counts(counts, order) == pytest.approx(1.0)


@pytest.mark.parametrize("estimator", ["plugin", "jackknife"])
def test_at_order_one_matches_shannon(estimator):
    counts = [30.0, 10.0, 0.0]
    assert renyi_entropy_from_counts(counts, 1, estimator) == entropy_from_counts(counts, estimator)


@pytest.mark.parametrize("order", [0, 0.5, 2, 17.5])
@pytest.mark.filterwarnings("ignore::dit.inference.UndersamplingWarning")
def test_jackknife_matches_leaving_out_each_observation(order):
    samples = np.repeat([0, 1, 2], [3, 1, 7])
    n = len(samples)
    estimate = renyi_entropy_from_counts(np.bincount(samples), order)
    leave_one_out = [renyi_entropy_from_counts(np.bincount(np.delete(samples, i)), order) for i in range(n)]
    expected = n * estimate - (n - 1) * np.mean(leave_one_out)
    assert renyi_entropy_from_counts(np.bincount(samples), order, "jackknife") == pytest.approx(expected)


def test_jackknife_single_observation():
    with pytest.warns(UndersamplingWarning):
        assert renyi_entropy_from_counts([0, 1], 2, "jackknife") == 0.0


@pytest.mark.parametrize(("order", "p"), [(2, 5 / 21), (3.0, 1 / 35)])
@pytest.mark.filterwarnings("ignore::dit.inference.UndersamplingWarning")
def test_power_sum_counts_matching_subsets(order, p):
    assert renyi_entropy_from_counts([3, 0, 2, 2], order, "power_sum") == pytest.approx(-log2(p) / (order - 1))


@pytest.mark.parametrize("order", [2, 3])
@pytest.mark.filterwarnings("ignore::dit.inference.UndersamplingWarning")
def test_power_sum_is_unbiased_before_the_log(order):
    p = np.array([0.75, 0.25])
    expectation = 0.0
    for sample in product(range(2), repeat=4):
        counts = np.bincount(sample)
        if counts.max() < order:
            continue  # The raw power-sum estimate is zero.
        h = renyi_entropy_from_counts(counts, order, "power_sum")
        expectation += np.prod(p[list(sample)]) * 2 ** ((1 - order) * h)
    assert expectation == pytest.approx(np.sum(p**order))


def test_power_sum_does_not_underflow():
    # Only the two single-outcome subsets match, so P = 2 / choose(2000, 1000).
    expected = ((lgamma(2001) - 2 * lgamma(1001)) / log(2) - 1) / 999
    assert renyi_entropy_from_counts([1000, 1000], 1000, "power_sum") == pytest.approx(expected)


def test_power_sum_near_one():
    # An order-2 subset fails to match exactly when it includes the singleton.
    n = 2**63
    expected = 2 / ((n + 1) * log(2))
    assert renyi_entropy_from_counts(np.array([n, 1], dtype=np.uint64), 2, "power_sum") == pytest.approx(
        expected, rel=1e-12, abs=0
    )


def test_estimators_have_separate_registry():
    assert set(RENYI_ENTROPY_ESTIMATORS) == {"plugin", "jackknife", "power_sum"}
    with pytest.raises(ValueError, match="Unknown estimator"):
        renyi_entropy_from_counts([10, 10], 2, "miller_madow")


@pytest.mark.parametrize("counts", [[], [0, 0], [[1, 2]], [10, -1], [10, 0.5], [10, np.nan], [10, np.inf], [1 + 2j]])
def test_invalid_counts(counts):
    with pytest.raises(ValueError, match="counts"):
        renyi_entropy_from_counts(counts, 2)


@pytest.mark.parametrize("order", [-1, -np.inf, np.nan, 2j, "2"])
def test_invalid_order(order):
    with pytest.raises(ValueError, match="order"):
        renyi_entropy_from_counts([10, 10], order)


@pytest.mark.parametrize("order", [0, 1, 1.5, 2.5, np.inf])
def test_power_sum_requires_integer_order_at_least_two(order):
    with pytest.raises(ValueError, match="integer order"):
        renyi_entropy_from_counts([10, 10], order, "power_sum")


@pytest.mark.parametrize(("counts", "order"), [([1, 1, 1], 2), ([2, 2], 3), ([2], 3)])
def test_power_sum_without_enough_repeats(counts, order):
    with pytest.raises(ValueError, match="at least `order` times"):
        renyi_entropy_from_counts(counts, order, "power_sum")


def test_jackknife_rejects_infinity():
    with pytest.raises(ValueError, match="finite order"):
        renyi_entropy_from_counts([10, 10], np.inf, "jackknife")


@pytest.fixture(
    scope="module",
    params=[pytest.param([0.25] * 4, id="uniform"), pytest.param([0.55, 0.25, 0.15, 0.05], id="skewed")],
)
def sampled_distribution(request):
    dist = Distribution(request.param)
    rng = np.random.default_rng(376)
    counts = [get_counts(dist.rand(2048, rng=rng), length=1) for _ in range(128)]
    return dist, counts


@pytest.mark.parametrize(
    ("order", "estimator"),
    [(order, estimator) for estimator in ("plugin", "jackknife") for order in (0, 0.5, 1, 2, 2.5, 3)]
    + [(np.inf, "plugin"), (2, "power_sum"), (3, "power_sum")],
)
def test_estimators_on_iid_samples(sampled_distribution, order, estimator):
    dist, count_vectors = sampled_distribution
    truth = renyi_entropy(dist, order)
    estimates = np.array([renyi_entropy_from_counts(counts, order, estimator) for counts in count_vectors])
    rmse = np.sqrt(np.mean((estimates - truth) ** 2))
    # Allow sampling noise without expecting either correction to beat the plug-in.
    assert rmse < 0.10, f"{estimator} RMSE at order {order}: {rmse:.4f} bits"

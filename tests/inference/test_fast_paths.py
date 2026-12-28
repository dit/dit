"""
Tests that the counting fast paths of the sample-based estimators agree with the
sorting (or per-outcome) computations they replace.
"""

import warnings
from collections import Counter

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.special import digamma, gammaln, polygamma

from dit.inference import Trials, conditional_mutual_information, entropy_from_counts, jackknife_entropy
from dit.inference._symbols import dense_codes, standardize_trials, word_codes, word_counts
from dit.inference.estimators import _dense


@settings(max_examples=50, deadline=None)
@given(
    st.sampled_from([np.int8, np.int64, np.uint8, np.uint64, bool]),
    st.lists(st.integers(0, 120), min_size=1, max_size=200),
    st.integers(0, 10**6),
)
def test_dense_codes_match_unique(dtype, values, offset):
    values = (
        np.array(values) % 2 if dtype is bool else np.array(values) + (offset if dtype in (np.int64, np.uint64) else 0)
    )
    values = values.astype(dtype)
    uniques, inverse = np.unique(values, return_inverse=True)
    codes, labels = dense_codes(values)
    assert np.array_equal(codes, inverse)
    assert np.array_equal(labels, uniques)
    assert labels.dtype == values.dtype


@pytest.mark.parametrize(
    "values",
    [
        np.array([10**15, -(10**15), 3]),
        np.array([0.5, -1.0, 0.5]),
        np.array(["b", "a", "b"]),
        np.array([], dtype=int),
    ],
)
def test_dense_codes_fallback(values):
    uniques, inverse = np.unique(values, return_inverse=True)
    codes, labels = dense_codes(values)
    assert np.array_equal(codes, inverse)
    assert np.array_equal(labels, uniques)


@settings(max_examples=50, deadline=None)
@given(st.lists(st.tuples(st.integers(-3, 3), st.integers(0, 2), st.integers(0, 10**9)), min_size=1, max_size=100))
def test_dense_rows_rank_lexicographically(rows):
    rows = np.array(rows)
    _, inverse = np.unique(rows, axis=0, return_inverse=True)
    assert np.array_equal(_dense(rows), inverse.ravel())


@settings(max_examples=50, deadline=None)
@given(st.lists(st.integers(0, 3), min_size=1, max_size=200), st.integers(0, 4), st.sampled_from([4, 40]))
def test_word_counts_match_unique(seq, L, M):
    ids = word_codes(np.array(seq), L, M)
    expected = np.unique(ids, return_counts=True)[1] if len(ids) else np.zeros(0)
    assert np.array_equal(word_counts(np.array(seq), L, M), expected)


@pytest.mark.parametrize(
    "data",
    [
        [3, 1, 3, 7],
        np.array([True, False, True]),
        Trials([np.array([5, 2]), np.array([2, 9, 9])]),
        Trials([[0, 1], [1.5, 0]]),
        "abca",
        np.array([[0, 1], [1, 0], [0, 1]]),
    ],
)
def test_standardize_trials_matches_symbol_sort(data):
    sequences = list(data) if isinstance(data, Trials) else [data]
    symbols = [
        [tuple(r) for r in np.asarray(s)] if np.asarray(s).ndim > 1 else np.asarray(s).tolist() for s in sequences
    ]
    alphabet = sorted(set().union(*map(set, symbols)))
    trials, labels = standardize_trials(data)
    assert labels == alphabet
    assert [type(s) for s in labels] == [type(s) for s in alphabet]
    assert [t.tolist() for t in trials] == [[alphabet.index(s) for s in seq] for seq in symbols]


def _plugin_cmi(x, y, z):
    """
    The plug-in I[x : y | z] in bits from Counters of the joint outcomes.
    """

    def H(*columns):
        counts = np.array(list(Counter(zip(*columns, strict=True)).values()), dtype=float)
        p = counts / counts.sum()
        return -np.sum(p * np.log2(p))

    return H(x, z) + H(y, z) - H(x, y, z) - H(z)


@pytest.mark.parametrize("alphabet", [4, 60])  # the joint table is counted directly, or too large and ranked
def test_cmi_matches_plugin_definition(alphabet):
    rng = np.random.default_rng(0)
    x = rng.integers(0, alphabet, 2000) * 1000
    y = (x // 1000 + rng.integers(0, 3, 2000)) % alphabet
    z = rng.integers(0, alphabet, 2000) - 7
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert conditional_mutual_information(x, y, z) == pytest.approx(_plugin_cmi(x, y, z), abs=1e-12)
        assert conditional_mutual_information(x, y) == pytest.approx(_plugin_cmi(x, y, np.zeros_like(x)), abs=1e-12)


def _nsb_per_outcome(counts, K):
    """
    The NSB estimate (nats), summing over every outcome rather than every distinct count.
    """
    N, unseen = counts.sum(), K - len(counts)
    log_beta = np.linspace(-12.0, 8.0, 4001)
    beta = np.exp(log_beta)
    Kb = K * beta
    c = counts[:, None] + beta[None, :]
    log_w = (
        (gammaln(Kb) - gammaln(N + Kb) + np.sum(gammaln(c), axis=0) - len(counts) * gammaln(beta))
        + np.log(K * polygamma(1, Kb + 1) - polygamma(1, beta + 1))
        + log_beta
    )
    w = np.exp(log_w - log_w.max())
    mean = digamma(N + Kb + 1) - (np.sum(c * digamma(c + 1), axis=0) + unseen * beta * digamma(beta + 1)) / (N + Kb)
    return np.sum(w * mean) / np.sum(w)


@pytest.mark.parametrize("K", [None, 60])
def test_nsb_matches_per_outcome_sums(K):
    counts = np.array([1, 1, 1, 2, 2, 3, 5, 5, 8, 13, 1, 2], dtype=float)
    K_ = len(counts) if K is None else K
    expected = _nsb_per_outcome(counts, K_) / np.log(2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert entropy_from_counts(counts, "nsb", K) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("estimator", ["plugin", "miller_madow", "chao_shen", "zhang"])
def test_jackknife_with_repeated_counts(estimator):
    counts = np.array([4.0, 2, 1, 2, 1, 1, 4])
    N = counts.sum()

    def H(c):
        return entropy_from_counts(c[c > 0], estimator)

    loo = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i, n in enumerate(counts):
            reduced = counts.copy()
            reduced[i] -= 1
            loo += [H(reduced)] * int(n)
        h, var = jackknife_entropy(counts, estimator)
        assert h == pytest.approx(N * H(counts) - (N - 1) * np.mean(loo), rel=1e-12)
    assert var == pytest.approx((N - 1) / N * np.sum((np.array(loo) - np.mean(loo)) ** 2), rel=1e-10)

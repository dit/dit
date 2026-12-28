"""
Tests for dit.inference.counts
"""

from collections import Counter

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from dit import Distribution
from dit.inference import Trials, distribution_from_data, get_counts


def _window_counts(trials, L):
    """
    Counter of the overlapping length-`L` windows of each trial.
    """
    counts = Counter()
    for t in trials:
        counts.update(tuple(t[i : i + L]) for i in range(len(t) - L + 1))
    return counts


@settings(max_examples=50, deadline=None)
@given(st.lists(st.lists(st.integers(-2, 2), max_size=30), min_size=1, max_size=4), st.integers(1, 4))
def test_counts_match_window_counter(trials, L):
    expected = _window_counts(trials, L)
    data = Trials(trials) if len(trials) > 1 else trials[0]
    assert get_counts(data, L).tolist() == [expected[w] for w in sorted(expected)]
    if expected:
        d = distribution_from_data(data, L, base="linear")
        total = sum(expected.values())
        outcomes = [w[0] for w in sorted(expected)] if L == 1 else sorted(expected)
        assert list(d.outcomes) == outcomes
        assert np.allclose(d.pmf, [expected[w] / total for w in sorted(expected)])


def test_counts_edge_lengths():
    assert get_counts([0, 1, 1], 0).tolist() == [4]
    assert get_counts([0, 1], 3).tolist() == []


def test_dfd_string():
    d = distribution_from_data("0110", 2, base="linear")
    assert d.is_approx_equal(Distribution([("0", "1"), ("1", "0"), ("1", "1")], [1 / 3, 1 / 3, 1 / 3]))


def test_dfd():
    """
    Test distribution_from_data.
    """
    data = [0, 0, 0, 1, 1, 1]
    d1 = Distribution([(0,), (1,)], [1 / 2, 1 / 2])
    d2 = Distribution([(0, 0), (0, 1), (1, 1)], [2 / 5, 1 / 5, 2 / 5])
    d1_ = distribution_from_data(data, 1, base="linear")
    d2_ = distribution_from_data(data, 2, base="linear")
    assert d1.is_approx_equal(d1_)
    assert d2.is_approx_equal(d2_)


def test_dfd_zero_probability_events():
    """
    Events that never occur in the data should get p=0, not p=1.
    """
    # data=[0,1] has one window (0,1); (0,0), (1,0), (1,1) never occur
    data = [0, 1]
    d = distribution_from_data(data, L=2, trim=False, base="linear")
    assert d[(0, 0)] == 0.0
    assert d[(0, 1)] == 1.0
    assert d[(1, 0)] == 0.0
    assert d[(1, 1)] == 0.0


def test_dfd_three_variables():
    """
    With shape (N, 3) and L=1, should get a 3-variable distribution, not just first column.
    """
    data = np.array([[0, 0, 0], [0, 1, 1], [1, 0, 1], [1, 1, 0], [0, 0, 0]])
    d = distribution_from_data(data, L=1, base="linear")
    # Should have 3 variables (outcome_length), not 1
    assert d.outcome_length() == 3
    # Outcomes should be 3-tuples
    assert all(len(o) == 3 for o in d.outcomes)

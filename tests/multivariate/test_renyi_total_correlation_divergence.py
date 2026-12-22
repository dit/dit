"""Divergence-based Rényi total correlation and its distinction from entropy TC."""

import numpy as np
import pytest

import dit
from dit.divergences import renyi_divergence
from dit.exceptions import ditException
from dit.multivariate import renyi_total_correlation as rtc
from dit.multivariate import total_correlation

ORDERS = [0, 0.5, 1, 2, 10, 1100, np.inf]


@pytest.mark.parametrize("order", ORDERS)
def test_product_reference(order):
    """Compare against an explicitly specified, nonuniform product reference."""
    d = dit.Distribution(["00", "01", "10"], [0.8, 0.1, 0.1])
    q = dit.Distribution(["00", "01", "10", "11"], [0.81, 0.09, 0.09, 0.01])
    assert rtc(d, order, method="divergence") == pytest.approx(renyi_divergence(d, q, order))


def test_negative_entropy_difference():
    """The two definitions are genuinely different, not equivalent formulas."""
    d = dit.Distribution(["00", "01", "10"], [0.8, 0.1, 0.1])
    assert rtc(d, 2) == pytest.approx(np.log2(0.66 / 0.82**2))
    assert rtc(d, 2) < 0
    assert rtc(d, 2, method="divergence") == pytest.approx(np.log2(82 / 81))
    assert rtc(d, 2, method="entropy") == rtc(d, 2)


@pytest.mark.parametrize("order", ORDERS)
def test_independent_nonuniform(order):
    """Nonuniform independent marginals give zero at all orders."""
    d = dit.Distribution(["00", "01", "10", "11"], [0.12, 0.18, 0.28, 0.42])
    assert rtc(d, order, method="divergence") == pytest.approx(0, abs=1e-12)


@pytest.mark.parametrize("groups", [None, [[2], [0, 1]], [[1]], [[0, 1], [1, 2]]])
def test_shannon_groups(groups):
    """Grouping, reordering, subsets, and overlapping groups retain Shannon TC."""
    d = dit.Distribution(["000", "011", "101", "110"], [0.4, 0.3, 0.2, 0.1])
    assert rtc(d, 1, rvs=groups, method="divergence") == pytest.approx(total_correlation(d, rvs=groups))


def test_names_and_log_base():
    """Named and index-based groups agree, including for log probabilities."""
    d = dit.Distribution(["000", "011", "101", "110"], [0.4, 0.3, 0.2, 0.1])
    expected = rtc(d, 2, rvs=[[2], [0, 1]], method="divergence")
    d.set_rv_names(["A", "B", "C"])
    assert rtc(d, 2, rvs=[["C"], ["A", "B"]], method="divergence") == pytest.approx(expected)
    d.set_base("e")
    assert rtc(d, 2, method="divergence") == pytest.approx(
        rtc(d.copy(base="linear"), 2, method="divergence") * np.log(2)
    )


def test_zero_order_full_support():
    """Zero-order dependence is only a support test."""
    d = dit.Distribution(["00", "01", "10", "11"], [0.4, 0.1, 0.1, 0.4])
    assert rtc(d, 0, method="divergence") == pytest.approx(0)
    assert rtc(d, 1, method="divergence") > 0


@pytest.mark.parametrize("order", ORDERS)
def test_local_data_processing(order):
    """Discarding one coordinate of a group cannot increase dependence."""
    d = dit.Distribution(["000", "011", "101", "110"], [0.4, 0.3, 0.2, 0.1])
    before = rtc(d, order, rvs=[[0, 1], [2]], method="divergence")
    after = rtc(d, order, rvs=[[0], [2]], method="divergence")
    assert after <= before + 1e-12


@pytest.mark.parametrize("method", ["entropy", "divergence"])
@pytest.mark.parametrize("order", [-1, np.nan])
def test_invalid_order(method, order):
    with pytest.raises(ValueError):
        rtc(dit.example_dists.Xor(), order, method=method)


@pytest.mark.parametrize("order", ORDERS)
def test_dense_unused_symbols(order):
    """Explicit zero probabilities do not introduce spurious NaNs."""
    d = dit.Distribution(["00", "01", "10", "11"], [0.8, 0.2, 0, 0])
    d.make_dense()
    assert rtc(d, order, method="divergence") == pytest.approx(0, abs=1e-12)


def test_units(monkeypatch):
    """Composing unitful divergence must not square information units."""
    pytest.importorskip("pint")
    d = dit.Distribution(["00", "01", "10"], [0.8, 0.1, 0.1])
    expected = rtc(d, 2, method="divergence")
    monkeypatch.setitem(dit.ditParams, "units", True)
    value = rtc(d, 2, method="divergence")
    assert value.to("bit").magnitude == pytest.approx(expected)


def test_invalid_options():
    d = dit.example_dists.Xor()
    with pytest.raises(ValueError, match="method"):
        rtc(d, 2, method="unknown")
    with pytest.raises(ditException, match="Conditional"):
        rtc(d, 2, crvs=[2], method="divergence")

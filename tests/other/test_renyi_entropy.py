"""
Tests for dit.other.renyi_entropy.
"""

from fractions import Fraction

import numpy as np
import pytest

from dit import Distribution
from dit.example_dists import uniform
from dit.other import renyi_entropy


@pytest.mark.parametrize("alpha", [0, 1 / 2, 1, 2, 5, np.inf])
def test_renyi_entropy_1(alpha):
    """
    Test that the Renyi entropy of a uniform distirbution is indipendent of the
    order.
    """
    d = uniform(8)
    assert renyi_entropy(d, alpha) == pytest.approx(3)


@pytest.mark.parametrize("alpha", [0, 1 / 2, 1, 2, 5, np.inf])
def test_renyi_entropy_2(alpha):
    """
    Test the Renyi entropy of joint distributions.
    """
    d = Distribution(["00", "11", "22", "33"], [1 / 4] * 4)
    assert renyi_entropy(d, alpha) == pytest.approx(2)
    assert renyi_entropy(d, alpha, [0]) == pytest.approx(2)
    assert renyi_entropy(d, alpha, [1]) == pytest.approx(2)


@pytest.mark.parametrize("alpha", [-np.inf, -5, -1, -1 / 2, -0.0000001])
def test_renyi_entropy_3(alpha):
    """
    Test that negative orders raise ValueErrors.
    """
    d = uniform(8)
    with pytest.raises(ValueError, match="`order` must be a non-negative real number"):
        renyi_entropy(d, alpha)


@pytest.mark.parametrize(
    ("alpha", "value"),
    [
        (1 - 1e-12, 1.156779649447396),
        (1 - 1e-15, 1.15677964944704),
        (1 + 1e-15, 1.156779649447039),
        (1 + 1e-12, 1.1567796494466829),
        (Fraction(21, 20), 1.1391785917395845),
        (2, 0.8889686876112561),
        (100, 0.5197708816462204),
        (1100, 0.5150413922772831),
    ],
)
def test_renyi_entropy_4(alpha, value):
    """
    Test against 50-digit reference values, near order 1 and at large orders.
    The zero probability shouldn't matter.
    """
    d = Distribution(["0", "1", "2", "3"], [0.7, 0.2, 0.1, 0], trim=False)
    assert renyi_entropy(d, alpha) == pytest.approx(value, rel=1e-12)


@pytest.mark.parametrize(("n", "alpha"), [(2, 1100), (100, 200), (10_000, 100)])
def test_renyi_entropy_5(n, alpha):
    """
    Test that the Renyi entropy stays finite when every p**alpha underflows.
    """
    assert renyi_entropy(uniform(n), alpha) == pytest.approx(np.log2(n))

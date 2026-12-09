"""
Tests for dit.other.tsallis_entropy.
"""

from fractions import Fraction

import numpy as np
import pytest

from dit import Distribution
from dit.other import tsallis_entropy


@pytest.mark.parametrize("q", np.arange(-2, 2.5, 0.5))
def test_tsallis_entropy_1(q):
    """
    Test the pseudo-additivity property.
    """
    d = Distribution(["00", "01", "02", "10", "11", "12"], [1 / 6] * 6)
    S_AB = tsallis_entropy(d, q)
    S_A = tsallis_entropy(d, q, [0])
    S_B = tsallis_entropy(d, q, [1])
    pa_prop = S_A + S_B + (1 - q) * S_A * S_B
    assert pytest.approx(pa_prop) == S_AB


@pytest.mark.parametrize(
    ("q", "value"),
    [
        (1 - 1e-12, 0.801818552543906),
        (1 - 1e-15, 0.8018185525433379),
        (1 + 1e-15, 0.8018185525433367),
        (1 + 1e-12, 0.8018185525427686),
        (Fraction(21, 20), 0.7742341239692867),
        (2, 0.46),
        (100, 0.010101010101010098),
        (1100, 0.0009099181073703367),
    ],
)
def test_tsallis_entropy_2(q, value):
    """
    Test against 50-digit reference values, near order 1 and at large orders.
    The zero probability shouldn't matter.
    """
    d = Distribution(["0", "1", "2", "3"], [0.7, 0.2, 0.1, 0], trim=False)
    assert tsallis_entropy(d, q) == pytest.approx(value, rel=1e-12)

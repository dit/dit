"""
Tests for dit.multivariate.secret_key_agreement.minimal_intrinsic_mutual_information.
"""

import pytest

from dit.example_dists.intrinsic import *
from dit.exceptions import ditException
from dit.multivariate import entropy
from dit.multivariate.secret_key_agreement.intrinsic_mutual_informations import intrinsic_total_correlation
from dit.multivariate.secret_key_agreement.minimal_intrinsic_mutual_informations import (
    MinimalIntrinsicTotalCorrelation,
    minimal_intrinsic_caekl_mutual_information,
    minimal_intrinsic_dual_total_correlation,
    minimal_intrinsic_total_correlation,
)
from tests._backends import backends


@pytest.mark.flaky(reruns=5)
@pytest.mark.parametrize("backend", backends)
@pytest.mark.parametrize("dist", [intrinsic_1, intrinsic_2, intrinsic_3])
def test_1(dist, backend):
    """
    Test against known values.
    """
    mimi = minimal_intrinsic_total_correlation(dist, [[0], [1]], [2], bounds=(3,), niter=100, backend=backend)
    assert mimi == pytest.approx(dist.secret_rate, abs=1e-2)


@pytest.mark.flaky(reruns=5)
@pytest.mark.parametrize("backend", backends)
@pytest.mark.parametrize("dist", [intrinsic_1, intrinsic_2, intrinsic_3])
def test_2(dist, backend):
    """
    Test against known values.
    """
    mimi = minimal_intrinsic_dual_total_correlation(dist, [[0], [1]], [2], bounds=(3,), niter=100, backend=backend)
    assert mimi == pytest.approx(dist.secret_rate, abs=1e-2)


@pytest.mark.flaky(reruns=5)
@pytest.mark.parametrize("backend", backends)
@pytest.mark.parametrize("dist", [intrinsic_1, intrinsic_2, intrinsic_3])
def test_3(dist, backend):
    """
    Test against known values.
    """
    mimi = minimal_intrinsic_caekl_mutual_information(dist, [[0], [1]], [2], bounds=(3,), niter=100, backend=backend)
    assert mimi == pytest.approx(dist.secret_rate, abs=1e-2)


@pytest.mark.flaky(reruns=5)
def test_dist():
    """
    Test that the construct dist is accurate.
    """
    mimi = MinimalIntrinsicTotalCorrelation(intrinsic_1, [[0], [1]], [2], bound=3)
    mimi.optimize()
    d = mimi.construct_distribution()
    assert entropy(d, [3]) == pytest.approx(1.5, abs=1e-2)


def test_never_above_intrinsic():
    """
    One run starts from the optimal corruption of Z for the intrinsic mutual
    information, where the objective equals it. On this source the runs from
    random starts alone stopped at 0.02826 bits, above the 0.02749 bits of the
    intrinsic mutual information. The intrinsic optimizer itself can stop at
    different values on different platforms, so the result is compared with the
    intrinsic value found from the same random numbers, not with a fixed value.
    """
    dist = doubly_symmetric_binary_erasure(0.6, 0.99)
    imi = intrinsic_total_correlation(dist, [[0], [1]], [2], rng=0)
    # with no bounds, that run is the only one, and it draws the same random numbers
    mimi = minimal_intrinsic_total_correlation(dist, [[0], [1]], [2], bounds=(), rng=0)
    assert mimi <= imi + 1e-12
    # after one bound, it is the second run, and draws those of rng + 1
    imi = intrinsic_total_correlation(dist, [[0], [1]], [2], rng=1)
    mimi = minimal_intrinsic_total_correlation(dist, [[0], [1]], [2], bounds=(2,), rng=0)
    assert mimi <= imi + 1e-12


def test_failure():
    """
    Test that things fail with no CRV specified.
    """
    with pytest.raises(ditException):
        MinimalIntrinsicTotalCorrelation(intrinsic_1, [[0], [1]])

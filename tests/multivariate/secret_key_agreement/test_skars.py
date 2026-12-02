"""
Test the hierarchy of secret key agreement rates.
"""

from itertools import pairwise

import numpy as np
import pytest
from hypothesis import given, settings

from dit import Distribution
from dit.distconst import uniform
from dit.multivariate import total_correlation
from dit.multivariate.secret_key_agreement import (
    # reduced_intrinsic_mutual_information,
    intrinsic_mutual_information,
    lower_intrinsic_mutual_information,
    minimal_intrinsic_mutual_information,
    necessary_intrinsic_mutual_information,
    no_communication_skar,
    one_way_skar,
    relaxed_two_part_intrinsic_mutual_information,
    secrecy_capacity_skar,
    upper_intrinsic_mutual_information,
)
from dit.multivariate.secret_key_agreement.secrecy_capacity import secrecy_capacity
from dit.pid import PID_BROJA
from dit.utils.testing import distributions
from tests._backends import backends

eps = 1e-3


@pytest.mark.parametrize("backend", backends)
@settings(max_examples=5)
@given(dist=distributions(alphabets=(2,) * 3))
def test_hierarchy(dist, backend):
    """
    Test that the bounds are ordered correctly.
    """
    ncskar = no_communication_skar(dist, [0], [1], [2])
    limi = lower_intrinsic_mutual_information(dist, [[0], [1]], [2])
    sc = secrecy_capacity_skar(dist, [[0], [1]], [2], backend=backend)
    nimi = necessary_intrinsic_mutual_information(dist, [[0], [1]], [2], backend=backend)
    mimi = minimal_intrinsic_mutual_information(dist, [[0], [1]], [2], backend=backend)
    rtpimi = relaxed_two_part_intrinsic_mutual_information(dist, [[0], [1]], [2], backend=backend)
    # rimi = reduced_intrinsic_mutual_information(dist, [[0], [1]], [2])
    imi = intrinsic_mutual_information(dist, [[0], [1]], [2], backend=backend)
    uimi = upper_intrinsic_mutual_information(dist, [[0], [1]], [2])

    assert ncskar + eps >= 0
    assert limi + eps >= 0
    assert ncskar <= sc + eps
    assert limi <= sc + eps
    assert sc <= nimi + eps
    assert nimi <= rtpimi + eps
    assert rtpimi <= mimi + eps
    # assert mimi <= rimi + eps
    # assert rimi <= imi + eps
    assert mimi <= imi + eps
    assert imi <= uimi + eps


@pytest.mark.parametrize(("shape", "seed"), [((2, 2, 2), 5), ((2, 3, 2), 3), ((3, 2, 3), 0)])
def test_unique_information_chain(shape, seed):
    """
    Theorem 9 of Banerjee (2025): with Alice's X as the target and Eve's Z as
    the other source, the unique information of Bob's Y lies between the
    one-way rate from Alice and the minimal intrinsic mutual information.
    """
    rng = np.random.default_rng(seed)
    pmf = rng.dirichlet(np.full(np.prod(shape), 0.5))
    dist = Distribution([tuple(str(i) for i in o) for o in np.ndindex(*shape)], pmf)
    chain = [
        ("secrecy capacity", secrecy_capacity(dist, [0], [1], [2], rng=seed)),
        ("one-way rate", one_way_skar(dist, [0], [1], [2])),
        ("unique information", PID_BROJA(dist, [[1], [2]], [0]).get_pi(((1,),))),
        ("minimal", minimal_intrinsic_mutual_information(dist, [[0], [1]], [2], rng=seed)),
        ("intrinsic", intrinsic_mutual_information(dist, [[0], [1]], [2], rng=seed)),
        ("conditional", total_correlation(dist, [[0], [1]], [2])),
    ]
    for (name_a, a), (name_b, b) in pairwise(chain):
        assert a <= b + 1e-6, f"{name_a} {a} > {name_b} {b}"


def test_no_communication_exceeds_lower_intrinsic():
    """
    The no-communication rate and the lower intrinsic mutual information are
    incomparable: here X = (W, A), Y = (W, B), Z = (A, B) for independent bits
    W, A, B, so Alice and Bob share W secretly but each pairwise mutual
    information is 1 bit.
    """
    outcomes = [(w + a, w + b, a + b) for w in "01" for a in "01" for b in "01"]
    dist = uniform(outcomes)
    assert no_communication_skar(dist, [0], [1], [2]) == pytest.approx(1)
    assert lower_intrinsic_mutual_information(dist, [[0], [1]], [2]) == pytest.approx(0)
    assert secrecy_capacity_skar(dist, [[0], [1]], [2]) == pytest.approx(1, abs=1e-4)

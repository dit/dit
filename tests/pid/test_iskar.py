"""
Tests for dit.pid.iskar.
"""

import pytest

from dit import Distribution
from dit.pid.distributions import bivariates
from dit.pid.measures.iskar import (
    PID_SKAR_nw,
    PID_SKAR_owa,
    PID_SKAR_owa_UI,
    PID_SKAR_owb,
    PID_SKAR_owb_UI,
    PID_SKAR_tw,
    PID_SKAR_tw_UI,
)

# the Problem distribution of James et al., Fig. 1, on which the one-way rates, source to
# target, are 0 and 1/2, which imply the redundancies 0.311 and 0
PROBLEM = Distribution(["000", "011", "020", "101"], [1 / 4] * 4)

# T a biased bit, X0 an erasure of it and X1 a flip of it, on which the one-way rates, target
# to source, are inconsistent
ERASURE_FLIP = Distribution(["000", "111", "200", "201", "210", "211"], [n / 390 for n in (192, 16, 132, 3, 36, 11)])


def test_pid_nw1():
    """
    Test idep on a generic distribution.
    """
    d = bivariates["sum"]
    pid = PID_SKAR_nw(d, ((0,), (1,)), (2,))
    assert pid[((0,), (1,))] == pytest.approx(0.5, abs=1e-4)
    assert pid[((0,),)] == pytest.approx(0.0, abs=1e-4)
    assert pid[((1,),)] == pytest.approx(0.0, abs=1e-4)
    assert pid[((0, 1),)] == pytest.approx(1.0, abs=1e-4)


@pytest.mark.flaky(reruns=5)
def test_pid_owa1():
    """
    Test idep on a generic distribution.
    """
    d = bivariates["pnt. unq."]
    pid = PID_SKAR_owa(d, ((0,), (1,)), (2,))
    assert pid[((0,), (1,))] == pytest.approx(0.0, abs=1e-4)
    assert pid[((0,),)] == pytest.approx(0.5, abs=1e-4)
    assert pid[((1,),)] == pytest.approx(0.5, abs=1e-4)
    assert pid[((0, 1),)] == pytest.approx(0.0, abs=1e-4)


@pytest.mark.flaky(reruns=5)
def test_pid_owb1():
    """
    Test idep on a generic distribution.
    """
    d = bivariates["pnt. unq."]
    pid = PID_SKAR_owb(d, ((0,), (1,)), (2,))
    assert pid[((0,), (1,))] == pytest.approx(0.5, abs=1e-4)
    assert pid[((0,),)] == pytest.approx(0.0, abs=1e-4)
    assert pid[((1,),)] == pytest.approx(0.0, abs=1e-4)
    assert pid[((0, 1),)] == pytest.approx(0.5, abs=1e-4)


@pytest.mark.flaky(reruns=5)
def test_pid_owb2():
    """
    Test idep on a generic distribution.
    """
    d = bivariates["prob. 2"]
    pid = PID_SKAR_owb(d, ((0,), (1,)), (2,))
    assert pid[((0,), (1,))] == pytest.approx(0.31128, abs=1e-4)
    assert pid[((0,),)] == pytest.approx(0.0, abs=1e-4)
    assert pid[((1,),)] == pytest.approx(0.18872, abs=1e-4)
    assert pid[((0, 1),)] == pytest.approx(0.5, abs=1e-4)


@pytest.mark.flaky(reruns=5)
def test_pid_tw1():
    """
    Test idep on a generic distribution.
    """
    d = bivariates["erase"]
    pid = PID_SKAR_tw(d, ((0,), (1,)), (2,))
    assert pid[((0,), (1,))] == pytest.approx(0.125, abs=1e-4)
    assert pid[((0,),)] == pytest.approx(0.125, abs=1e-4)
    assert pid[((1,),)] == pytest.approx(0.125, abs=1e-4)
    assert pid[((0, 1),)] == pytest.approx(0.0, abs=1e-4)


def test_pid_owa_constant_source():
    """
    A constant source used to hang the one-way rate.
    """
    d = Distribution(["000", "101"], [1 / 2, 1 / 2])
    pid = PID_SKAR_owa(d)
    assert pid[((0,), (1,))] == pytest.approx(0.0, abs=1e-6)
    assert pid[((0,),)] == pytest.approx(1.0, abs=1e-4)


@pytest.mark.flaky(reruns=5)
def test_pid_owa_ui():
    """
    The UI construction makes the one-way rates, source to target, consistent: the
    redundancy is the smaller of the 0.311 and 0 they imply.
    """
    assert not PID_SKAR_owa(PROBLEM).consistent
    pid = PID_SKAR_owa_UI(PROBLEM)
    assert pid.consistent
    assert pid[((0,), (1,))] == pytest.approx(0.0, abs=1e-4)
    assert pid[((0,),)] == pytest.approx(0.31128, abs=1e-4)
    assert pid[((1,),)] == pytest.approx(0.5, abs=1e-4)
    assert pid[((0, 1),)] == pytest.approx(0.18872, abs=1e-4)


@pytest.mark.flaky(reruns=5)
def test_pid_owb_ui():
    """
    The UI construction makes the one-way rates, target to source, consistent: the rate of
    X1 is 0.00672, and the redundancy is the 0.16226 it implies.
    """
    assert not PID_SKAR_owb(ERASURE_FLIP).consistent
    pid = PID_SKAR_owb_UI(ERASURE_FLIP)
    assert pid.consistent
    assert pid.nonnegative
    assert pid[((0,), (1,))] == pytest.approx(0.16226, abs=1e-4)
    assert pid[((1,),)] == pytest.approx(0.00672, abs=1e-4)


@pytest.mark.flaky(reruns=5)
def test_pid_tw_ui():
    """
    On a distribution where the two-way rates are consistent, the UI construction changes
    nothing.
    """
    d = bivariates["erase"]
    pid = PID_SKAR_tw_UI(d)
    assert pid[((0,), (1,))] == pytest.approx(0.125, abs=1e-4)
    assert pid[((0,),)] == pytest.approx(0.125, abs=1e-4)
    assert pid[((1,),)] == pytest.approx(0.125, abs=1e-4)
    assert pid[((0, 1),)] == pytest.approx(0.0, abs=1e-4)


@pytest.mark.flaky(reruns=5)
def test_pid_tw_ui_unknown_rate():
    """
    The two-way rate of X0 is not determined, but its bounds suffice: X1 implies no
    redundancy at all.
    """
    pid = PID_SKAR_tw_UI(PROBLEM)
    assert pid.complete
    assert pid[((0,), (1,))] == pytest.approx(0.0, abs=1e-4)
    assert pid[((0,),)] == pytest.approx(0.31128, abs=1e-4)
    assert pid[((1,),)] == pytest.approx(0.5, abs=1e-4)

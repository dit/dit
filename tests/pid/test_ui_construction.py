"""
Tests for the UI construction of dit.pid.pid.BaseUIConstructionPID.
"""

import numpy as np
import pytest

from dit.pid.distributions import bivariates
from dit.pid.pid import BaseUIConstructionPID, BaseUniquePID

# on 'and', I(Xi : T) = 0.311278 and I(Xi : T | Xj) = 0.5 for each source
AND = bivariates["and"]
MI = 0.311278
TOTAL = 0.811278
NODES = [((0,), (1,)), ((0,),), ((1,),), ((0, 1),)]


class PID_Stub(BaseUIConstructionPID):
    """
    The UI construction of a premeasure given directly, one value per source.
    """

    _name = "I_stub"

    @staticmethod
    def _measure(d, sources, target, deltas):
        return dict(zip(sources, deltas, strict=True))


class PID_StubUnique(BaseUniquePID):
    """
    The same premeasure, taken as unique informations.
    """

    _name = "I_stub_unique"

    @staticmethod
    def _measure(d, sources, target, deltas):
        return dict(zip(sources, deltas, strict=True))


def test_inconsistent_premeasure():
    """
    Unique informations which imply different redundancies give a consistent decomposition,
    whose redundancy is the smaller.
    """
    assert not PID_StubUnique(AND, deltas=(0.1, 0.2)).consistent
    pid = PID_Stub(AND, deltas=(0.1, 0.2))
    assert pid.consistent
    assert pid.nonnegative
    assert pid.get_red(((0,), (1,))) == pytest.approx(MI - 0.2, abs=1e-6)
    assert pid.get_pi(((0,),)) == pytest.approx(0.2, abs=1e-6)
    assert pid.get_pi(((1,),)) == pytest.approx(0.2, abs=1e-6)
    assert pid.get_pi(((0, 1),)) == pytest.approx(0.3, abs=1e-6)


@pytest.mark.parametrize("deltas", [(0.0, 0.0), (0.2, 0.2), (MI, MI)])
def test_consistent_premeasure(deltas):
    """
    A consistent premeasure within the bounds is left unchanged: the decomposition is the one
    it gives as unique informations.
    """
    unique, pid = PID_StubUnique(AND, deltas=deltas), PID_Stub(AND, deltas=deltas)
    assert unique.consistent
    assert unique.nonnegative
    for node in NODES:
        assert pid.get_pi(node) == pytest.approx(unique.get_pi(node), abs=1e-9)


def test_consistent_premeasure_negative():
    """
    A consistent premeasure whose decomposition has a negative atom lies outside the bounds, so
    clipping changes it.
    """
    unique, pid = PID_StubUnique(AND, deltas=(0.55, 0.55)), PID_Stub(AND, deltas=(0.55, 0.55))
    assert unique.consistent
    assert not unique.nonnegative
    assert pid.nonnegative
    assert pid.get_red(((0,), (1,))) == pytest.approx(0.0, abs=1e-6)
    assert pid.get_pi(((0, 1),)) == pytest.approx(TOTAL - 2 * MI, abs=1e-6)


def test_interval_determined():
    """
    A premeasure known only to lie in an interval gives the redundancy when the other
    source's term is smaller throughout.
    """
    pid = PID_Stub(AND, deltas=((0.1, 0.15), 0.25))
    assert pid.complete
    assert pid.get_red(((0,), (1,))) == pytest.approx(MI - 0.25, abs=1e-6)


def test_interval_undetermined():
    """
    An interval which leaves the smaller term unknown leaves the redundancy unknown.
    """
    pid = PID_Stub(AND, deltas=((0.1, 0.3), 0.2))
    assert np.isnan(pid.get_red(((0,), (1,))))
    assert not pid.complete


def test_nan_premeasure():
    """
    An unknown premeasure lies between 0 and min{I(Xi : T), I(Xi : T | Xj)}, which here is
    enough, since the other source implies no redundancy at all.
    """
    pid = PID_Stub(AND, deltas=(np.nan, MI))
    assert pid.get_red(((0,), (1,))) == pytest.approx(0.0, abs=1e-6)
    assert pid.get_pi(((0, 1),)) == pytest.approx(TOTAL - 2 * MI, abs=1e-6)


def test_clipping():
    """
    Premeasures outside of [0, min{I(Xi : T), I(Xi : T | Xj)}] are clipped, so that the atoms
    are nonnegative.
    """
    pid = PID_Stub(AND, deltas=(0.5, -0.1))
    assert pid.nonnegative
    assert pid.get_red(((0,), (1,))) == pytest.approx(0.0, abs=1e-6)
    assert pid.get_pi(((0,),)) == pytest.approx(MI, abs=1e-6)
    assert pid.get_pi(((1,),)) == pytest.approx(MI, abs=1e-6)


def test_units():
    """
    The redundancy is in the units of the distribution.
    """
    pid = PID_Stub(AND.copy(base=np.e), deltas=(0.1, 0.2))
    assert pid.get_red(((0,), (1,))) == pytest.approx(np.log(2) * (MI - 0.2), abs=1e-6)

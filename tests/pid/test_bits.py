"""
Every PID measure reports bits on a linear distribution.

These distributions fix the decomposition by their structure, and each kind of
atom is nonzero in one of them: redundancy when the sources are copies of the
target, unique information when the target is a copy of one source, and
synergy when it is their exclusive or. A measure computed in nats would be off
by a factor of ln 2. New measures are picked up from ``__all_pids``.
"""

import numpy as np
import pytest

from dit import Distribution
from dit.pid import (
    PED_CS,
    PED_MOS,
    PED_SX,
    PID_PM,
    PID_SX,
    ModifiedSynDisc,
    PhiID,
    SynDisc,
    max_unique_atoms,
    mmi_atoms,
)
from dit.pid.measures import __all_pids

from .test_degenerate import OPTIONS, SIGNED_INCOMPLETE

P = {0: 1 / 2, 1: 1 / 4, 2: 1 / 4}  # 1.5 bits of entropy
LOG2_3 = np.log2(3)
SX_UNQ = (5 - np.log2(15)) / 2


def _from_table(table):
    return Distribution(list(table), list(table.values()))


COPY = _from_table({(x, x): p for x, p in P.items()})
RDN = _from_table({(x, x, x): p for x, p in P.items()})
UNQ = _from_table({(x, b, x): p / 2 for x, p in P.items() for b in (0, 1)})
XOR = _from_table({(a, b, a ^ b): 1 / 4 for a in (0, 1) for b in (0, 1)})
PERSIST = _from_table({(x, b, x, b): p / 2 for x, p in P.items() for b in (0, 1)})

MEASURES = [pytest.param(measure, id=measure.__name__) for measure in __all_pids]

NODES = (((0,), (1,)), ((0,),), ((1,),), ((0, 1),))

# The atoms of NODES: redundancy, unique informations of X0 and X1, and synergy.
ATOMS = {
    "rdn": (RDN, (1.5, 0, 0, 0)),
    "unq": (UNQ, (0, 1.5, 0, 0)),
    "xor": (XOR, (0, 0, 0, 1)),
}

# The pointwise measures split these differently, though still in bits.
POINTWISE = {
    (PID_PM, "unq"): (1, 0.5, -1, 1),
    (PID_SX, "unq"): (SX_UNQ, 1.5 - SX_UNQ, -SX_UNQ, SX_UNQ),
    (PID_SX, "xor"): (1 - LOG2_3, LOG2_3 - 1, LOG2_3 - 1, 2 - LOG2_3),
}


@pytest.mark.parametrize("name", list(ATOMS))
@pytest.mark.parametrize("measure", MEASURES)
def test_atoms_in_bits(measure, name):
    dist, atoms = ATOMS[name]
    pid = measure(dist, **OPTIONS.get(measure, {}))
    expected = POINTWISE.get((measure, name), atoms)
    assert [pid.get_pi(node) for node in NODES] == pytest.approx(expected, abs=1e-5)


@pytest.mark.parametrize("measure", MEASURES)
def test_three_sources_in_bits(measure):
    """
    Three copies of the target share all of its 1.5 bits.
    """
    pid = measure(_from_table({(x, x, x, x): p for x, p in P.items()}), **OPTIONS.get(measure, {}))
    bottom = ((0,), (1,), (2,))
    atoms = {node: pid.get_pi(node) for node in pid._lattice}
    if measure in SIGNED_INCOMPLETE:
        assert pid.get_red(((0,), (1,))) == pytest.approx(1.5, abs=1e-5)
        assert np.isnan(atoms[bottom]) and not pid.complete
        assert all(abs(value) <= 1e-5 for value in atoms.values() if np.isfinite(value))
    else:
        assert atoms == pytest.approx({node: 1.5 if node == bottom else 0 for node in atoms}, abs=1e-5)


DECOMPOSITIONS = [
    pytest.param(lambda: PED_CS(COPY).get_pi(((0,), (1,))), 1.5, id="PED_CS"),
    pytest.param(lambda: PED_MOS(COPY).get_pi(((0,), (1,))), 1.5, id="PED_MOS"),
    pytest.param(lambda: PED_SX(COPY).get_pi(((0,), (1,))), 1.5, id="PED_SX"),
    pytest.param(lambda: SynDisc(XOR).get_atom(((0,), (1,))), 1, id="SynDisc"),
    pytest.param(lambda: ModifiedSynDisc(XOR).get_atom(((0,), (1,))), 1, id="ModifiedSynDisc"),
    pytest.param(lambda: PhiID(PERSIST, [[0], [1]], [[2], [3]]).get_pi((((0,),), ((2,),))), 1.5, id="PhiID"),
    pytest.param(lambda: mmi_atoms(UNQ), {((0,),): 1.5}, id="mmi_atoms"),
    pytest.param(lambda: max_unique_atoms(UNQ), {((0,),): 1.5}, id="max_unique_atoms"),
]


@pytest.mark.parametrize(("value", "expected"), DECOMPOSITIONS)
def test_decompositions_in_bits(value, expected):
    assert value() == pytest.approx(expected, abs=1e-6)

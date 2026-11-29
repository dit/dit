"""
Tests for dit.visualization.hinton.
"""

import pytest

from dit import Distribution
from dit.exceptions import ditException
from dit.visualization import hinton_diagram

dist = Distribution(["00", "01", "10", "11"], [0.4, 0.1, 0.2, 0.3], rv_names="XY")
xor = Distribution(["000", "011", "101", "110"], [1 / 4] * 4)


@pytest.fixture(autouse=True)
def agg():
    """Draw with the Agg backend and close the figures afterwards."""
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    yield
    import matplotlib.pyplot as plt

    plt.close("all")


def squares(ax):
    """Map the (row, column) cell of each white square to its area."""
    areas = {}
    for patch in ax.patches:
        if tuple(patch.get_facecolor()) == (1.0, 1.0, 1.0, 1.0):
            x, y = patch.get_xy()
            side = patch.get_width()
            assert patch.get_height() == side
            areas[round(y + side / 2), round(x + side / 2)] = side**2
    return areas


def labels(ticklabels):
    return [label.get_text() for label in ticklabels]


def test_areas_proportional_to_probabilities():
    """Areas are proportional to p, the largest square spanning 0.9 of a cell."""
    expected = {(0, 0): 0.4, (0, 1): 0.1, (1, 0): 0.2, (1, 1): 0.3}
    assert squares(hinton_diagram(dist)) == pytest.approx({cell: 0.81 * p / 0.4 for cell, p in expected.items()})


def test_impossible_pairs_are_black():
    """Only outcomes with positive probability get a square."""
    giant_bit = Distribution(["00", "11"], [1 / 2] * 2)
    assert squares(hinton_diagram(giant_bit)) == pytest.approx({(0, 0): 0.81, (1, 1): 0.81})


def test_frame():
    """The black frame extends 0.4 cells past the grid, with the first row on top."""
    ax = hinton_diagram(xor, rvs=[[0, 1], [2]])
    frame = ax.patches[0]
    assert tuple(frame.get_facecolor()) == (0.0, 0.0, 0.0, 1.0)
    assert frame.get_xy() == pytest.approx((-0.9, -0.9))
    assert (frame.get_width(), frame.get_height()) == pytest.approx((2.8, 4.8))
    assert ax.get_xlim() == pytest.approx((-0.9, 1.9))
    assert ax.get_ylim() == pytest.approx((3.9, -0.9))


def test_labels():
    """Ticks are labeled by the outcomes and the axes by the variable names."""
    d = Distribution([("a", 0), ("b", 1), ("c", 1)], [0.5, 0.25, 0.25], rv_names=["letter", "bit"])
    ax = hinton_diagram(d)
    assert labels(ax.get_yticklabels()) == ["a", "b", "c"]
    assert labels(ax.get_xticklabels()) == ["0", "1"]
    assert (ax.get_ylabel(), ax.get_xlabel()) == ("letter", "bit")


def test_unnamed_variables():
    """Variables without names are labeled by their default names."""
    ax = hinton_diagram(Distribution(["00", "11"], [1 / 2] * 2))
    assert (ax.get_ylabel(), ax.get_xlabel()) == ("X0", "X1")


def test_rvs_marginalizes():
    """Variables left out of rvs are marginalized; X0 and X2 of xor are independent."""
    ax = hinton_diagram(xor, rvs=[[0], [2]])
    assert squares(ax) == pytest.approx({(i, j): 0.81 for i in range(2) for j in range(2)})


def test_rvs_groups():
    """A group of variables labels its axis with their joint outcomes."""
    ax = hinton_diagram(xor, rvs=[[0, 1], [2]])
    assert labels(ax.get_yticklabels()) == ["00", "01", "10", "11"]
    assert labels(ax.get_xticklabels()) == ["0", "1"]
    assert (ax.get_ylabel(), ax.get_xlabel()) == ("X0,X1", "X2")
    assert set(squares(ax)) == {(0, 0), (1, 1), (2, 1), (3, 0)}


def test_conditional_rows():
    """p(Y|X) is drawn with one conditional distribution per row."""
    expected = {(0, 0): 0.8, (0, 1): 0.2, (1, 0): 0.4, (1, 1): 0.6}
    ax = hinton_diagram(dist.condition_on("X"))
    assert squares(ax) == pytest.approx({cell: 0.81 * p / 0.8 for cell, p in expected.items()})


def test_conditional_columns():
    """rvs keeps X on the rows of p(X|Y), whose columns are the conditional distributions."""
    expected = {(0, 0): 2 / 3, (1, 0): 1 / 3, (0, 1): 1 / 4, (1, 1): 3 / 4}
    ax = hinton_diagram(dist.condition_on("Y"), rvs=[["X"], ["Y"]])
    assert (ax.get_ylabel(), ax.get_xlabel()) == ("X", "Y")
    assert squares(ax) == pytest.approx({cell: 0.81 * p / 0.75 for cell, p in expected.items()})


def test_log_distribution():
    """A log-probability distribution is drawn by its probabilities."""
    assert squares(hinton_diagram(dist.copy(base=2))) == pytest.approx(squares(hinton_diagram(dist)))


def test_needs_two_groups():
    """A distribution of three variables needs rvs."""
    with pytest.raises(ditException, match="2 groups"):
        hinton_diagram(xor)


def test_existing_axes():
    """The diagram is drawn on, and returns, the given axes."""
    import matplotlib.pyplot as plt

    _, ax = plt.subplots()
    assert hinton_diagram(dist, ax=ax) is ax

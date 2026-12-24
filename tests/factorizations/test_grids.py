"""
Tests for dit.factorizations.grids.
"""

from math import prod

import pytest

from dit.factorizations import count_grids, grids, multiplicative_partitions


@pytest.mark.parametrize(
    ("d", "expected"),
    [
        (1, [()]),
        (2, [(2,)]),
        (4, [(2, 2), (4,)]),
        (8, [(2, 2, 2), (2, 4), (8,)]),
        (12, [(2, 2, 3), (2, 6), (3, 4), (12,)]),
    ],
)
def test_multiplicative_partitions(d, expected):
    """Unordered factorizations into parts of at least two."""
    assert multiplicative_partitions(d) == expected


@pytest.mark.parametrize(
    ("d", "sizes", "count"),
    [
        (4, (2, 2), 3),
        (6, (2, 3), 60),
        (8, (2, 2, 2), 840),
        (8, (2, 4), 840),
        (9, (3, 3), 5040),
        (4, (4,), 1),
        (1, (), 1),
    ],
)
def test_counts(d, sizes, count):
    """The enumeration matches the closed form d! / (prod a_j! prod m_s!)."""
    assert count_grids(d, sizes) == count
    assert len(grids(d, sizes)) == count
    assert len(grids(d, tuple(reversed(sizes)))) == count


def test_count_mismatched_sizes():
    """Sizes that do not multiply to d admit no grids."""
    assert count_grids(6, (2, 2)) == 0


@pytest.mark.parametrize("d", [1, 2, 4, 6, 8])
def test_grids_are_bijections_and_distinct(d):
    """Every grid is a bijection onto the product, and no two are gauge-equivalent."""
    seen = set()
    all_grids = grids(d)
    assert len(all_grids) == count_grids(d)
    for grid in all_grids:
        assert all(min(values) == 0 for values in grid)
        assert prod(max(values) + 1 for values in grid) == d
        assert len({tuple(values[s] for values in grid) for s in range(d)}) == d
        canon = frozenset(
            frozenset(frozenset(s for s in range(d) if values[s] == b) for b in set(values)) for values in grid
        )
        assert canon not in seen
        seen.add(canon)


def test_trivial_first():
    """The trivial grid is listed first."""
    assert grids(6)[0] == (tuple(range(6)),)

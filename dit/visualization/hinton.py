"""
Hinton diagrams of bivariate distributions, drawn in the style of MacKay.
"""

from itertools import product

import numpy as np

from ..exceptions import ditException
from ..helpers import normalize_rvs

__all__ = ("hinton_diagram",)


def hinton_diagram(dist, rvs=None, ax=None):
    """
    Draw a bivariate distribution as a Hinton diagram, in the style of MacKay
    :cite:`MacKay2003` (e.g. his figures 2.2 and 2.5).

    The diagram is a black matrix with a row for each outcome of the first
    variable and a column for each outcome of the second. Each cell holds a
    white square whose area is proportional to the probability of that pair of
    outcomes: the most probable pair's square spans 0.9 of its cell, and
    impossible pairs leave their cell black.

    Parameters
    ----------
    dist : Distribution
        The distribution to draw. A conditional distribution such as
        ``dist.condition_on('X')`` is drawn the same way, so each of its rows
        (or columns) is one conditional distribution.
    rvs : list, None
        A list of two lists: the random variables whose joint outcomes label
        the rows, and those whose joint outcomes label the columns. Any other
        free variables are marginalized out. If None, `dist` must have exactly
        two variables, which are drawn in the order of ``dist.dims``.
    ax : matplotlib.axes.Axes, None
        The axes to draw on. If None, a new figure is created.

    Returns
    -------
    ax : matplotlib.axes.Axes
        The axes holding the diagram.

    Raises
    ------
    ditException
        If `rvs` does not specify exactly two groups of variables.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from matplotlib.transforms import ScaledTranslation

    rvs, _ = normalize_rvs(dist, rvs, None)
    if len(rvs) != 2:
        msg = f"A Hinton diagram shows 2 groups of variables, not {len(rvs)}; pass `rvs` to choose them."
        raise ditException(msg)
    rows, cols = (dist._resolve_rv_names(list(rv)) for rv in rvs)
    names = rows + cols

    data = dist.marginal([name for name in names if name in dist.free_vars])._linear_data().transpose(*names)
    n_rows = int(np.prod([data.sizes[name] for name in rows]))
    probs = np.asarray(data.values, dtype=float).reshape(n_rows, -1)
    n_cols = probs.shape[1]

    def labels(group):
        return ["".join(map(str, symbols)) for symbols in product(*(data.coords[name].values for name in group))]

    if ax is None:
        _, ax = plt.subplots()

    # MacKay's black frame extends 0.4 cells beyond the grid on every side.
    border = 0.4
    ax.add_patch(
        Rectangle(
            (-0.5 - border, -0.5 - border),
            n_cols + 2 * border,
            n_rows + 2 * border,
            facecolor="black",
            edgecolor="none",
        )
    )
    # MacKay's largest square fills its cell, which merges equally probable
    # neighbors (e.g. the whole of a uniform distribution); 0.9 keeps a gap.
    sides = 0.9 * np.sqrt(probs / probs.max())
    for i, row in enumerate(sides.tolist()):
        for j, side in enumerate(row):
            if side > 0:
                ax.add_patch(Rectangle((j - side / 2, i - side / 2), side, side, facecolor="white", edgecolor="none"))

    ax.set_xlim(-0.5 - border, n_cols - 0.5 + border)
    ax.set_ylim(n_rows - 0.5 + border, -0.5 - border)
    ax.set_aspect("equal")
    ax.set_xticks(range(n_cols), labels(cols), fontfamily="monospace")
    ax.set_yticks(range(n_rows), labels(rows), fontfamily="monospace")
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)

    # As MacKay does, name the row variable above the row labels and the
    # column variable after the column labels.
    pad = plt.rcParams["xtick.major.pad"] / 72
    ax.set_ylabel(",".join(rows), rotation=0, ha="right", va="bottom", fontstyle="italic")
    ax.yaxis.set_label_coords(0, 1, transform=ax.transAxes + ScaledTranslation(-pad, pad, ax.figure.dpi_scale_trans))
    ax.set_xlabel(",".join(cols), ha="left", va="top", fontstyle="italic")
    ax.xaxis.set_label_coords(1, 0, transform=ax.transAxes + ScaledTranslation(pad, -pad, ax.figure.dpi_scale_trans))

    return ax

"""
Helper functions related to partial information decompositions.
"""

import numpy as np

from ..utils import build_table
from ._utils import _label
from .diagnostics import pid_overlap
from .measures import __all_pids
from .pid import sort_key
from .properties import PROPERTIES, _resolve, claims_for

__all__ = ("compare_measures", "pointwise_pid_table", "property_table", "representational_complexity")


def representational_complexity(decomposition, comparator=min):
    """
    The representational complexity of a partial information (or entropy)
    decomposition :cite:`ehrlich2023measure`.

    Each atom :math:`\\alpha` gets a degree, the number of sources in its
    smallest group (``comparator=min``, as in Ehrlich et al.) or its largest
    (``comparator=max``), and the complexity is the atom-weighted mean degree:

    .. math::

        C = \\frac{\\sum_\\alpha \\deg(\\alpha) \\Pi(\\alpha)}{\\sum_\\alpha \\Pi(\\alpha)}

    It ranges from 1 (all redundant) to the number of sources (all synergistic).

    Parameters
    ----------
    decomposition : BasePID
        A computed PID or PED, such as :class:`PID_SX` or :class:`PED_SX`.
    comparator : {min, max}
        How the sizes of an atom's groups are reduced to its degree.

    Returns
    -------
    complexity : float
    """
    if comparator not in (min, max):
        raise ValueError("`comparator` must be `min` or `max`.")
    sources = [set(s) for s in decomposition._sources]

    def degree(group):
        return sum(source <= set(group) for source in sources)

    nodes = list(decomposition._lattice)
    atoms = np.array([decomposition.get_pi(node) for node in nodes])
    degrees = np.array([comparator(degree(group) for group in node) for node in nodes])
    return float(atoms @ degrees / atoms.sum())


def compare_measures(dist, pids=__all_pids, inputs=None, output=None, name="", digits=5, overlap=False):
    """
    Print the results of several partial information decompositions.

    Parameters
    ----------
    dist : dit.Distribution
        The distribution to compute PIDs of.

    pids : iterable(BasePID)
        The PID classes to use.

    inputs : iterable of iterables
        The variables to treat as inputs.

    output : iterable
        The variables to consider as a singular output.

    name : str
        The name of distribution.

    digits : int
        The number of digits of precision to print.

    overlap : bool
        For two sources, also print each decomposition's overlap of redundancy and
        synergy and its position on the segment of nonnegative decompositions
        :cite:`vansanten2026between`, as computed by :func:`~dit.pid.pid_overlap`. The
        position is ``nan`` when the segment collapses, and both are ``nan`` for an
        inconsistent or incomplete decomposition.

    Raises
    ------
    ValueError
        If `overlap` is requested for other than two sources.
    """
    pids = [pid(dist.copy(), inputs, output) for pid in pids]
    if overlap and len(pids[0]._sources) != 2:
        raise ValueError("The overlap is defined for two sources.")
    names = [pid.name for pid in pids]
    dist_name = getattr(dist, "name", "")
    title = f"PID Comparison | {dist_name}" if dist_name else "PID Comparison"
    table = build_table(field_names=([name] + names), title=title)
    for name in names:
        table.float_format[name] = f" {digits + 2}.{digits}"
    nodes = sorted(pids[0]._lattice, key=sort_key(pids[0]._lattice))
    stringify = _label
    for node in nodes:
        vals = [pid[node] for pid in pids]
        vals = [0.0 if np.isclose(0, val, atol=1e-5, rtol=1e-5) else val for val in vals]
        table.add_row([stringify(node)] + vals)
    if overlap:
        overlaps = [_overlap_or_nan(pid) for pid in pids]
        table.add_row(["delta"] + [delta for delta, _ in overlaps])
        table.add_row(["lambda"] + [position for _, position in overlaps])
    print(table.get_string())


def _overlap_or_nan(pid):
    """
    The overlap and normalized position of a two-source PID, or nans if it has none.
    """
    try:
        result = pid_overlap(pid)
    except ValueError:
        return float("nan"), float("nan")
    return result.delta, result.position


def pointwise_pid_table(dist, sources=None, target=None, pid_class=None, digits=4):
    """
    Print a table of per-outcome pointwise PID values.

    Each row corresponds to one joint outcome.  Columns are:
    ``event``, ``p``, then for each lattice node (sorted by depth):
    ``{node} pi`` and — when available — ``{node} pi+`` and ``{node} pi-``.

    Parameters
    ----------
    dist : dit.Distribution
        The distribution to analyse.
    sources : iter of iters, optional
        Source variable indices.  Defaults to all variables except the last.
    target : iter, optional
        Target variable indices.  Defaults to the last variable.
    pid_class : BasePointwisePID subclass, optional
        The pointwise PID measure to use.  Defaults to ``PID_SX``.
    digits : int
        Number of decimal places to display.
    """
    if pid_class is None:
        from .measures.isx import PID_SX

        pid_class = PID_SX

    pid = pid_class(dist, sources, target, pointwise=True)
    has_parts = bool(pid._pw_pis_plus)

    nodes = sorted(pid._lattice, key=sort_key(pid._lattice))
    node_labels = [_label(node) for node in nodes]

    node_columns = []
    for label in node_labels:
        node_columns.append(f"{label} pi")
        if has_parts:
            node_columns += [f"{label} pi+", f"{label} pi-"]

    columns = ["event", "p"] + node_columns
    dist_name = getattr(dist, "name", "")
    base_title = f"{pid._name} (pointwise)"
    title = f"{base_title} | {dist_name}" if dist_name else base_title
    table = build_table(columns, title=title)
    for col in columns[1:]:
        table.float_format[col] = f"{digits + 2}.{digits}"

    linear_probs = {o: dist.ops.exp(dist[o]) if dist.is_log() else dist[o] for o in dist.outcomes}

    for outcome in dist.outcomes:
        p = linear_probs[outcome]
        row = [str(outcome), p]
        for node in nodes:
            row.append(pid._pw_pis[node][outcome])
            if has_parts:
                row.append(pid._pw_pis_plus[node][outcome])
                row.append(pid._pw_pis_minus[node][outcome])
        table.add_row(row)

    print(table.get_string())


def property_table(pids=None, props=None):
    """
    Print the properties claimed for PID measures.

    Rows are properties and columns are measures: ✓ if the property is shown to
    hold, ✗ if it is shown to fail, n.a. if it does not apply, and ? if it is
    undetermined. The Lean scope row describes the exact formula, not the
    numerical implementation. ! flags a corrected entry from Table 5 of
    :cite:`liardi2026landscape`; see `BasePID.claims` for evidence and caveats.

    Parameters
    ----------
    pids : iterable(BasePID), None
        The PID classes to show. If None, every measure in
        ``dit.pid.measures.__all_pids`` with claims.
    props : iterable of str, None
        The properties to show. If None, all of them.
    """
    pids = [pid for pid in __all_pids if claims_for(pid)] if pids is None else list(pids)
    keys = list(PROPERTIES) if props is None else [_resolve(prop) for prop in props]
    cards = [claims_for(pid) for pid in pids]
    table = build_table(field_names=["property"] + [pid._name for pid in pids], title="PID property evidence")
    scope = {"bivariate": "2 sources", "list": "source list", "coordinate": "coordinates"}
    scopes = [next((scope[c.formal_scope] for c in card.values() if c.formal_scope), "—") for card in cards]
    if any(s != "—" for s in scopes):
        table.add_row(["Lean scope", *scopes])
    for key in keys:
        table.add_row([key] + [str(card.get(key, "?")) for card in cards])
    print(table.get_string())

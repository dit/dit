"""
The less-noisy intersection information I_ln^∩ from Gomes & Figueiredo (2023).

Defines redundancy as:

    I_ln^∩(Y1, ..., Yn → T) = max_{Q : Q ≤_ln Y_i ∀i} I(Q; T)

where ≤_ln is the "less noisy" channel preorder: K_Q ≤_ln K^(i) iff
I(U; Q) ≤ I(U; Y_i) for every U with U - T - (Q, Y_i). Equivalently,
the one-way secret key rate from T to Q with Y_i eavesdropping vanishes.

Equivalently again (Körner & Marton, Proposition 2; Makur & Polyanskiy, Proposition 1),
K_Q ≤_ln K^(i) iff D(a K_Q || b K_Q) <= D(a K^(i) || b K^(i)) for every pair
of distributions a, b of T. These constraints, and the objective, are linear in
a measure over the directions of the columns of K_Q, so I_ln^∩ is a linear
program with infinitely many variables and constraints and no limit on |Q|. It
is solved by constraint and column generation (`_channel_lp`), which returns the
value of a channel that satisfies every constraint according to a numerical
search, and an upper bound by duality.

Earlier versions searched K_Q locally under the concavity criterion of van Dijk
(1997), imposed at sampled points. That search could stop well below I_ln^∩
(by 22% on one of our test distributions), and adding a global check of its
result did not prevent values above I_ln^∩ on some distributions, where
constraints near the boundary of the simplex are violated; it was removed.

References
----------
.. [1] A. F. C. Gomes and M. A. T. Figueiredo, "Orders between Channels
       and Implications for Partial Information Decomposition",
       Entropy 25, 975, 2023.
.. [2] J. Körner and K. Marton, "Comparison of two noisy channels", Topics in
       Information Theory, 411-423, 1977.
.. [3] A. Makur and Y. Polyanskiy, "Comparison of channels: criteria for domination
       by a symmetric channel", IEEE Trans. Inf. Theory 64(8), 5704-5725, 2018.
.. [4] M. van Dijk, "On a special class of broadcast channels with
       confidential messages", IEEE Trans. Inf. Theory 43(2), 712-714, 1997.
"""

import warnings

from ...shannon import mutual_information
from ...utils.deprecation import renamed_kwarg
from ..pid import BasePID
from ._channel_lp import lp_redundancy
from .ideg import _source_channels

__all__ = ("PID_LN",)


class PID_LN(BasePID):
    """
    Less-noisy intersection information I_ln^∩ from Gomes & Figueiredo.

    Redundancy is the maximum I(Q; T) over channels K_Q such that every
    source channel is less noisy than K_Q; equivalently, no one-way secret key
    can be agreed from T to Q against any single source. Defined for any
    number of sources.

    It is computed by a linear program over the columns of K_Q, with the less-noisy constraints
    D(a K_Q || b K_Q) <= D(a K^(i) || b K^(i)) of Körner & Marton, solved by constraint and column
    generation (the documentation of the PID measures describes it). It returns the value of a
    channel that satisfies every constraint according to a numerical search, with a warning if the
    program's upper bound, also numerical, is more than 1e-6 above it, or if a violated constraint
    is left. In tests on targets with up to four values, the values were reliable to about 1e-5:
    near the boundary of the simplex the less-noisy constraints are very sensitive. The search is
    seeded by `rng` (0 by default; None leaves it unseeded). It was tested on targets with at most
    four values; with more, it is slower, its searches are coarser, and a warning is raised.

    References
    ----------
    A. F. C. Gomes and M. A. T. Figueiredo, "Orders between
    Channels and Implications for Partial Information
    Decomposition", Entropy 25, 975, 2023.
    """

    _name = "I_ln∩"

    @staticmethod
    @renamed_kwarg("seed", "rng")
    def _measure(d, sources, target, n_points=None, niter=None, rng=0):
        """
        Compute the less-noisy II redundancy of some sources.

        Parameters
        ----------
        d : Distribution
            The joint distribution.
        sources : iterable of iterables
            The source variables.
        target : iterable
            The target variable.
        n_points : int or None
            Deprecated and ignored: the number of sampled points of the former local search.
        niter : int or None
            Deprecated and ignored: the number of starts of the former local search.
        rng : int or None
            Random seed (0 by default; None leaves the search unseeded).

        Returns
        -------
        float
            The less-noisy II redundancy, in bits.
        """
        if len(sources) == 1:
            return mutual_information(d, sources[0], target)
        if n_points is not None or niter is not None:
            # no stacklevel reaches the user's line (see `_channel_lp._warn_if_untested`)
            warnings.warn(
                "I_ln: n_points and niter are ignored; they set the former local search, which was "
                "replaced by a linear program",
                DeprecationWarning,
                stacklevel=2,
            )

        channels, pi_t = _source_channels(d, sources, target)
        return lp_redundancy(channels, pi_t, "ln", rng=rng)

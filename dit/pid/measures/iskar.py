"""
The I_downarrow unique measure, proposed by Griffith et al, and shown to be inconsistent.

The idea is to measure unique information as the intrinsic mutual information between
and source and the target, given the other sources. It turns out that these unique values
are inconsistent, in that they produce differing redundancy values.

The UI construction of Banerjee turns the one-way and two-way rates into consistent
decompositions.
"""

from itertools import chain

from ...algorithms.optimization import parallel_sweep
from ...multivariate.secret_key_agreement import (
    no_communication_skar,
    one_way_skar,
    two_way_skar,
)
from ...multivariate.secret_key_agreement.two_way_skar import two_way_skar_bounds
from ..pid import BaseUIConstructionPID, BaseUniquePID

__all__ = (
    "PID_SKAR_nw",
    "PID_SKAR_owa",
    "PID_SKAR_owa_UI",
    "PID_SKAR_owb",
    "PID_SKAR_owb_UI",
    "PID_SKAR_tw",
    "PID_SKAR_tw_UI",
)


def _with_rest(d, sources, source, target):
    """
    The joint distribution of a source, the other sources, and the target, as the
    variables 0, 1 and 2, so that sources sharing variables never repeat an index.

    Parameters
    ----------
    d : Distribution
        The distribution.
    sources : iterable of iterables
        The sources.
    source : tuple
        The source whose unique information is wanted.
    target : iterable
        The target.

    Returns
    -------
    dist : Distribution
        The distribution of (source, the other sources, target).
    """
    rest = tuple(dict.fromkeys(chain(*(other for other in sources if other != source))))
    return d.coalesce([source, rest, target])


class PID_SKAR_nw(BaseUniquePID):
    """
    The no-communication secret key agreement rate partial information decomposition.
    """

    _name = "I_>-<"

    @staticmethod
    def _measure(d, sources, target):
        """
        This computes unique information as S(X_0 >-< Y || X_1).

        Parameters
        ----------
        d : Distribution
            The distribution to compute I_SKAR for.
        sources : iterable of iterables
            The source variables.
        target : iterable
            The target variable.

        Returns
        -------
        i_skar_nw : dict
            The value of I_SKAR_nw for each individual source.
        """

        def _run(source, rng):
            return no_communication_skar(_with_rest(d, sources, source, target), [0], [2], [1])

        return dict(zip(sources, parallel_sweep(_run, sources), strict=True))


class PID_SKAR_owa(BaseUniquePID):
    """
    The one-way secret key agreement rate partial information decomposition,
    source to target.
    """

    _name = "I_>->"

    @staticmethod
    def _measure(d, sources, target, niter=None, bound_u=None, bound_v=None):
        """
        This computes unique information as S(X_0 >-> Y || X_1).

        Parameters
        ----------
        d : Distribution
            The distribution to compute I_SKAR for.
        sources : iterable of iterables
            The source variables.
        target : iterable
            The target variable.
        niter : int, None
            The number of hops of the optimization.
        bound_u, bound_v : int, None
            Bounds on the sizes of the auxiliary variables of the one-way rate.

        Returns
        -------
        i_skar_owa : dict
            The value of I_SKAR_owa for each individual source.
        """
        return {
            source: one_way_skar(
                _with_rest(d, sources, source, target), [0], [2], [1], niter=niter, bound_u=bound_u, bound_v=bound_v
            )
            for source in sources
        }


class PID_SKAR_owb(BaseUniquePID):
    """
    The one-way secret key agreement rate partial information decomposition,
    target to source.
    """

    _name = "I_<-<"

    @staticmethod
    def _measure(d, sources, target, niter=None, bound_u=None, bound_v=None):
        """
        This computes unique information as S(X_0 <-< Y || X_1).

        Parameters
        ----------
        d : Distribution
            The distribution to compute I_SKAR for.
        sources : iterable of iterables
            The source variables.
        target : iterable
            The target variable.
        niter : int, None
            The number of hops of the optimization.
        bound_u, bound_v : int, None
            Bounds on the sizes of the auxiliary variables of the one-way rate.

        Returns
        -------
        i_skar_owb : dict
            The value of I_SKAR_owb for each individual source.
        """
        return {
            source: one_way_skar(
                _with_rest(d, sources, source, target), [2], [0], [1], niter=niter, bound_u=bound_u, bound_v=bound_v
            )
            for source in sources
        }


class PID_SKAR_tw(BaseUniquePID):
    """
    The two-way secret key agreement rate partial information decomposition.

    Notes
    -----
    This method progressively utilizes better bounds on the SKAR, and if even when using
    the tightest bounds does not result in a singular SKAR, nan is returned.
    """

    _name = "I_<->"

    @staticmethod
    def _measure(d, sources, target):
        """
        This computes unique information as S(X_0 <-> Y || X_1), when possible.

        Parameters
        ----------
        d : Distribution
            The distribution to compute I_SKAR for.
        sources : iterable of iterables
            The source variables.
        target : iterable
            The target variable.

        Returns
        -------
        i_skar_tw : dict
            The value of I_SKAR_tw for each individual source.
        """
        return {source: two_way_skar(_with_rest(d, sources, source, target), [[0], [2]], [1]) for source in sources}


class PID_SKAR_owa_UI(BaseUIConstructionPID):
    """
    The UI construction :cite:`banerjee2025unique` of the one-way secret key agreement rate,
    source to target, which is the inconsistent unique information of :class:`PID_SKAR_owa`.

    The redundancy of two sources is the smaller of the two that their rates imply, so that
    the unique informations are the smallest of any nonnegative decomposition in which they
    are at least the rates.
    """

    _name = "I_>->^UI"

    @staticmethod
    def _measure(d, sources, target, niter=None, bound_u=None, bound_v=None):
        """
        This computes the premeasure S(X_0 >-> Y || X_1) of each source.

        Parameters
        ----------
        d : Distribution
            The distribution to compute I_SKAR for.
        sources : iterable of iterables
            The two source variables.
        target : iterable
            The target variable.
        niter : int, None
            The number of hops of the optimization.
        bound_u, bound_v : int, None
            Bounds on the sizes of the auxiliary variables of the one-way rate.

        Returns
        -------
        rates : dict
            The one-way rate of each source.
        """
        return PID_SKAR_owa._measure(d, sources, target, niter=niter, bound_u=bound_u, bound_v=bound_v)


class PID_SKAR_owb_UI(BaseUIConstructionPID):
    """
    The UI construction :cite:`banerjee2025unique` of the one-way secret key agreement rate,
    target to source, which is the inconsistent unique information of :class:`PID_SKAR_owb`.

    The redundancy of two sources is the smaller of the two that their rates imply, so that
    the unique informations are the smallest of any nonnegative decomposition in which they
    are at least the rates. With the target speaking, a rate depends only on the joint
    distribution of the target and each source, so the redundancy and unique informations
    do too. The unique information of a source vanishes exactly when the other source is
    less noisy than it, a weaker order than Blackwell's.
    """

    _name = "I_<-<^UI"

    @staticmethod
    def _measure(d, sources, target, niter=None, bound_u=None, bound_v=None):
        """
        This computes the premeasure S(X_0 <-< Y || X_1) of each source.

        Parameters
        ----------
        d : Distribution
            The distribution to compute I_SKAR for.
        sources : iterable of iterables
            The two source variables.
        target : iterable
            The target variable.
        niter : int, None
            The number of hops of the optimization.
        bound_u, bound_v : int, None
            Bounds on the sizes of the auxiliary variables of the one-way rate.

        Returns
        -------
        rates : dict
            The one-way rate of each source.
        """
        return PID_SKAR_owb._measure(d, sources, target, niter=niter, bound_u=bound_u, bound_v=bound_v)


class PID_SKAR_tw_UI(BaseUIConstructionPID):
    """
    The UI construction :cite:`banerjee2025unique` of the two-way secret key agreement rate,
    which is the inconsistent unique information of :class:`PID_SKAR_tw`.

    The redundancy of two sources is the smaller of the two that their rates imply, so that
    the unique informations are the smallest of any nonnegative decomposition in which they
    are at least the rates.

    Notes
    -----
    The rate itself is known only when its bounds meet. Otherwise the bounds bound the
    redundancy instead, which suffices when the other source implies the smaller
    redundancy whatever the unknown rate is. The redundancy is nan only when the bounds
    leave it undetermined.
    """

    _name = "I_<->^UI"

    @staticmethod
    def _measure(d, sources, target):
        """
        This computes bounds on the premeasure S(X_0 <-> Y || X_1) of each source.

        Parameters
        ----------
        d : Distribution
            The distribution to compute I_SKAR for.
        sources : iterable of iterables
            The two source variables.
        target : iterable
            The target variable.

        Returns
        -------
        bounds : dict
            The lower and upper bounds on the two-way rate of each source.
        """
        return {
            source: two_way_skar_bounds(_with_rest(d, sources, source, target), [[0], [2]], [1]) for source in sources
        }

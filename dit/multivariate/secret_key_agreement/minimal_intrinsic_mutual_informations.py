"""
An upper bound on the two-way secret key agreement rate.
"""

from debtcollector import moves

from ...distribution import Distribution
from .base_skar_optimizers import BaseMinimalIntrinsicMutualInformation
from .intrinsic_mutual_informations import (
    IntrinsicCAEKLMutualInformation,
    IntrinsicDualTotalCorrelation,
    IntrinsicTotalCorrelation,
)

__all__ = (
    "minimal_intrinsic_total_correlation",
    "minimal_intrinsic_dual_total_correlation",
    "minimal_intrinsic_caekl_mutual_information",
    "minimal_intrinsic_CAEKL_mutual_information",
)


class MinimalIntrinsicTotalCorrelation(BaseMinimalIntrinsicMutualInformation):
    """
    Compute the minimal intrinsic total correlation.
    """

    name = "total correlation"
    _intrinsic = IntrinsicTotalCorrelation

    def measure(self, rvs, crvs):
        """
        The total correlation.

        Parameters
        ----------
        rvs : iterable of iterables
            The random variables.
        crvs : iterable
            The variables to condition on.

        Returns
        -------
        tc : func
            The total correlation.
        """
        return self._total_correlation(rvs, crvs)

    def _objective_gradient(self):
        """Gradient of ``T[X:Y:...|U] + I[XY:U|Z]`` w.r.t. the joint."""
        tc_grad = self._total_correlation_grad(self._rvs, self._arvs)
        cmi_grad = self._conditional_mutual_information_grad(self._rvs, self._arvs, self._crvs)

        def grad(pmf):
            return tc_grad(pmf) + cmi_grad(pmf)

        return grad


minimal_intrinsic_total_correlation = MinimalIntrinsicTotalCorrelation.functional()


class MinimalIntrinsicDualTotalCorrelation(BaseMinimalIntrinsicMutualInformation):
    """
    Compute the minimal intrinsic dual total correlation.
    """

    name = "dual total correlation"
    _intrinsic = IntrinsicDualTotalCorrelation

    def measure(self, rvs, crvs):
        """
        The dual total correlation, also known as the binding information.

        Parameters
        ----------
        rvs : iterable of iterables
            The random variables.
        crvs : iterable
            The variables to condition on.

        Returns
        -------
        dtc : float
            The dual total correlation.
        """
        return self._dual_total_correlation(rvs, crvs)

    def _objective_gradient(self):
        """Gradient of ``B[X:Y:...|U] + I[XY:U|Z]`` w.r.t. the joint."""
        dtc_grad = self._dual_total_correlation_grad(self._rvs, self._arvs)
        cmi_grad = self._conditional_mutual_information_grad(self._rvs, self._arvs, self._crvs)

        def grad(pmf):
            return dtc_grad(pmf) + cmi_grad(pmf)

        return grad


minimal_intrinsic_dual_total_correlation = MinimalIntrinsicDualTotalCorrelation.functional()


class MinimalIntrinsicCAEKLMutualInformation(BaseMinimalIntrinsicMutualInformation):
    """
    Compute the minimal intrinsic CAEKL mutual information.
    """

    name = "CAEKL mutual information"
    _intrinsic = IntrinsicCAEKLMutualInformation

    def measure(self, rvs, crvs):
        """
        The CAEKL mutual information.

        Parameters
        ----------
        rvs : iterable of iterables
            The random variables.
        crvs : iterable
            The variables to condition on.

        Returns
        -------
        caekl : float
            The CAEKL mutual information.
        """
        return self._caekl_mutual_information(rvs, crvs)

    def _objective_gradient(self):
        """Gradient of ``J[X:Y:...|U] + I[XY:U|Z]`` w.r.t. the joint."""
        caekl_grad = self._caekl_mutual_information_grad(self._rvs, self._arvs)
        cmi_grad = self._conditional_mutual_information_grad(self._rvs, self._arvs, self._crvs)

        def grad(pmf):
            return caekl_grad(pmf) + cmi_grad(pmf)

        return grad


minimal_intrinsic_caekl_mutual_information = MinimalIntrinsicCAEKLMutualInformation.functional()
minimal_intrinsic_CAEKL_mutual_information = moves.moved_function(
    minimal_intrinsic_caekl_mutual_information,
    "minimal_intrinsic_CAEKL_mutual_information",
    __name__,
    version="2.4",
    removal_version="3.0",
)


def minimal_intrinsic_mutual_information_constructor(func):  # pragma: no cover
    """
    Given a measure of shared information, construct an optimizer which computes
    its ``minimal intrinsic'' form.

    Parameters
    ----------
    func : func
        A function which computes the information shared by a set of variables.
        It must accept the arguments `rvs' and `crvs'.

    Returns
    -------
    MIMI : BaseMinimalIntrinsicMutualInformation
        An minimal intrinsic mutual information optimizer using `func` as the
        measure of multivariate mutual information.

    Notes
    -----
    Due to the casting to a Distribution for processing, optimizers constructed
    using this function will be significantly slower than if the objective were
    written directly using the joint probability ndarray.
    """

    class MinimalIntrinsicMutualInformation(BaseMinimalIntrinsicMutualInformation):
        name = func.__name__

        def measure(self, rvs, crvs):
            """
            Dummy method.
            """
            pass

        def objective(self, x):
            pmf = self.construct_joint(x)
            d = Distribution.from_ndarray(pmf)
            mi = func(d, rvs=[[rv] for rv in self._rvs], crvs=self._arvs)
            cmi = self._conditional_mutual_information(self._rvs, self._arvs, self._crvs)(pmf)
            return mi + cmi

    MinimalIntrinsicMutualInformation.__doc__ = f"""
    Compute the minimal intrinsic {func.__name__}.
    """

    docstring = f"""
    Compute the {func.__name__}.

    Parameters
    ----------
    x : np.ndarray
        An optimization vector.

    Returns
    -------
    obj : float
        The {func.__name__}-based objective function.
    """
    try:
        # python 2
        MinimalIntrinsicMutualInformation.objective.__func__.__doc__ = docstring
    except AttributeError:
        # python 3
        MinimalIntrinsicMutualInformation.objective.__doc__ = docstring

    return MinimalIntrinsicMutualInformation

"""
The Rényi total correlation.
"""

from ..distconst import product_distribution
from ..divergences import renyi_divergence
from ..exceptions import ditException
from ..helpers import normalize_rvs
from ..other import renyi_entropy
from ..utils import unitful

__all__ = ("renyi_total_correlation",)


@unitful
def renyi_total_correlation(dist, order, rvs=None, crvs=None, *, method="entropy"):
    """
    Computes the Rényi total correlation of order `order`.

    The Rényi total correlation generalizes Watanabe's total correlation (or
    multi-information) using the Rényi entropy of order `order`:

        TC_alpha(X_1, ..., X_n) = sum_{i=1}^n H_alpha(X_i) - H_alpha(X_1, ..., X_n)

    With ``method='divergence'``, compute instead

        TC_alpha(X_1, ..., X_n) = D_alpha(P_X || product_i P_{X_i})

    This nonnegative alternative obeys data processing under independent local
    channels. It is zero exactly at independence for positive orders, but at
    order zero dependent full-support distributions also give zero. The entropy
    difference can be negative. Both methods reduce to Shannon total correlation
    at order one. The divergence method fixes the reference to the actual
    marginals; it does not minimize over product distributions (nor compute
    Sibson mutual information).

    Parameters
    ----------
    dist : Distribution
        The distribution from which the Rényi total correlation is calculated.
    order : float >= 0
        The Rényi order.
    rvs : list, None
        A list of lists. Each inner list specifies the indexes of the random
        variables used to calculate the Rényi total correlation. If None, then it
        is calculated over all random variables, which is equivalent to passing
        `rvs=dist.rvs`.
    crvs : list, None
        Conditioning variables are not currently supported for Rényi total
        correlation. Must be None or empty.
    method : {'entropy', 'divergence'}, keyword-only
        Use the entropy difference (the backward-compatible default), or the
        Rényi divergence from the product of the selected group marginals.

    Returns
    -------
    T_a : float
        The Rényi total correlation.

    Raises
    ------
    ditException
        Raised if `dist` is not a joint distribution, if `rvs` contains
        non-existent random variables, or if `crvs` is specified.
    ValueError
        Raised if `order` is negative or NaN, or `method` is unknown.

    References
    ----------
    Watanabe, S. (1960). Information theoretical analysis of multivariate
    correlation. IBM Journal of Research and Development, 4(1), 66-82.

    The entropy-difference definition appears as Eq. (4) in
    "Total correlations of the diagonal ensemble as a generic indicator for
    ergodicity breaking in quantum systems", arXiv:1611.02046.

    The divergence definition extends the bivariate Rényi q-information in
    "Generalized Information Bottleneck for Gaussian Variables",
    arXiv:2303.17762, Eq. (3), to multiple groups. For Rényi divergence and
    its data-processing inequality, see van Erven, T. & Harremoës, P. (2014).
    Rényi divergence and Kullback-Leibler divergence. IEEE Transactions on
    Information Theory, 60(7), 3797-3820.
    """
    if method not in ("entropy", "divergence"):
        msg = "method must be 'entropy' or 'divergence'."
        raise ValueError(msg)
    if not order >= 0:
        msg = "order must be non-negative."
        raise ValueError(msg)

    rvs, crvs = normalize_rvs(dist, rvs, crvs)
    if crvs:
        msg = "Conditional Rényi total correlation is not currently supported."
        raise ditException(msg)

    if method == "divergence":
        if len(rvs) <= 1:
            return 0.0
        joint = dist.coalesce(rvs)
        return renyi_divergence(joint, product_distribution(joint), alpha=order)

    one = sum(renyi_entropy(dist, order, rv) for rv in rvs)
    two = renyi_entropy(dist, order, set().union(*rvs))
    T_a = one - two

    return T_a

"""
Factorizations: decompose a joint distribution into independent factors.

The central question is whether a distribution is secretly a product. Each
variable may be a bundle of smaller *micro-variables*, and the
micro-variables may fall into independent groups, each shared by some set of
variables. :func:`subvariable_factorization` finds the finest such structure
without being told the micro-variables, :func:`kronecker_defect` scores a
prescribed structure, and :func:`finest_independent_partition` gives the
canonical independent blocks of the variables as given.
"""

from .classify import factor_type
from .grids import count_grids, grids, multiplicative_partitions
from .independence import finest_independent_partition
from .result import Factor, Factorization
from .subvariable import kronecker_defect, subvariable_factorization

__all__ = (
    "Factor",
    "Factorization",
    "count_grids",
    "factor_type",
    "finest_independent_partition",
    "grids",
    "kronecker_defect",
    "multiplicative_partitions",
    "subvariable_factorization",
)

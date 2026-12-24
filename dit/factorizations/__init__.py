"""
Factorizations: decompose a joint distribution into independent factors.

The central question is whether a distribution is secretly a product. Each
variable may be a bundle of smaller *micro-variables*, and the
micro-variables may fall into independent groups, each shared by some set of
variables. :func:`subvariable_factorization` finds the finest such structure
without being told the micro-variables, :func:`kronecker_defect` scores a
prescribed structure, and :func:`finest_independent_partition` gives the
canonical independent blocks of the variables as given.
:func:`factorization_pareto` trades the number of factors against the defect
when no exact factorization exists, and :func:`local_function_rank` and
:func:`support_parity_checks` describe the linear structure of a support.
:func:`matroid_representation` identifies the matroid of a distribution (on its
variables or on its micro-variables) and whether the distribution is a linear
code, a group code, or neither.
"""

from .classify import factor_type
from .entropic import (
    MatroidRepresentation,
    Polymatroid,
    entropic_matroid,
    entropic_polymatroid,
    matroid_representation,
    subspace_arrangement,
)
from .grids import count_grids, grids, multiplicative_partitions
from .independence import finest_independent_partition
from .linear import local_function_rank, support_parity_checks
from .matroids import Matroid, named_matroid
from .pareto import factorization_pareto
from .result import Factor, Factorization
from .subvariable import kronecker_defect, subvariable_factorization

__all__ = (
    "Factor",
    "Factorization",
    "Matroid",
    "MatroidRepresentation",
    "Polymatroid",
    "count_grids",
    "entropic_matroid",
    "entropic_polymatroid",
    "factor_type",
    "factorization_pareto",
    "finest_independent_partition",
    "grids",
    "kronecker_defect",
    "local_function_rank",
    "matroid_representation",
    "multiplicative_partitions",
    "named_matroid",
    "subspace_arrangement",
    "subvariable_factorization",
    "support_parity_checks",
)

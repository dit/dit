"""
Divergences, measuring the distance between distributions. They are not
necessarily true metrics, but some are.
"""

from . import pmf
from .channel_simulation_divergence import (
    channel_simulation_divergence,
)
from .copy_mutual_information import (
    copy_mutual_information,
)
from .coupling_metrics import (
    coupling_metric,
    coupling_min_residual_entropy,
    max_caekl_coupling,
    max_dual_total_correlation_coupling,
    max_total_correlation_coupling,
    min_residual_entropy_coupling,
)
from .cross_entropy import (
    cross_entropy,
)
from .earth_movers_distance import (
    earth_movers_distance,
    earth_movers_distance_coupling,
)
from .generalized_divergences import (
    alpha_divergence,
    f_divergence,
    hellinger_divergence,
    hellinger_sum,
    renyi_divergence,
    tsallis_divergence,
)
from .hypercontractivity_coefficient import (
    hypercontractivity_coefficient,
)
from .jensen_shannon_divergence import (
    jensen_shannon_divergence,
)
from .kullback_leibler_divergence import (
    jeffreys_divergence,
    kullback_leibler_divergence,
    relative_entropy,
)
from .maximal_cross_entropy import (
    maximal_cross_entropy,
)
from .maximum_correlation import (
    maximum_correlation,
)
from .one_shot_divergences import (
    hockey_stick_divergence,
    hypothesis_testing_divergence,
    smooth_max_divergence,
)
from .variational_distance import (
    bhattacharyya_angle,
    bhattacharyya_coefficient,
    bhattacharyya_distance,
    chernoff_information,
    fisher_rao_distance,
    hellinger_distance,
    matusita_distance,
    variational_distance,
)

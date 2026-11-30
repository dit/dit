"""
Channel comparison: orderings and deficiencies.

This module implements the Blackwell (output-degraded), input-degraded,
less noisy, more capable, essentially less noisy, essentially more
capable, and Shannon inclusion preorders on channels, together with Le
Cam, Shannon and KL deficiencies that quantify deviations from these
orderings, and the erasure thresholds (Doeblin and KL contraction
coefficients) that compare a channel with erasure channels.
"""

from .deficiency import (
    le_cam_deficiency,
    le_cam_distance,
    output_kl_deficiency,
    shannon_deficiency,
    weighted_input_kl_deficiency,
    weighted_le_cam_deficiency,
    weighted_output_kl_deficiency,
    weighted_output_kl_deficiency_joint,
)
from .erasure import (
    doeblin_coefficient,
    erasure_threshold,
    kl_contraction_coefficient,
)
from .orderings import (
    blackwell_order_joint,
    is_blackwell_sufficient,
    is_essentially_less_noisy,
    is_essentially_more_capable,
    is_input_degraded,
    is_less_noisy,
    is_more_capable,
    is_output_degraded,
    is_shannon_included,
)

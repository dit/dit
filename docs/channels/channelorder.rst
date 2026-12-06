.. channelorder.rst
.. py:currentmodule:: dit.channelorder

**************
Channel Order
**************

:mod:`dit.channelorder` compares discrete memoryless channels. The preorders
are Blackwell (output-degraded), input-degraded, less noisy, more capable,
and Shannon inclusion :cite:`Cover2006,banerjee2025unique`, together with the
essentially less noisy and essentially more capable orders
:cite:`nair2010capacity`; the output-degraded, less-noisy and more-capable orders
are also defined, for partial information decomposition, in
:cite:`gomes2023orders`. Le Cam, Shannon :cite:`raginsky2011shannon` and KL
deficiencies quantify how far a pair of channels is from comparability, and
erasure thresholds place every channel on a common scale
:cite:`makur2024doeblin,polyanskiy2017strong`.

These comparisons are the layer used by the channel-order PIDs
:class:`~dit.pid.PID_Deg`, :class:`~dit.pid.PID_MC`, :class:`~dit.pid.PID_LN`,
and :class:`~dit.pid.PID_Prec` (see :doc:`/decompositions/pid`).

A noiseless identity channel Blackwell-dominates a binary symmetric
channel of the same alphabet, but not conversely:

.. ipython::

   In [1]: import numpy as np

   In [2]: from dit.channelorder import is_output_degraded, is_less_noisy

   In [3]: identity = np.eye(2)

   In [4]: bsc = np.array([[0.9, 0.1], [0.1, 0.9]])

   @doctest
   In [5]: is_output_degraded(identity, bsc)
   Out[5]: True

   @doctest
   In [6]: is_output_degraded(bsc, identity)
   Out[6]: False

   @doctest
   In [7]: is_less_noisy(identity, bsc)
   Out[7]: True

Arguments may be channel matrices (rows = inputs) or any format accepted
by the module's channel helpers, including lists of conditional
:class:`~dit.Distribution` objects.

The more-capable and less-noisy orders :cite:`korner1977comparison,gomes2023orders`
are each defined by infinitely many inequalities, one for each input distribution
(or pair of them). :func:`is_more_capable` and :func:`is_less_noisy` accept a
pair that :func:`is_output_degraded` accepts (degradation implies both orders),
and otherwise search for a violated inequality; :func:`more_capable_gap` and
:func:`less_noisy_gap` return the largest violation found, in bits, and where it
occurs. The searches are those of the measures :class:`~dit.pid.PID_MC` (more
capable) and :class:`~dit.pid.PID_LN` (less noisy, with the divergence
characterization of the order :cite:`korner1977comparison,makur2018comparison`).
They are numerical: when they find no violation, one may still exist. Earlier
versions of ``dit`` searched from random starting points, or, for the less-noisy
order, along the directions where the curvature of :math:`I(S;Y) - I(S;Z)` is
negative, and could report that an order holds when it fails by a small margin
(the tests include two such pairs, with violations of about
:math:`6 \times 10^{-5}` and :math:`3 \times 10^{-5}` bits).

Preorders
=========

.. autofunction:: is_output_degraded
   :no-index:

.. autofunction:: is_blackwell_sufficient
   :no-index:

.. autofunction:: is_input_degraded
   :no-index:

.. autofunction:: is_less_noisy
   :no-index:

.. autofunction:: is_more_capable
   :no-index:

.. autofunction:: less_noisy_gap
   :no-index:

.. autofunction:: more_capable_gap
   :no-index:

The essentially less noisy and essentially more capable orders require the
defining inequality only for input distributions in a *sufficient class*,
one that loses nothing in the broadcast channel's capacity region
:cite:`nair2010capacity`. Less noisy implies essentially less noisy and more
capable implies essentially more capable, but neither converse holds.
When both channels are c-symmetric (shifting the inputs cyclically permutes
the outputs, as for binary symmetric and erasure channels) the uniform
distribution is a sufficient class and is used by default; otherwise a
class must be passed.

.. autofunction:: is_essentially_less_noisy
   :no-index:

.. autofunction:: is_essentially_more_capable
   :no-index:

.. autofunction:: is_shannon_included
   :no-index:

.. autofunction:: blackwell_order_joint
   :no-index:

Deficiencies
============

Le Cam deficiency is zero if and only if the first channel
output-degrades to the second. Shannon deficiency is zero if and only if
the first channel includes the second, and bounds the extra error
probability when a code for the second channel is used on the first
:cite:`raginsky2011shannon`; the channels may have different input
alphabets, and with a common one it is at most the Le Cam deficiency. KL
variants weight the gap by an input distribution.

.. autofunction:: dit.channelorder.le_cam_deficiency
   :no-index:

.. autofunction:: dit.channelorder.le_cam_distance
   :no-index:

.. autofunction:: dit.channelorder.shannon_deficiency
   :no-index:

.. autofunction:: dit.channelorder.weighted_le_cam_deficiency
   :no-index:

.. autofunction:: dit.channelorder.output_kl_deficiency
   :no-index:

.. autofunction:: dit.channelorder.weighted_output_kl_deficiency
   :no-index:

.. autofunction:: dit.channelorder.weighted_output_kl_deficiency_joint
   :no-index:

.. autofunction:: dit.channelorder.weighted_input_kl_deficiency
   :no-index:

Comparison with Erasure Channels
================================

The erasure channel :math:`E_\epsilon` passes its input through with
probability :math:`1 - \epsilon` and otherwise outputs an erasure symbol.
For each of the degraded, less noisy and more capable orders, the largest
:math:`\epsilon` at which :math:`E_\epsilon` still dominates a channel is a
measure of that channel's quality: the Doeblin coefficient
:cite:`makur2024doeblin`, one minus the KL contraction coefficient (the
strong data processing constant) :cite:`polyanskiy2017strong`, and one minus
the largest ratio :math:`I(X;Y) / H(X)`. For the binary symmetric channel
above they are :math:`2p`, :math:`4p(1-p)` and :math:`h(p)`:

.. ipython::

   In [8]: from dit.channelorder import erasure_threshold

   @doctest
   In [9]: [round(erasure_threshold(bsc, order), 4) for order in ("degraded", "less noisy", "more capable")]
   Out[9]: [0.2, 0.36, 0.469]

.. autofunction:: dit.channelorder.erasure_threshold
   :no-index:

.. autofunction:: dit.channelorder.doeblin_coefficient
   :no-index:

.. autofunction:: dit.channelorder.kl_contraction_coefficient
   :no-index:

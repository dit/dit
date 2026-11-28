.. kullback_leiber_divergence.rst
.. py:currentmodule:: dit.divergences

***************************
Kullback-Leibler Divergence
***************************

The Kullback-Leibler divergence, sometimes also called the *relative entropy*,
of a distribution :math:`p` from a distribution :math:`q` is defined as:

.. math::

   \DKL{p || q} = \sum_{x \in \mathcal{X}} p(x) \log_2 \frac{p(x)}{q(x)}

The Kullback-Leibler divergence quantifies the average number of *extra* bits
required to represent a distribution :math:`p` when using an arbitrary
distribution :math:`q`. This can be seen through the following identity:

.. math::

   \DKL{p || q} = \xH{p || q} - \H{p}

Where the :doc:`/measures/divergences/cross_entropy` quantifies the total cost of encoding :math:`p`
using :math:`q`, and the :doc:`/measures/multivariate/entropy` quantifies the true,
minimum cost of encoding :math:`p`. For example, let's consider the cost of
representing a biased coin by a fair one:

.. ipython::

   In [1]: from dit.divergences import kullback_leibler_divergence

   In [2]: p = dit.Distribution(['0', '1'], [3/4, 1/4])

   In [3]: q = dit.Distribution(['0', '1'], [1/2, 1/2])

   @doctest float
   In [4]: kullback_leibler_divergence(p, q)
   Out[4]: 0.18872187554086717

That is, it costs us :math:`0.1887` bits of wasted overhead by using a
mismatched distribution.


Not a Metric
============

Although the Kullback-Leibler divergence is often used to see how "different"
two distributions are, it is not a metric. Importantly, it is neither symmetric
nor does it obey the triangle inequality. It does, however, have the following
property:

.. math::

   \DKL{p || q} \ge 0

with equality if and only if :math:`p = q`. This makes it a `premetric
<http://en.wikipedia.org/wiki/Metric_(mathematics)#Premetrics>`_.


Axiomatic Characterization
==========================

Up to its units, the Kullback-Leibler divergence is the only divergence with
four natural properties. Let :math:`D` assign a value in :math:`[0, \infty]`
to each pair of distributions on a common finite alphabet, and ask that it be

1. *monotone*: processing both distributions by the same channel :math:`T`
   cannot increase it, :math:`D(pT \| qT) \le D(p \| q)`;
2. *additive* on independent pairs,
   :math:`D(p_0 \otimes p_1 \| q_0 \otimes q_1) = D(p_0 \| q_0) + D(p_1 \| q_1)`;
3. *superadditive* against independent references,
   :math:`D(p_{XY} \| q_X \otimes q_Y) \ge D(p_X \| q_X) + D(p_Y \| q_Y)`;
4. *lower semicontinuous* in each argument separately.

If :math:`D` is finite and positive on at least one pair, then
:math:`D(p \| q) = D(\delta \| u) \, \DKL{p || q}`, where
:math:`\delta = (1, 0)` and :math:`u = (1/2, 1/2)` :cite:`longo2026axioms`.
The condition excludes three divergences with all four properties: the one
that is identically zero, the one that is identically infinite, and the one
that is zero on equal arguments and infinite otherwise. Longo proves the
theorem for states on arbitrary von Neumann algebras; for matrices, Matsumoto
:cite:`matsumoto2010reverse` and Wilming, Gallego and Eisert
:cite:`wilming2017axiomatic` had characterized the relative entropy by related
axioms. The proof runs through binary hypothesis testing; see
:doc:`/measures/divergences/one_shot_divergences`.

For the Kullback-Leibler divergence, the superadditivity gap is exactly the
mutual information, whatever the reference:

.. math::

   \DKL{p_{XY} || q_X \otimes q_Y} = \DKL{p_X || q_X} + \DKL{p_Y || q_Y} + \I{X : Y}

This is the chain rule, which ``crvs`` computes, applied to a product
reference:

.. ipython::

   In [5]: from dit.shannon import mutual_information

   In [6]: pxy = dit.Distribution(['00', '01', '11'], [1/2, 1/4, 1/4])

   In [7]: ref = q @ q

   @doctest float
   In [8]: kullback_leibler_divergence(pxy, ref)
   Out[8]: 0.5

   @doctest float
   In [9]: kullback_leibler_divergence(pxy, ref, rvs=[0]) + kullback_leibler_divergence(pxy, ref, rvs=[1]) + mutual_information(pxy, [0], [1])
   Out[9]: 0.5000000000000001

   @doctest float
   In [10]: kullback_leibler_divergence(pxy, ref, rvs=[0]) + kullback_leibler_divergence(pxy, ref, rvs=[1], crvs=[0])
   Out[10]: 0.5000000000000001

None of the four properties can be dropped: each divergence below has all of
them but one.

.. list-table::
   :header-rows: 1

   * - Divergence
     - Lacks
     - Witness
   * - :py:func:`cross_entropy`
     - monotonicity
     - :math:`\xH{\delta || \delta} = 0`, but a channel that outputs a fair
       coin turns it into :math:`\xH{u || u} = 1`
   * - :math:`\chi^2`, ``tsallis_divergence(p, q, 2)``
     - additivity
     - :math:`\chi^2(p \otimes p \| q \otimes q) = (1 + \chi^2(p \| q))^2 - 1`
   * - ``renyi_divergence(p, q, alpha)``, for
       :math:`\alpha \in (0, 1) \cup (1, \infty]`
     - superadditivity
     - below
   * - ``renyi_divergence(p, q, 0)``
     - lower semicontinuity in :math:`p`
     - :math:`D_0((1 - 1/k, 1/k) \| u) = 0` for every :math:`k`, but
       :math:`D_0(\delta \| u) = 1`

For example, two perfectly correlated fair bits, measured against a pair of
independent and nearly deterministic bits, have a Rényi divergence of order
1/2 smaller than the sum for their marginals:

.. ipython::

   In [11]: from dit.divergences import renyi_divergence

   In [12]: corr = dit.Distribution(['00', '11'], [1/2, 1/2])

   In [13]: skew = dit.Distribution(['0', '1'], [1/100, 99/100])

   @doctest float
   In [14]: renyi_divergence(corr, skew @ skew, 1/2)
   Out[14]: 0.9999999999999998

   @doctest float
   In [15]: renyi_divergence(corr, skew @ skew, 1/2, rvs=[0]) + renyi_divergence(corr, skew @ skew, 1/2, rvs=[1])
   Out[15]: 1.476342729015483


The Jeffreys Divergence
=======================

The asymmetry can be removed by adding both directions together, giving the
Jeffreys divergence :cite:`jeffreys1946invariant`:

.. math::

   J(p, q) = \DKL{p || q} + \DKL{q || p}

.. ipython::

   In [16]: from dit.divergences import jeffreys_divergence

   @doctest float
   In [17]: jeffreys_divergence(p, q)
   Out[17]: 0.39624062518028913

This is symmetric and still vanishes only when :math:`p = q`, but it is not a
metric either: it does not obey the triangle inequality. It is also infinite
unless the two distributions share a support, since each direction separately
requires absolute continuity. For a symmetric alternative that stays finite,
see the :doc:`/measures/divergences/jensen_shannon_divergence`; for symmetric
quantities that *are* metrics, see
:doc:`/measures/divergences/variational_distance`.


API
===

:py:func:`relative_entropy` is an alias for
:py:func:`kullback_leibler_divergence`.

.. autofunction:: kullback_leibler_divergence
   :no-index:

.. autofunction:: jeffreys_divergence
   :no-index:

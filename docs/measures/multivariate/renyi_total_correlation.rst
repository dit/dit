.. renyi_total_correlation.rst
.. py:currentmodule:: dit.multivariate

.. _renyi_total_correlation:

***********************
Rényi Total Correlation
***********************

The default ``method='entropy'`` generalizes the :ref:`total_correlation` :cite:`watanabe1960information` by replacing each Shannon entropy with a :doc:`/measures/other/renyi_entropy` of order :math:`\alpha`:

.. math::

   \op{T_\alpha}{X_{0:n}} = \sum_{i} \RE{\alpha}{X_i} - \RE{\alpha}{X_{0:n}}

At :math:`\alpha = 1` this is exactly the total correlation.

.. ipython::

   In [1]: from dit.multivariate import renyi_total_correlation as T

   In [2]: d = dit.example_dists.And()

   @doctest float
   In [3]: T(d, 1)
   Out[3]: 0.8112781244591329

   @doctest float
   In [4]: T(d, 2)
   Out[4]: 0.6780719051126378

Only joint Rényi entropies appear, so no conditional Rényi entropy is needed. This is what lets the :ref:`renyi_dual_total_correlation` and the :ref:`renyi_caekl_mutual_information` be built on top of it.

Independent variables share nothing at any order:

.. ipython::

   In [5]: d = dit.Distribution(['00', '01', '10', '11'], [1/4]*4)

   @doctest float
   In [6]: T(d, 5)
   Out[6]: 0.0

Two inequivalent definitions
============================

The entropy difference above appears explicitly in `Eq. (4) of arXiv:1611.02046 <https://arxiv.org/abs/1611.02046>`_. It is not generally nonnegative: for probabilities ``[0.8, 0.1, 0.1]`` on ``['00', '01', '10']``, its order-two value is approximately -0.02685 bits. Rényi entropy lacks the general subadditivity property that guarantees nonnegativity in the Shannon case.

For a nonnegative dependence measure, use ``method='divergence'``:

.. math::

   T^{\mathrm{div}}_\alpha(X_{0:n})
   = D_\alpha\!\left(P_{X_{0:n}}\,\middle\|\,\prod_i P_{X_i}\right).

This extends the bivariate Rényi q-information of `Eq. (3) of arXiv:2303.17762 <https://arxiv.org/abs/2303.17762>`_ to multiple groups. It inherits nonnegativity, monotonicity in the order, and data processing under independent local channels from Rényi divergence. For positive orders it vanishes exactly at joint independence. At order zero it only tests support: a dependent full-support distribution can also give zero. At order one the two methods coincide with Shannon total correlation.

For example::

   d = dit.Distribution(['00', '01', '10'], [0.8, 0.1, 0.1])
   renyi_total_correlation(d, 2, method='divergence')  # about 0.01770 bits

The product uses the actual group marginals, not the product distribution minimizing Rényi divergence. That minimization gives another inequivalent generalization. The bivariate result is also not Sibson mutual information, which minimizes only one reference marginal. There is no unique Rényi total correlation away from order one.

The default remains the entropy difference for compatibility; the Rényi dual total correlation and CAEKL functions continue using that definition. Conditioning is unsupported for both methods. The divergence method explicitly constructs the product sample space, which can grow exponentially with the number of groups.

API
===

.. autofunction:: renyi_total_correlation
   :no-index:

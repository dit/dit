.. assisted_omniscience.rst
.. py:currentmodule:: dit.multivariate

.. _assisted_omniscience:

********************
Assisted Omniscience
********************

Terminals :math:`1, \ldots, n` each observe one of :math:`X_1, \ldots, X_n`, and a helper who sees all of them broadcasts a single public message :math:`U`. The **assisted omniscience** is the least entropy of a message that lets every terminal recover the whole joint outcome from its own observation:

.. math::

   \min_U \H{U} \quad \text{s.t.} \quad \H{X_{-i} \mid X_i, U} = 0 \quad \text{for all } i,

where :math:`X_{-i}` denotes all the variables except :math:`X_i`. This is the single-shot, zero-error form of the *complementary delivery* problem :cite:`ravi2016broadcast`, in which each receiver demands exactly what its side information lacks. Huffman coding :math:`U` gives a binary code at most one bit longer on average. Since a code need only be prefix-free between outcomes that some terminal confuses, the shortest code can also be shorter than the assisted omniscience, but only by a logarithmic term :cite:`alon1996source`.

A message works exactly when it takes different values on any two outcomes that some terminal cannot tell apart, that is, on any two outcomes that agree in some :math:`X_i`. So a valid :math:`U` is a coloring of the graph on the support joining such outcomes (for two terminals, the *rook's graph* of :cite:`ravi2016broadcast`), and the assisted omniscience is its chromatic entropy :cite:`alon1996source`, the least entropy of a coloring. A function of the outcome attains it.

Bounds
======

Each terminal must learn the rest from :math:`U`, so :math:`\H{U} \geq \H{X_{-i} \mid X_i}` for every :math:`i`, and :math:`U = (X_1, \ldots, X_n)` always works:

.. math::

   \max_i \H{X_{-i} \mid X_i} \leq \operatorname{A}[X_1 : \cdots : X_n] \leq \H{X_1, \ldots, X_n}

Over many independent copies, the rate per copy falls to the lower bound :cite:`ravi2016broadcast`, which is also the vanishing-error rate given by Slepian–Wolf coding. A single copy can need much more. For ``xor``, any two outcomes agree in exactly one variable, so every outcome needs its own color, and the assisted omniscience is the full two bits although each terminal lacks only one:

.. ipython::

   In [1]: from dit.multivariate import assisted_omniscience

   In [2]: xor = dit.example_dists.Xor()

   @doctest float
   In [3]: assisted_omniscience(xor)
   Out[3]: 2.0

Two independent copies need only one bit each. Write each terminal's pair of bits as an element of :math:`\mathrm{GF}(4)`, so the terminals see :math:`a`, :math:`b` and :math:`a + b`. The message :math:`U = a + \omega b`, with :math:`\omega \notin \{0, 1\}`, then lets each terminal solve for the other two:

.. ipython::

   In [4]: pair = (xor @ xor).coalesce([[0, 3], [1, 4], [2, 5]])

   @doctest float
   In [5]: assisted_omniscience(pair)
   Out[5]: 2.0

Without a helper, the terminals must talk among themselves. They then need :func:`~dit.multivariate.secret_key_agreement.omniscience_rate` bits per copy, 1.5 for ``xor`` (see :ref:`secret key agreement`), which lies between the one bit the helper needs over many copies and the two bits it needs for one.

Terminals and Conditioning
==========================

As with other multivariate measures, ``rvs`` groups the variables into terminals, and variables in no group are ignored. With ``crvs``, every terminal also knows :math:`Z`, and the measure is the least :math:`\H{U \mid Z}` subject to :math:`\H{X_{-i} \mid X_i, U, Z} = 0`, the average over :math:`z` of the assisted omniscience of the conditional distributions.

.. ipython::

   @doctest float
   In [6]: assisted_omniscience(xor, [[0], [1]])
   Out[6]: 1.0

   @doctest float
   In [7]: assisted_omniscience(xor, [[0], [1]], [2])
   Out[7]: 0.0

Computation
===========

The entropy of a coloring is a sum over its color classes, so ``dit`` solves a set partitioning integer program with one binary variable per set of outcomes that differ pairwise in every variable. Finding a minimum entropy coloring is NP-hard in general, and the number of such sets grows exponentially with the support: a full-support pair of variables with six values each takes about a second, and one with seven values each takes tens of seconds.

API
===

.. autofunction:: assisted_omniscience
   :no-index:

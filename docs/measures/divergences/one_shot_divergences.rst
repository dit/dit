.. one_shot_divergences.rst
.. py:currentmodule:: dit.divergences

********************
One-Shot Divergences
********************

The Kullback-Leibler divergence describes hypothesis testing with many independent samples. The divergences on this page describe a single shot: how well one observation separates a distribution :math:`P` from a distribution :math:`Q`. A randomized test is a function :math:`T : \mathcal{X} \to [0, 1]`, the probability of deciding for :math:`P` on observing :math:`x`. When :math:`P` is true it errs with probability :math:`1 - P(T)`, where :math:`P(T) = \sum_x p(x) T(x)`; when :math:`Q` is true it errs with probability :math:`Q(T)`.

Hypothesis-Testing Divergence
=============================

The smallest error under :math:`Q`, among tests that err with probability at most :math:`\epsilon` under :math:`P`, is

.. math::

   \beta_\epsilon(P \| Q) = \min \left\{ Q(T) : 0 \leq T \leq 1,\ P(T) \geq 1 - \epsilon \right\},

and the hypothesis-testing divergence :cite:`wang2012one` is

.. math::

   D_H^\epsilon(P \| Q) = -\log_2 \beta_\epsilon(P \| Q).

By the Neyman-Pearson lemma, an optimal test decides for :math:`P` on the outcomes with the largest likelihood ratios :math:`p(x) / q(x)`, and randomizes on the last outcome it needs. To tell a biased coin from a fair one with :math:`\epsilon = 0.1`, it decides for the bias on heads, and on tails with probability :math:`3/5`, so :math:`\beta_{0.1} = 1/2 + 3/10 = 4/5`:

.. ipython::

   In [1]: from dit.divergences import hypothesis_testing_divergence

   In [2]: p = dit.Distribution(['0', '1'], [3/4, 1/4])

   In [3]: q = dit.Distribution(['0', '1'], [1/2, 1/2])

   @doctest float
   In [4]: hypothesis_testing_divergence(p, q, 0.1)
   Out[4]: 0.3219280948873623

Its properties:

* At :math:`\epsilon = 0` it is the Rényi divergence of order 0, :math:`-\log_2 Q(\operatorname{supp} P)`.
* It obeys the data-processing inequality.
* It does not vanish on equal distributions: :math:`\beta_\epsilon(P \| P) = 1 - \epsilon`, so :math:`D_H^\epsilon(P \| P) = -\log_2(1 - \epsilon)`.
* It is bounded by the Kullback-Leibler divergence :cite:`wang2012one`:

  .. math::

     D_H^\epsilon(P \| Q) \leq \frac{\DKL{P || Q} + h(\epsilon)}{1 - \epsilon}.

Conventions differ in the literature. Polyanskiy, Poor and Verdú :cite:`polyanskiy2010channel` write :math:`\beta_\alpha` with :math:`\alpha = 1 - \epsilon` the probability of deciding for :math:`P` when it is true, and some authors normalize the divergence to :math:`-\log_2(\beta_\epsilon / (1 - \epsilon))`, which vanishes on equal distributions.

Stein's Lemma
-------------

For independent samples, the divergence grows at the rate of the Kullback-Leibler divergence, whatever the error :math:`\epsilon \in (0, 1)` :cite:`wang2012one`:

.. math::

   \lim_{n \to \infty} \frac{1}{n} D_H^\epsilon(P^{\otimes n} \| Q^{\otimes n}) = \DKL{P || Q}.

Cover and Thomas :cite:`Cover2006` prove this for :math:`\epsilon < 1/2` and deterministic tests.

The likelihood ratio of :math:`n` coin flips depends only on the number of tails, so the binomial distributions of that number give the exact divergence without enumerating :math:`2^n` sequences. The pmf form takes them directly. The convergence is slow:

.. ipython::

   In [5]: from scipy.stats import binom

   In [6]: from dit.divergences import kullback_leibler_divergence

   In [7]: from dit.divergences.pmf import hypothesis_testing_divergence as d_h

   In [8]: def rate(n, epsilon=0.1):
      ...:     k = np.arange(n + 1)
      ...:     return d_h(binom.pmf(k, n, 0.3), binom.pmf(k, n, 0.6), epsilon) / n

   @doctest float
   In [9]: [round(rate(n), 4) for n in (10, 100, 1000)]
   Out[9]: [0.192, 0.2045, 0.2381]

   @doctest float
   In [10]: kullback_leibler_divergence(dit.Distribution(['0', '1'], [0.7, 0.3]), dit.Distribution(['0', '1'], [0.4, 0.6]))
   Out[10]: 0.26514844544032257

Hockey-Stick Divergence
=======================

The hockey-stick divergence :cite:`polyanskiy2010channel,sason2016f`, named for the shape of :math:`t \mapsto (t - \gamma)_+`, is

.. math::

   E_\gamma(P \| Q) = \sum_x \left(p(x) - \gamma q(x)\right)_+ = \max_A \left(P(A) - \gamma Q(A)\right),

the maximum running over events :math:`A`. At :math:`\gamma = 1` it is the :doc:`variational distance </measures/divergences/variational_distance>`. For :math:`\gamma \geq 1` it is the f-divergence of :math:`f(t) = (t - \gamma)_+`, but :py:func:`f_divergence` cannot compute it: that function omits the outcomes that :math:`Q` cannot produce, which contribute their full mass here. Smaller weights are allowed too, and satisfy :math:`E_\gamma(P \| Q) = 1 - \gamma + \gamma E_{1/\gamma}(Q \| P)`.

It is the Lagrangian dual of the smallest type-II error:

.. math::

   \beta_\epsilon(P \| Q) = \max_{\gamma > 0} \frac{1 - \epsilon - E_\gamma(P \| Q)}{\gamma}.

The best weight is the likelihood ratio of the outcome on which the optimal test randomizes. For the coins above that is tails, with :math:`\gamma = 1/2`:

.. ipython::

   In [11]: from dit.divergences import hockey_stick_divergence

   @doctest float
   In [12]: (1 - 0.1 - hockey_stick_divergence(p, q, 0.5)) / 0.5
   Out[12]: 0.8

API
===

The pmf forms, ``dit.divergences.pmf.hypothesis_testing_divergence(p, q, epsilon)`` and ``dit.divergences.pmf.hockey_stick_divergence(p, q, gamma)``, take two aligned probability vectors.

.. autofunction:: hypothesis_testing_divergence
   :no-index:

.. autofunction:: hockey_stick_divergence
   :no-index:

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

Smooth Max-Divergence
=====================

The max-divergence :cite:`datta2009min` of a distribution from :math:`Q` is the logarithm of its largest likelihood ratio, the :doc:`Rényi divergence </measures/divergences/generalized_divergences>` of order :math:`\infty`. It extends to subnormalized distributions :math:`\tilde{P}` as :math:`D_{\max}(\tilde{P} \| Q) = \log_2 \min \{ c : \tilde{p} \leq c q \}`. A single unlikely outcome can make it large, so the smooth max-divergence minimizes it over the subnormalized distributions within purified distance :math:`\epsilon` of :math:`P` :cite:`tomamichel2016quantum`:

.. math::

   D_{\max}^\epsilon(P \| Q) = \min \left\{ D_{\max}(\tilde{P} \| Q) : \tilde{p} \geq 0,\ \sum_x \tilde{p}(x) \leq 1,\ \sum_x \sqrt{\tilde{p}(x) p(x)} \geq \sqrt{1 - \epsilon^2} \right\}.

For a fixed bound :math:`c`, the best :math:`\tilde{p}` is :math:`\min(c q, t p)`, which caps the outcomes with the largest likelihood ratios, so the divergence is exact. For the coins above:

.. ipython::

   In [13]: from dit.divergences import smooth_max_divergence

   @doctest float
   In [14]: smooth_max_divergence(p, q, 0)
   Out[14]: 0.5849625007211562

   @doctest float
   In [15]: smooth_max_divergence(p, q, 0.1)
   Out[15]: 0.39798157189593725

Its properties:

* At :math:`\epsilon = 0` it is the Rényi divergence of order :math:`\infty`, and it decreases as :math:`\epsilon` grows.
* It obeys the data-processing inequality.
* It can be negative, because smoothing may lower the mass: :math:`D_{\max}^\epsilon(P \| P) = \log_2(1 - \epsilon^2)`.
* It is bounded through the hockey-stick divergence :cite:`tomamichel2016quantum`: if :math:`E_\gamma(P \| Q) = 1 - \sqrt{1 - \epsilon^2}`, then :math:`D_{\max}^\epsilon(P \| Q) \leq \log_2 \gamma`.
* It is bounded by the Rényi divergences of order :math:`\alpha > 1` :cite:`tomamichel2016quantum`:

  .. math::

     D_{\max}^\epsilon(P \| Q) \leq D_\alpha(P \| Q) + \frac{1}{\alpha - 1} \log_2 \frac{1}{1 - \sqrt{1 - \epsilon^2}}.

Datta :cite:`datta2009min` smooths instead over the subnormalized distributions with :math:`\sum_x |\tilde{p}(x) - p(x)| \leq \epsilon`. Like the hypothesis-testing divergence, the smooth max-divergence grows at the rate of the Kullback-Leibler divergence for independent samples :cite:`tomamichel2016quantum`, and slowly; for the coins of the Stein's lemma example:

.. ipython::

   In [16]: from dit.divergences.pmf import smooth_max_divergence as d_max

   In [17]: def max_rate(n, epsilon=0.1):
      ....:     k = np.arange(n + 1)
      ....:     return d_max(binom.pmf(k, n, 0.3), binom.pmf(k, n, 0.6), epsilon) / n

   @doctest float
   In [18]: [round(max_rate(n), 4) for n in (10, 100, 1000)]
   Out[18]: [0.5919, 0.4198, 0.3216]

API
===

The pmf forms, ``dit.divergences.pmf.hypothesis_testing_divergence(p, q, epsilon)``, ``dit.divergences.pmf.hockey_stick_divergence(p, q, gamma)`` and ``dit.divergences.pmf.smooth_max_divergence(p, q, epsilon)``, take two aligned probability vectors.

.. autofunction:: hypothesis_testing_divergence
   :no-index:

.. autofunction:: hockey_stick_divergence
   :no-index:

.. autofunction:: smooth_max_divergence
   :no-index:

.. secret_keys.rst
.. py:currentmodule:: dit.multivariate

.. _secret key agreement:

********************
Secret Key Agreement
********************

One of the only methods of encrypting a message from Alice to Bob such that no third party (Eve) can possibly decrypt it is a one-time pad.
This technique requires that Alice and Bob have a secret sequence of bits, :math:`S`, which Alice then encrypts by computing the exclusive-or of it with the plaintext, :math:`P`, to produce the cyphertext, :math:`C`: :math:`C = S \oplus P`.
Bob can then decrypt by ``xor``\ ing again: :math:`P = S \oplus C`.

In order to pull this off, Alice and Bob need to construct :math:`S` out of some sort joint randomness, :math:`p(x, y, z)`, and public communication, :math:`V`, which is assumed to have perfect fidelity.
The maximum rate at which :math:`S` can be constructed in the *secret key agreement rate*.

Background
==========

Given :math:`N` IID copies of a joint distribution governed by :math:`p(x, y, z)`, let :math:`X^N` denote the random variables observed by Alice, :math:`Y^N` denote the random variables observed by Bob, and :math:`Z^N` denote the random variables observed by Eve.
A *secret key agreement scheme* consists of functions :math:`f` and :math:`g`, as well as a protocol for public communication (producing :math:`V`), and is considered :math:`R`-achievable if:

.. math::

   S_X = f(X^N, V) \\
   S_Y = g(Y^N, V) \\
   p(S_X = S_Y = S) \geq 1 - \epsilon \\
   \I{S : V Z^N} \leq \epsilon \\
   \frac{1}{N} \H{S} \geq R - \epsilon

The maximum rate :math:`R` such that there exists a :math:`R`-achievable scheme is known as the *secret key agreement rate*.
Intuitively, this means there exists some procedure such that, for every :math:`N` observations, Alice and Bob can publicly converse and then construct :math:`S` bits which agree almost surely, and are almost surely independent of everything Eve has access to.
:math:`S` is then known as a *secret key*.

There are three general classes of secret key agreement rates, depending on which parties are permitted to communicate. We discuss them below.


No Communication
================

In the case that neither Alice nor Bob are permitted communication, the no-communication secret key agreement rate is given by:

.. math::

   \operatorname{S}[X : Y || Z] = \I{X \meet Y | Z}

where :math:`X \meet Y` is the :ref:`Gács-Körner Common Information` variable. It is computed by :py:func:`no_communication_skar`.


Secrecy Capacity
----------------

Consider the situation that no party is allowed to communication, but rather than passively observing :math:`p(X, Y, Z)` Alice has full access to driving the channel :math:`p(Y, Z | X)`.
In this case we arrive at a maximum secret-key agreement rate known as the *secrecy capacity*, which is given by:

.. math::

   \operatorname{S_C}[X \rightarrow Y || Z] = \displaystyle \max_{U - X - YZ} \I{U : Y} - \I{U : Z}

It is computed by :py:func:`secrecy_capacity_skar`.


One-Way Communication
=====================

If only Alice is allowed to publicly broadcast information, the secret key agreement rate is given by:

.. math::

   \operatorname{S}[X \rightarrow Y || Z] = \displaystyle \max_{V - U - X - YZ} \I{U : Y | V} - \I{U : Z | V}

:cite:`ahlswede1993common`. It suffices to take :math:`|V| \leq |X|` and :math:`|U| \leq |X|^2` :cite:`elgamal2011network`: :math:`V` splits Alice's distribution into at most :math:`|X|` parts, and :math:`U` splits each of those into at most :math:`|X|` further parts. It is computed by :py:func:`one_way_skar`.


Two-Way Communication
=====================

When both Alice and Bob are permitted communication, the secret key agreement rate, :math:`\operatorname{S}[X \leftrightarrow Y || Z]`, is much more difficult to compute, and in fact only upper and lower bounds on this rate are known.

Lower Bounds
------------

The first few lower bounds on two-way secret key agreement rate are simply symmetrized forms of the more restricted secret key agreement rates.


Lower Intrinsic Mutual Information
**********************************

The first lower bound on the secret key agreement rate is known in ``dit`` as the :py:func:`lower_intrinsic_mutual_information`, and is given by:

.. math::

   \I{X : Y \uparrow Z} = \max
      \begin{cases}
         \I{X : Y} - \I{X : Z} \\
         \I{X : Y} - \I{Y : Z} \\
         0
      \end{cases}


Secrecy Capacity
****************

Next is the secrecy capacity:

.. math::

   \I{X : Y \uparrow\uparrow Z} = \max
      \begin{cases}
         \displaystyle \max_{U - X - YZ} \I{U : Y} - \I{U : Z} \\
         \displaystyle \max_{U - Y - XZ} \I{U : X} - \I{U : Z}
      \end{cases}

This gives the secret key agreement rate when communication is not allowed.

Necessary Intrinsic Mutual Information
**************************************

A tighter bound is given by the :py:func:`necessary_intrinsic_mutual_information` :cite:`gohari2017achieving`, which is the maximum of the two one-way secret key agreement rates:

.. math::

   \I{X : Y \uparrow\uparrow\uparrow Z} = \max
      \begin{cases}
         \displaystyle \max_{V - U - X - YZ} \I{U : Y | V} - \I{U : Z | V} \\
         \displaystyle \max_{V - U - Y - XZ} \I{U : X | V} - \I{U : Z | V}
      \end{cases}


Interactive Intrinsic Mutual Information
****************************************

.. math::

   \I{X : Y \uparrow\uparrow\uparrow\uparrow Z} = \max
      \sum_{i \textrm{even}} \I{U_i : Y | U_{0 \ldots i}} - \I{U_i : Z | U_{0 \ldots i}} + \\
      \sum_{i \textrm{odd}}  \I{U_i : X | U_{0 \ldots i}} - \I{U_i : Z | U_{0 \ldots i}}


Iterated Public Discarding
**************************

The :py:func:`iterated_discarding_skar` restricts the interactive bound to protocols in which every auxiliary variable is a public keep/discard flag :cite:`maurer1993secret`.
Alice and Bob alternate rounds; in each round the speaker announces, independently for each position, whether to keep it, with a keep probability :math:`k_i(\cdot)` that depends only on their own symbol.
Discarded positions are abandoned, and on the surviving positions whichever party fares better sends their variable as a one-way key, yielding the final term :math:`\max\{\I{X : Y} - \I{X : Z}, \I{X : Y} - \I{Y : Z}\}` evaluated on the post-selected distribution.
Each round contributes :math:`\I{U_i : Y} - \I{U_i : Z}` (Alice speaking) or :math:`\I{U_i : X} - \I{U_i : Z}` (Bob speaking), weighted by the probability that a position survives the earlier rounds.

Because each round needs only one keep probability per symbol, this bound remains tractable for many more rounds than :py:func:`interactive_intrinsic_mutual_information`.
For example, the W distribution, :math:`\{100, 010, 001\}` uniformly, has a one-way secret key agreement rate of zero in both directions, while iterated discarding reaches approximately :math:`0.138`, :math:`0.164`, and :math:`0.174` bits with one, two, and three discarding rounds, approaching roughly :math:`0.186` bits as the number of rounds grows.


Upper Bounds
------------


Upper Intrinsic Mutual Information
***********************************
The secret key agreement rate is trivially upper bounded by:

.. math::

   \min\{ \I{X : Y}, \I{X : Y | Z} \}


.. _intrinsic mutual information:

Intrinsic Mutual Information
****************************

The :py:func:`intrinsic_mutual_information` :cite:`maurer1997intrinsic` is defined as:

.. math::

   \I{X : Y \downarrow Z} = \min_{p(\overline{z} | z)} \I{X : Y | \overline{Z}}

It is straightforward to see that :math:`p(\overline{z} | z)` being a constant achieves :math:`\I{X : Y}`, and :math:`p(\overline{z} | z)` being the identity achieves :math:`\I{X : Y | Z}`.
``dit`` uses both corruptions as seeds of the basin-hopping search, so the minima it considers always include these two values.


.. _reduced intrinsic mutual information:

Reduced Intrinsic Mutual Information
************************************

This bound can be improved, producing the :py:func:`reduced_intrinsic_mutual_information` :cite:`renner2003new`:

.. math::

   \I{X : Y \downarrow\downarrow Z} = \min_{U} \I{X : Y \downarrow ZU} + \H{U}

This bound improves upon the :ref:`Intrinsic Mutual Information` when a small amount of information, :math:`U`, can result in a larger decrease in the amount of information shared between :math:`X` and :math:`Y` given :math:`Z` and :math:`U`.

Although written as a nested minimization, the inner intrinsic mutual information is itself a minimization over :math:`p(\overline{z} | z u)`, and :math:`\H{U}` does not depend on :math:`\overline{Z}`. The two minimizations therefore combine into a single joint minimization over two chained channels, :math:`p(u | x y z)` and :math:`p(\overline{z} | z u)`:

.. math::

   \I{X : Y \downarrow\downarrow Z} = \min_{p(u | x y z),\, p(\overline{z} | z u)} \I{X : Y | \overline{Z}} + \H{U}

This is how ``dit`` computes it, with :math:`|\overline{Z}| \leq |Z| |U|` from the corresponding bound for the intrinsic mutual information :cite:`renner2003new`.


.. _minimal intrinsic mutual information:

Minimal Intrinsic Mutual Information
************************************

The :ref:`Reduced Intrinsic Mutual Information` can be further reduced into the :py:func:`minimal_intrinsic_total_correlation` :cite:`gohari2017comments`:

.. math::

   \I{X : Y \downarrow\downarrow\downarrow Z} = \min_{U} \I{X : Y | U} + \I{XY : U | Z}

Taking :math:`U` to be the optimal corruption :math:`\overline{Z}` of the :ref:`Intrinsic Mutual Information` makes :math:`\I{XY : U | Z}` vanish, so the minimal intrinsic mutual information is at most the intrinsic one; ``dit`` starts one run of its search there.


Two-Part Intrinsic Mutual Information
*************************************

The :py:func:`two_part_intrinsic_mutual_information` :cite:`gohari2010information,gohari2017comments` is:

.. math::

   \I{X : Y \downarrow\downarrow\downarrow\downarrow Z} = \inf_{J} \max_{V - U - XY - ZJ} \I{X : Y | J} + \I{U : J | V} - \I{U : Z | V}

The inner maximization is the one-way secret key agreement rate from :math:`XY` to :math:`J` with :math:`Z` eavesdropping.
No cardinality bound on :math:`J` is known, so the bound cannot be computed exactly :cite:`gohari2017comments`; any particular :math:`J` still yields a valid upper bound, provided the inner maximization is solved exactly.


Relaxed Two-Part Intrinsic Mutual Information
*********************************************

Because the inner maximization above is a one-way secret key agreement rate, it is bounded from above by the :ref:`Intrinsic Mutual Information` :math:`\I{XY : J \downarrow Z}` :cite:`maurer1997intrinsic`.
Substituting this gives the :py:func:`relaxed_two_part_intrinsic_mutual_information`:

.. math::

   \I{X : Y \downarrow\downarrow\downarrow\downarrow_r Z} = \min_{p(j | x y z),\, p(\overline{z} | z)} \I{X : Y | J} + \I{XY : J | \overline{Z}}

Since :math:`\I{XY : J \downarrow Z} \leq \I{XY : J | Z}`, it is never larger than the :ref:`Minimal Intrinsic Mutual Information`, and since it relaxes only the inner maximization, it is never smaller than the two-part intrinsic mutual information.
In fact it equals the minimal intrinsic mutual information.
For any :math:`J` and :math:`\overline{Z}`, :math:`\I{XY : J | \overline{Z}}` is at least the unique information :math:`UI(XY : J \setminus \overline{Z})` of :cite:`bertschinger2014quantifying`, which can only decrease when :math:`\overline{Z}` is replaced by :math:`Z`, from which it is generated (Property P.8 of :cite:`banerjee2025unique`).
The distribution attaining :math:`UI(XY : J \setminus Z)` keeps the joint distributions of :math:`XYZ` and of :math:`XYJ`, so its channel :math:`p(j | x y z)` is feasible for the minimal intrinsic mutual information, with the same :math:`\I{X : Y | J}` and with :math:`\I{XY : J | Z} = UI(XY : J \setminus Z)`.
The same argument shows that the bound :math:`B_g^{UI}` of :cite:`banerjee2025unique`, which puts this unique information in place of :math:`\I{XY : J | Z}`, equals it too.
Unlike the two-part bound, it is a single joint minimization over two channels, with :math:`|\overline{Z}| \leq |Z|` :cite:`christandl2003property`.
Restricting the size of :math:`J` or stopping at a local optimum can therefore only loosen it, never invalidate it, which is why :py:func:`two_way_skar` uses it in place of the two-part bound; its optimizer starts from that of the minimal intrinsic mutual information, so numerically it is never larger.


Less-Noisy Intrinsic Mutual Information
***************************************

If Eve's channel :math:`p(z | x y)` is *less noisy* than a channel :math:`p(j | x y)`, meaning :math:`\I{U : Z} \geq \I{U : J}` for every :math:`U - XY - ZJ` and every input distribution, then no protocol can distill more key against :math:`Z` than against :math:`J` :cite:`gohari2017achieving`. The :py:func:`less_noisy_intrinsic_mutual_information` :cite:`pauwels2026bipartite` optimizes over all such :math:`J`:

.. math::

   \I{X : Y \downarrow_{\mathrm{ln}} Z} = \inf_{p(j | x y) \,:\, p(z | x y) \succeq_{\mathrm{ln}} p(j | x y)} \I{X : Y | J}

Every degradation :math:`p(\overline{z} | z)` is dominated, so this never exceeds the :ref:`Intrinsic Mutual Information`, and it is never smaller than the inf-max upper bound of Gohari and Anantharam (2010), stated as Eq. (11) of :cite:`abin2026source`. It is not comparable in general to the reduced or minimal intrinsic mutual informations.

A channel is less noisy than another iff the difference of the two output entropies is concave in the input distribution :cite:`vandijk1997special`. That forces every dominated channel to factor as :math:`p(j | x y) = \sum_z p(z | x y) K(z, j)` for a real, possibly signed, matrix :math:`K`; ``dit`` optimizes over :math:`K`, imposing the concavity condition on a finite sample of input distributions.

The distribution ``bound_information`` of :cite:`pauwels2026bipartite` has :math:`\I{X : Y \downarrow Z} > 0` but :math:`\I{X : Y \downarrow_{\mathrm{ln}} Z} = 0`, and so a secret key agreement rate of zero. When :math:`X` and :math:`Y` are binary and :math:`Z = X \oplus Y`, every known upper bound, this one included, equals :math:`\I{X : Y}` :cite:`abin2026source`.

All Together Now
----------------

Taken together, we see the following structure:

.. math::

   \begin{aligned}
     &\min\{ \I{X : Y}, \I{X : Y | Z} \} \\
     &\quad \geq \I{X : Y \downarrow Z} \\
     &\quad\quad \geq \I{X : Y \downarrow\downarrow Z} \\
     &\quad\quad\quad \geq \I{X : Y \downarrow\downarrow\downarrow Z} = \I{X : Y \downarrow\downarrow\downarrow\downarrow_r Z} \\
     &\quad\quad\quad\quad \geq \I{X : Y \downarrow\downarrow\downarrow\downarrow Z} \\
     &\quad\quad\quad\quad\quad \geq S[X \leftrightarrow Y || Z] \\
     &\quad\quad\quad\quad\quad\quad \geq \I{X : Y \uparrow\uparrow\uparrow\uparrow Z} \\
     &\quad\quad\quad\quad\quad\quad\quad \geq \I{X : Y \uparrow\uparrow\uparrow Z} \\
     &\quad\quad\quad\quad\quad\quad\quad\quad \geq \I{X : Y \uparrow\uparrow Z} \\
     &\quad\quad\quad\quad\quad\quad\quad\quad\quad \geq \max\{ \I{X : Y \uparrow Z}, S[X : Y || Z] \} \\
     &\quad\quad\quad\quad\quad\quad\quad\quad\quad\quad \geq 0.0
   \end{aligned}

The secrecy capacity dominates both of the final two bounds: choosing :math:`U = X` (or :math:`U = Y`) recovers :math:`\I{X : Y \uparrow Z}`, and choosing :math:`U = X \meet Y` recovers :math:`S[X : Y || Z]`.
The final two bounds, however, are incomparable.
For example, let :math:`W`, :math:`A`, and :math:`B` be independent uniform bits, and let :math:`X = (W, A)`, :math:`Y = (W, B)`, and :math:`Z = (A, B)`.
Then :math:`S[X : Y || Z] = \H{W | Z} = 1` bit, since Alice and Bob share :math:`W` and Eve knows nothing about it, while :math:`\I{X : Y} = \I{X : Z} = \I{Y : Z} = 1` bit, so :math:`\I{X : Y \uparrow Z} = 0`.

Generalizations
---------------

Most of the above bounds have straightforward multivariate generalizations. These are not necessarily bounds on the multiparty secret key agreement rate. For example, one could compute the :py:func:`minimal_intrinsic_dual_total_correlation`:

.. math::

   \B{X_0 : \ldots : X_n \downarrow\downarrow\downarrow Z} = \min_{U} \B{X_0 : \ldots : X_n | U} + \I{X_0, \ldots, X_n : U | Z}

Each upper bound is available with the :ref:`total_correlation`, the
:ref:`dual_total_correlation`, or the :ref:`caekl_mutual_information` in place of
the mutual information. In the bivariate case all three coincide with the
bound above. The ``*_mutual_information`` names are aliases for the total
correlation forms.

.. list-table::
   :header-rows: 1

   * - Bound
     - Total correlation
     - Dual total correlation
     - CAEKL mutual information
   * - Upper
     - :py:func:`upper_intrinsic_total_correlation`
     - :py:func:`upper_intrinsic_dual_total_correlation`
     - :py:func:`upper_intrinsic_caekl_mutual_information`
   * - Intrinsic
     - :py:func:`intrinsic_total_correlation`
     - :py:func:`intrinsic_dual_total_correlation`
     - :py:func:`intrinsic_caekl_mutual_information`
   * - Reduced intrinsic
     - :py:func:`reduced_intrinsic_total_correlation`
     - :py:func:`reduced_intrinsic_dual_total_correlation`
     - :py:func:`reduced_intrinsic_CAEKL_mutual_information`
   * - Minimal intrinsic
     - :py:func:`minimal_intrinsic_total_correlation`
     - :py:func:`minimal_intrinsic_dual_total_correlation`
     - :py:func:`minimal_intrinsic_CAEKL_mutual_information`
   * - Two-part intrinsic
     - :py:func:`two_part_intrinsic_total_correlation`
     - :py:func:`two_part_intrinsic_dual_total_correlation`
     - :py:func:`two_part_intrinsic_CAEKL_mutual_information`

Examples
--------

Let us consider a few examples:

.. ipython::

   In [1]: from dit.multivariate.secret_key_agreement import *

   In [2]: from dit.example_dists.intrinsic import intrinsic_1, intrinsic_2, intrinsic_3

First, we consider the distribution ``intrinsic_1``:

.. ipython::

   In [3]: print(intrinsic_1)

With upper bounds:

.. ipython::

   @doctest float
   In [4]: upper_intrinsic_mutual_information(intrinsic_1, [[0], [1]], [2])
   Out[4]: 0.5

We see that the trivial upper bound is 0.5, because without conditioning on :math:`Z`, :math:`X` and :math:`Y` can agree when the observe either a :math:`2` or a :math:`3`, which results in :math:`\I{X : Y} = 0.5`. Given :math:`Z`, however, that information is no longer private. But, given :math:`Z`, a conditional dependence is induced between :math:`X` and :math:`Y`: :math:`Z` knows that if she is a :math:`0` that :math:`X` and :math:`Y` agree, and if she is a :math:`1` they disagree. This results :math:`\I{X : Y | Z} = 0.5`. In either case, however, :math:`X` and :math:`Y` can not agree upon a secret key: in the first case the eavesdropper knows their correlation, while in the second they are actually independent.

The :py:func:`intrinsic_mutual_information`, however can detect this:

.. ipython::

   @doctest float
   In [5]: intrinsic_mutual_information(intrinsic_1, [[0], [1]], [2])
   Out[5]: 0.0

Next, let's consider the distribution ``intrinsic_2``:

.. ipython::

   In [7]: print(intrinsic_2)

In this case, :math:`Z` no longer can distinguish between the case where :math:`X` and :math:`Y` can agree on a secret bit, and when they can not, because she can not determine when they are in the :math:`01` regime or in the :math:`23` regime:

.. ipython::

   @doctest float
   In [8]: intrinsic_mutual_information(intrinsic_2, [[0], [1]], [2])
   Out[8]: 1.5

This seems to imply that :math:`X` and :math:`Y` can adopt a scheme such as: if they observe either a :math:`0` or a :math:`1`, write down :math:`0`, and if they observe either a :math:`2` or a :math:`3`, write that down. This has a weakness, however: what if :math:`Z` were able to distinguish the two regimes? This costs her :math:`1` bit, but reduces the secrecy of :math:`X` and :math:`Y` to nil. Thus, the secret key agreement rate is actually only :math:`1` bit:

.. ipython::

   @doctest float
   In [9]: minimal_intrinsic_mutual_information(intrinsic_2, [[0], [1]], [2], bounds=(3,))
   Out[9]: 1.0

Two further sources come from :cite:`abin2026source`. In the ``deterministic_erasure`` source, :math:`X` is uniform on four symbols, Eve sees :math:`Z = \lfloor X / 2 \rfloor`, and Bob sees :math:`X` through an erasure channel with erasure probability :math:`\epsilon`. Abin and Gohari show that one-way communication achieves the upper bound :math:`\I{X : Y | Z} = (1 - \epsilon) \H{X | Z}`. Because :math:`Z` is a function of :math:`X`, :math:`Y - X - Z` is a Markov chain, so this also follows from the trivial lower bound :math:`\I{X : Y} - \I{Y : Z} = \I{X : Y | Z}` :cite:`maurer1993secret`. Here it is with :math:`\epsilon = 0.3`:

.. ipython::

   In [10]: from dit.example_dists.intrinsic import deterministic_erasure_source, xor_key

   @doctest float
   In [11]: lower_intrinsic_mutual_information(deterministic_erasure_source, [[0], [1]], [2])
   Out[11]: 0.7

   @doctest float
   In [12]: intrinsic_mutual_information(deterministic_erasure_source, [[0], [1]], [2])
   Out[12]: 0.7

The ``xor_key`` source has binary :math:`X` and :math:`Y` with any joint distribution, and :math:`Z = X \oplus Y`. Every known upper bound equals :math:`\I{X : Y}`, and the true rate is open: Abin and Gohari conjecture that it is smaller for some distributions.

.. ipython::

   In [13]: d = xor_key([0.4, 0.1, 0.2, 0.3])

   @doctest float
   In [14]: upper_intrinsic_mutual_information(d, [[0], [1]], [2])
   Out[14]: 0.12451124978365313

   @doctest float
   In [15]: intrinsic_mutual_information(d, [[0], [1]], [2])
   Out[15]: 0.12451124978365313


Sources with Known Rates
************************

Exact secret key agreement rates are known for only a few sources, and ``dit`` includes several as test cases, each with its ``secret_rate`` attribute set:

* ``chitambar_bob_speaks``: the rate :math:`\I{X : Y | Z} = 1/3` is achieved when Bob announces whether :math:`y \in \{0, 1\}`, but not by one-way communication from Alice :cite:`chitambar2015distributions`.
* ``chitambar_two_way``: the rate :math:`\I{X : Y | Z} = 1/5` needs both parties to announce whether their symbol lies in :math:`\{0, 1\}`; one-way communication in either direction falls short :cite:`chitambar2015distributions`.
* ``james_problem``: the "Problem" distribution of :cite:`james2019unique`, with the rate :math:`1/2` attained by one-way communication and matched by :math:`\I{X : Y}`.
* ``reversely_degraded(a, b, c, e)``: two independent components, one degraded toward Bob and one toward Alice, with rate :math:`\I{X : Y | Z}`; achieving it needs two-way communication :cite:`ahlswede1993common`.
* ``gisin_wolf(alpha)``: a standard-basis measurement of a family of qutrit states :cite:`gisin2000linking`. For :math:`2 \leq \alpha \leq 3`, a degradation of :math:`Z` makes :math:`X` and :math:`Y` independent, so the rate is :math:`0`; outside that interval it is positive :cite:`pauwels2026bipartite` but unknown.
* ``doubly_symmetric_binary_erasure(p, eps)``: uniform bits :math:`X` and :math:`Y` that agree with probability :math:`p > 1/2`, with Eve seeing both with probability :math:`1 - \epsilon` and an erasure otherwise. The two-way rate vanishes if and only if :math:`\epsilon \leq (1 - p) / p` :cite:`maurer1999unconditionally`, the one-way rate if and only if :math:`\epsilon \leq 4 p (1 - p)` :cite:`gohari2017achieving`, and the unique information of either party with respect to Eve if and only if :math:`\epsilon \leq 2 (1 - p)`, which lies between the two :cite:`banerjee2025unique`.
* ``erasure_satellite(eps)``: a uniform bit that Alice, Bob, and Eve each receive through an independent erasure channel with erasure probability :math:`\epsilon`. Two-way communication reaches the rate :math:`\I{X : Y | Z} = \epsilon (1 - \epsilon)^2` :cite:`gohari2017comments`, yet every pair of the three variables has the same distribution, so the one-way rates and the unique information of either party vanish :cite:`banerjee2025unique`.

.. ipython::

   In [16]: from dit.example_dists.intrinsic import chitambar_two_way

   @doctest float
   In [17]: upper_intrinsic_mutual_information(chitambar_two_way, [[0], [1]], [2])
   Out[17]: 0.2

   @doctest float
   In [18]: chitambar_two_way.secret_rate
   Out[18]: 0.2


Multiterminal Secret Key Capacity
=================================

When there is no eavesdropper side information but many terminals, the secret key capacity is known exactly :cite:`csiszar2004secrecy`.
Each terminal :math:`j \in \mathcal{M}` observes :math:`X_j`, all of them may discuss publicly, and only the terminals in a key set :math:`\mathcal{A} \subseteq \mathcal{M}` must end up with the key; the rest are *helpers*, from whom the key need not be hidden.
The capacity is

.. math::

   C_{SK}^{\mathcal{A}} = \H{X_\mathcal{M}} - R_{CO}^{\mathcal{A}}

where :math:`R_{CO}^{\mathcal{A}}` is the minimum rate of communication for omniscience, the least total public discussion after which every terminal in :math:`\mathcal{A}` knows every :math:`X_j`:

.. math::

   R_{CO}^{\mathcal{A}} = \min \sum_{j \in \mathcal{M}} R_j
   \quad \text{s.t.} \quad
   \sum_{j \in \mathcal{B}} R_j \geq \H{X_\mathcal{B} | X_{\mathcal{B}^c}}
   \quad \forall\, \emptyset \neq \mathcal{B} \subsetneq \mathcal{M},\ \mathcal{A} \not\subseteq \mathcal{B}

``dit`` solves this linear program directly, so the cost grows as :math:`2^{|\mathcal{M}|}`.
If some terminals are compromised, revealing :math:`X_\mathcal{D}` to the eavesdropper while still cooperating, the private key capacity is the same expression with every entropy conditioned on :math:`X_\mathcal{D}`; pass those variables as ``crvs``.
When :math:`\mathcal{A} = \mathcal{M}`, the capacity is the :ref:`caekl_mutual_information`.
If instead a helper who sees every :math:`X_j` does all the talking, the one-shot, zero-error version of omniscience is the :ref:`assisted_omniscience`.

Helpers can create key where none existed. If Alice and Bob hold independent uniform bits and a helper holds their ``xor``, Alice and Bob alone share nothing, but after the helper announces its bit they share one secret bit:

.. ipython::

   In [19]: d = dit.Distribution(['000', '011', '101', '110'], [1/4] * 4)

   @doctest float
   In [20]: secret_key_capacity(d, [[0], [1], [2]], key_terminals=[0, 1])
   Out[20]: 1.0

   @doctest float
   In [21]: omniscience_rate(d, [[0], [1], [2]], key_terminals=[0, 1])
   Out[21]: 1.0

.. autofunction:: secret_key_capacity
   :no-index:

.. autofunction:: omniscience_rate
   :no-index:

Partition Bound
---------------

The dual of this linear program optimizes over fractional partitions of the terminals; restricting it to ordinary partitions gives an upper bound on the capacity :cite:`csiszar2004secrecy`:

.. math::

   C_{SK}^{\mathcal{A}} \leq \min_{\mathcal{P}} \frac{1}{|\mathcal{P}| - 1} \left( \sum_{C \in \mathcal{P}} \H{X_C} - \H{X_\mathcal{M}} \right)

where the minimum is over partitions :math:`\mathcal{P}` of :math:`\mathcal{M}` into at least two blocks, each containing a key terminal.
When :math:`\mathcal{A} = \mathcal{M}`, this is the partition formula of the :ref:`caekl_mutual_information`, and it holds with equality :cite:`chan2015multivariate`.
With helpers, it holds with equality for every source exactly when :math:`|\mathcal{A}| \in \{2, |\mathcal{M}| - 2, |\mathcal{M}| - 1, |\mathcal{M}|\}` :cite:`pathegama2026tightness`, and so always when there are at most five terminals.
In particular, two key terminals :math:`a` and :math:`b` can agree on as much key as the least mutual information across a cut separating them, however many helpers there are:

.. math::

   C_{SK}^{\{a, b\}} = \min_{a \in \mathcal{B},\ b \notin \mathcal{B}} \I{X_\mathcal{B} : X_{\mathcal{B}^c}}

For other key sets the bound can be strict, which is why ``dit`` solves the linear program rather than searching partitions.
In Chan's example :cite:`chan2008tightness`, four independent uniform bits sit on the vertices of a tetrahedron, and each of six terminals observes the ``xor`` of the bits at the two ends of one edge.
When the key terminals are the three edges of a triangle (the first three below), every such partition gives at least one bit, but the capacity is :math:`3/4` of a bit:

.. ipython::

   In [22]: from itertools import product

   In [23]: edges = [(0, 2), (0, 3), (2, 3), (1, 2), (1, 3), (0, 1)]

   In [24]: outcomes = sorted({''.join(str(y[u] ^ y[v]) for u, v in edges) for y in product([0, 1], repeat=4)})

   In [25]: chan = dit.Distribution(outcomes, [1/8] * 8)

   @doctest float
   In [26]: secret_key_capacity(chan, key_terminals=[0, 1, 2])
   Out[26]: 0.75


Secret Key Cost
===============

Secret key agreement asks how much key can be extracted from :math:`p(x, y, z)`. The reverse question asks how much secret key Alice and Bob must consume to *form* :math:`p(x, y, z)`: starting from shared secret bits, they use local operations and public communication to produce :math:`X^N Y^N`, such that Eve could simulate the public transcript by processing :math:`Z^N`. The minimal rate is the :py:func:`secret_key_cost`, also called the information of formation :cite:`renner2003bounds`. Winter found a single-letter formula for it :cite:`winter2005secret,chitambar2016private`:

.. math::

   \operatorname{K_c}[X : Y || Z] = \min_{\substack{XY - Z - U \\ X - UV - Y}} \I{XY : V | U}

with :math:`|U| \leq |Z| + 1` and :math:`|V| \leq |X||Y|`. For each choice of :math:`U` the inner minimization is the conditional :doc:`Wyner common information </measures/common_informations/wyner_common_information>` :math:`\C{X : Y | U}`, so the secret key cost is a Wyner common information minimized over degradations of :math:`Z`, just as the :ref:`Intrinsic Mutual Information` minimizes the conditional mutual information. Since :math:`\C{X : Y | U} \geq \I{X : Y | U}`,

.. math::

   S[X \leftrightarrow Y || Z] \leq \I{X : Y \downarrow Z} \leq \operatorname{K_c}[X : Y || Z] \leq \min\{ \C{X : Y}, \C{X : Y | Z} \}

where the middle inequality is due to :cite:`renner2003bounds`. When :math:`Z` is independent of :math:`XY`, the secret key cost is the Wyner common information :math:`\C{X : Y}`.

``dit`` builds the second Markov chain into the parametrization, as it does for the Wyner common information: :math:`U` is a channel from :math:`Z`, :math:`V` a channel from :math:`XU`, and a copy :math:`Y'` a channel from :math:`UV`, subject to :math:`XY'U` being distributed as :math:`XYU`. As with all of these optimizations, the result is a local minimum, and so an upper bound on the secret key cost.

For ``intrinsic_2``, :math:`\I{X : Y \downarrow Z} = \C{X : Y | Z} = 1.5`, so forming it costs 1.5 bits of secret key, while only 1 bit can be extracted from it. For ``bound_information`` :cite:`pauwels2026bipartite`, no key can be extracted, but the intrinsic mutual information is positive, and so is the cost of forming it; ``dit`` finds roughly :math:`0.026` bits.

:py:func:`information_of_formation` is an alias for :py:func:`secret_key_cost`.

.. autofunction:: secret_key_cost
   :no-index:

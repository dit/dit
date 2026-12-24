.. factorization_walkthrough.rst
.. py:currentmodule:: dit.factorizations

***************************************
Walkthrough: Dyadic and Triadic, Hidden
***************************************

The dyadic and triadic distributions have the same entropy for every subset of
variables, so no Shannon measure can tell them apart
:cite:`james2017multivariate`. Their mechanisms are nevertheless different:

* **dyadic** flips three bits and gives each to a *pair* of variables, so every
  variable sees two of them;
* **triadic** flips two bits, *copies* one of them to all three variables, and
  splits the other as a *three-way parity* (each variable sees one bit of a
  triple whose sum is even).

This page hides those mechanisms, first behind an arbitrary relabeling of the
symbols and then behind two kinds of noise, and shows how
:mod:`dit.factorizations` recovers each mechanism and then its matroid. The
same steps are in ``examples/example_factorizations.py``. :doc:`factorizations`
describes each method in full.

.. ipython::

   In [1]: import numpy as np

   In [2]: from dit.example_dists import dyadic, triadic

   In [3]: from dit.factorizations import *

Hiding the structure
====================

Relabeling the symbols of each variable keeps every entropy but scrambles the
binary structure, so the tables no longer look like pairs of bits:

.. ipython::

   In [4]: def hide(dist, seed):
      ...:     rng = np.random.default_rng(seed)
      ...:     maps = [dict(zip(a, rng.permutation(list('abcdefgh'[:len(a)])))) for a in dist.alphabet]
      ...:     return dit.Distribution([''.join(m[s] for m, s in zip(maps, o)) for o in dist.outcomes], dist.pmf)
      ...:

   In [5]: hidden_dyadic, hidden_triadic = hide(dyadic, 0), hide(triadic, 1)

   In [6]: print(hidden_dyadic)

Recovering it
=============

:func:`subvariable_factorization` searches over every way to read each
four-symbol variable as smaller *micro-variables*, and keeps the finest split
into mutually independent *factors*. It is not told that the variables are
pairs of bits:

.. ipython::

   In [7]: f = subvariable_factorization(hidden_dyadic)

   In [8]: print(f)

   In [9]: f.encodings[0]

   In [10]: print(subvariable_factorization(hidden_triadic))

The tables are the two mechanisms. Dyadic is three *wires*, each a bit shared
by one pair of variables. Triadic is a *copy* factor (one bit seen identically
by all three variables) and a *parity* factor (three bits, any two of which are
independent and determine the third). The encoding of a variable says which
bits each symbol stands for; for instance ``'b'`` is micro-variable ``0.a`` = 1
together with ``0.b`` = 1. The search was exhaustive, so ``status`` is
``'certified finest'``, and the product of the factors rebuilds the table
exactly:

.. ipython::

   In [11]: f.status, f.exact, f.reconstruct().is_approx_equal(hidden_dyadic)

Noise from an independent source
================================

Suppose each variable also carries one bit of a noise source that is
independent of the mechanism, but correlated across the variables. Here the
noise is a noisy copy of one bit, and each variable's symbol now combines its
structured value with its noise bit, giving eight symbols per variable, again
relabeled at random:

.. ipython::

   In [12]: noise = dit.Distribution(['000', '111', '001', '010', '100'], [0.4, 0.3, 0.1, 0.1, 0.1])

   In [13]: def attach(dist, noise):
      ....:     pairs = [(''.join(str(2 * int(a) + int(b)) for a, b in zip(s, n)), p * q)
      ....:              for s, p in dist.zipped() for n, q in noise.zipped()]
      ....:     return dit.Distribution([o for o, _ in pairs], [p for _, p in pairs])
      ....:

   In [14]: noisy_dyadic, noisy_triadic = hide(attach(dyadic, noise), 0), hide(attach(triadic, noise), 1)

   In [15]: print(subvariable_factorization(noisy_dyadic))

   In [16]: print(subvariable_factorization(noisy_triadic))

The noise is split off as one more factor, typed ``generic`` because it is not
a wire, copy or parity, and carrying exactly the entropy of the noise source;
the mechanism is untouched. The factorizations are still exact. Eight-symbol
alphabets are too many to search exhaustively, so these were found by peeling
off common parts (see "Larger alphabets" in :doc:`factorizations`), and ``status`` is ``'best
found'``.

Noise mixed into the table
==========================

Noise that is mixed into the distribution itself, rather than carried by
separate coordinates, leaves no exact factorization at all. Here each table is
mixed with 5% of the uniform distribution:

.. ipython::

   In [17]: everything = dit.uniform([a + b + c for a in '0123' for b in '0123' for c in '0123'])

   In [18]: mixed_dyadic = hide(dit.mixture_distribution([dyadic, everything], [0.95, 0.05]), 0)

   In [19]: mixed_triadic = hide(dit.mixture_distribution([triadic, everything], [0.95, 0.05]), 1)

   In [20]: subvariable_factorization(mixed_dyadic).hypergraph()

The structure is still there, but approximately. :func:`factorization_pareto`
reports the smallest defect (the Kullback–Leibler divergence to the product of
the factors, in bits) for each number of factors:

.. ipython::

   In [21]: [(len(g.factors), round(g.defect, 3), g.hypergraph()) for g in factorization_pareto(mixed_dyadic)]

   In [22]: [(len(g.factors), round(g.defect, 3), g.hypergraph()) for g in factorization_pareto(mixed_triadic)]

Each front has a knee. Dyadic reaches three factors, the three pairwise wires,
for 0.124 bits, and triadic its two three-way factors for 0.077 bits; one more
factor costs either of them another 0.83 bits. A tolerance
does the same in one step, treating mutual information below ``tol`` as zero:

.. ipython::

   In [23]: subvariable_factorization(mixed_dyadic, tol=0.2).hypergraph()

   In [24]: subvariable_factorization(mixed_triadic, tol=0.2).hypergraph()

Matroids of the decomposed structure
====================================

The entropies of all subsets of variables form a polymatroid, and when every
variable is worth one unit of entropy, a matroid. On their variables, dyadic
and triadic give the same integer polymatroid, in which each variable is worth
two bits, so neither is a matroid:

.. ipython::

   In [25]: entropic_polymatroid(dyadic).integer_values() == entropic_polymatroid(triadic).integer_values()

   In [26]: entropic_matroid(dyadic, return_reason=True)

The decomposition fixes this. Its micro-variables are single bits, so the
entropies of their subsets form a matroid, and since the matroid of a product
of independent factors is the direct sum of the factors' matroids, the
components are the factors themselves.
:func:`matroid_representation` decomposes automatically and identifies the
result:

.. ipython::

   In [27]: rep = matroid_representation(hidden_dyadic)

   In [28]: rep.name, rep.level, rep.kind, rep.field

   In [29]: rep.matroid.circuits()

   In [30]: rep.labels, rep.generator

   In [31]: rep = matroid_representation(hidden_triadic)

   In [32]: rep.name, rep.kind

   In [33]: rep.matroid.circuits()

   In [34]: rep.labels, rep.generator

Read in matroid terms:

* each **wire** is :math:`U_{1,2}`: two micro-variables of rank one whose only
  circuit is the pair, because each copy determines the other;
* the **copy** factor is :math:`U_{1,3}`: any two of its three micro-variables
  form a circuit;
* the **parity** factor is :math:`U_{2,3}`: any two micro-variables are
  independent, and all three form a circuit.

So dyadic is :math:`U_{1,2} \oplus U_{1,2} \oplus U_{1,2}` and triadic is
:math:`U_{1,3} \oplus U_{2,3}`, two different matroids on six elements, where
the entropies of the variables were identical. Both are *linear* over
:math:`\mathbb{F}_2`: the generator's rows are the independent source bits,
its columns are the micro-variables, and each distribution is uniform on the
row space, that is, a binary linear code. Seen as subspaces of the source, the
three variables of triadic share a line, the copied bit, while those of dyadic
share nothing:

.. ipython::

   In [35]: subspace_arrangement(dyadic)[(0, 1, 2)], subspace_arrangement(triadic)[(0, 1, 2)]

The same matroids, through the noise
------------------------------------

With independent noise, the noise factor is not matroidal (its entropies are
not multiples of one unit), but the structure is what remains when it is
dropped from the micro-variable distribution:

.. ipython::

   In [36]: f = subvariable_factorization(noisy_triadic)

   In [37]: noise_factor = next(x for x in f.factors if x.type == 'generic')

   In [38]: structure = [m for m in f.micro_labels() if m not in noise_factor.labels]

   In [39]: matroid_representation(f.micro_distribution().marginal(structure)).name

With mixed noise, every factor is slightly noisy, but its support still stands
out: the outcomes of the mechanism are far more likely than the rest. Keeping
the outcomes of each factor that are more likely than half the uniform weight,
and identifying the matroid of each denoised factor, recovers the same
components:

.. ipython::

   In [40]: def denoise(factor):
      ....:     size = np.prod([len(a) for a in factor.dist.alphabet])
      ....:     return dit.uniform([o for o, p in factor.dist.zipped() if p > 0.5 / size])
      ....:

   In [41]: [matroid_representation(denoise(x), level='variables').name for x in subvariable_factorization(mixed_dyadic, tol=0.2).factors]

   In [42]: [matroid_representation(denoise(x), level='variables').name for x in subvariable_factorization(mixed_triadic, tol=0.2).factors]

Summary
=======

.. list-table::
   :header-rows: 1

   * -
     - dyadic
     - triadic
   * - every subset's entropy
     - same
     - same
   * - factors
     - three wires
     - copy and parity
   * - hypergraph
     - the three pairs
     - the triple, twice
   * - matroid of the micro-variables
     - :math:`U_{1,2} \oplus U_{1,2} \oplus U_{1,2}`
     - :math:`U_{1,3} \oplus U_{2,3}`
   * - shared subspace of all three variables
     - none
     - one bit
   * - recovered under relabeling
     - yes, certified finest
     - yes, certified finest
   * - recovered with independent noise
     - yes, plus a noise factor
     - yes, plus a noise factor
   * - recovered with 5% mixed noise
     - three factors at 0.124 bits
     - two factors at 0.077 bits

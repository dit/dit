.. visualization.rst
.. py:currentmodule:: dit.visualization

*************
Visualization
*************

Beyond the tabular and profile-based summaries of a distribution, ``dit`` can
render the structure of a multivariate distribution graphically.

.. py:currentmodule:: dit.visualization

Information UpSet Plots
=======================

Venn (or Euler) diagrams are the traditional way to depict the information
diagram of a joint distribution, but they become unreadable beyond three or four
variables. UpSet plots :cite:`Lex2014` are a scalable alternative for
visualizing intersections among many sets. The :class:`InformationUpsetPlot`
casts the atoms of a distribution's Shannon information diagram (its
:class:`~dit.profiles.information_partitions.ShannonPartition`) as an UpSet plot,
so an arbitrary number of variables can be visualized at once.

Each column of the plot is an atom of the information diagram, e.g.
:math:`\I{X_0 : X_1 \mid X_2}`. The dot matrix encodes membership: a filled dot
means the variable participates in the atom, while an empty dot means it is
conditioned upon. The bar chart above each column gives the atom's value; unlike
ordinary set cardinalities, information atoms may be **negative** (for example,
the co-information of ``xor`` is :math:`-1` bit), so bars are colored by sign.
The bars beside the matrix give each variable's marginal entropy
:math:`\H{X_i}`.

We reuse the four examples from :cite:`Allen2014`:

.. ipython::

   In [1]: import dit

   In [2]: from dit.visualization import InformationUpsetPlot

   In [3]: ex1 = dit.Distribution(['000', '001', '010', '011', '100', '101', '110', '111'], [1/8]*8)

   In [4]: ex2 = dit.Distribution(['000', '111'], [1/2]*2)

   In [5]: ex3 = dit.Distribution(['000', '001', '110', '111'], [1/4]*4)

   In [6]: ex4 = dit.Distribution(['000', '011', '101', '110'], [1/4]*4)

The independent distribution ``ex1`` has only three nonzero atoms, one per
variable:

.. ipython::

   @savefig upset_ex1.png width=8in
   In [7]: InformationUpsetPlot(ex1).draw();

The giant bit ``ex2`` concentrates all of its information in the single
three-way atom :math:`\I{X_0 : X_1 : X_2}`:

.. ipython::

   @savefig upset_ex2.png width=8in
   In [8]: InformationUpsetPlot(ex2).draw();

And ``ex4`` (the ``xor`` distribution) exhibits a negative co-information atom:

.. ipython::

   @savefig upset_ex4.png width=8in
   In [9]: InformationUpsetPlot(ex4).draw();

The plot can be tuned: ``sort_by`` (``"value"``, ``"magnitude"``, or
``"degree"``) controls the column order, ``min_degree`` hides low-order atoms,
and ``show_values`` toggles the bar annotations. Passing ``partition`` lets you
visualize a different information diagram, such as the strictly-positive
X-diagram (:class:`~dit.profiles.information_partitions.ExtropyPartition`).

.. autoclass:: InformationUpsetPlot
   :no-index:
   :members:

Hinton Diagrams
===============

MacKay :cite:`MacKay2003` draws a bivariate distribution :math:`p(x, y)` as a
black matrix with a row for each outcome of :math:`X` and a column for each
outcome of :math:`Y`. Each cell holds a white square whose *area* is
proportional to the probability of that pair of outcomes, and impossible pairs
leave their cell black. Matrices drawn this way are known as Hinton diagrams,
and :func:`hinton_diagram` draws a distribution in MacKay's style. In his
figures the largest square fills its cell; here it spans 0.9 of the cell, so
that equally probable neighbors stay apart.

As an example, we reproduce MacKay's figure of Bill and Fred's urn problem.
There are eleven urns :math:`u \in \{0, 1, \ldots, 10\}`, and urn :math:`u`
holds :math:`u` black balls and :math:`10 - u` white balls. Fred selects an urn
uniformly at random, then draws :math:`N = 10` balls from it with replacement,
:math:`n_B` of which are black:

.. ipython::

   In [10]: from math import comb

   In [11]: from dit.visualization import hinton_diagram

   In [12]: outcomes = [(u, n) for u in range(11) for n in range(11)]

   In [13]: pmf = [comb(10, n) * (u / 10)**n * (1 - u / 10)**(10 - n) / 11 for u, n in outcomes]

   In [14]: urn = dit.Distribution(outcomes, pmf, rv_names=['u', 'nB'])

   @savefig hinton_urn.png width=5in
   In [15]: hinton_diagram(urn);

A conditional distribution is drawn the same way. Conditioning on :math:`n_B`
normalizes each column, giving Bill's posterior distribution over the urns for
each number of black balls drawn. Passing ``rvs`` keeps :math:`u` on the rows:

.. ipython::

   @savefig hinton_urn_posterior.png width=5in
   In [16]: hinton_diagram(urn.condition_on('nB'), rvs=[['u'], ['nB']]);

For a distribution of more than two variables, ``rvs`` chooses the two groups of
variables to draw and marginalizes out the rest. Each row of ``xor``'s inputs
:math:`X_0 X_1` holds a single square, since its output :math:`X_2` is a
function of them:

.. ipython::

   @savefig hinton_xor.png width=5in
   In [17]: hinton_diagram(ex4, rvs=[[0, 1], [2]]);

.. autofunction:: hinton_diagram
   :no-index:

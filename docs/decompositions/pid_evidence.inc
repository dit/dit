.. _pid_evidence:

Evidence by measure
-------------------

The property table combines the published classification of :cite:`liardi2026landscape`,
the source-chain-rule results of :cite:`gutknecht2026partial`, and the independent
finite-distribution Lean formalization (``pid-lean``, revision ``36fb894``). For a
particular entry, ``PID_WB.claims()['CO']``, for example, gives the verdict, its caveat,
and any bibliography key. ``formal_revision`` and ``formal_scope`` identify entries
backed by a Lean scorecard. A refuted entry has a counterexample in that formalization;
it need not fail for every distribution. A blank evidence field is not a refutation.
The published Table 5 entries are kept separately in the registry. ``!`` marks a
corrected published entry, not merely a change of scope. Where no Lean verdict
supersedes a published entry, its marks can qualify the claim: ``†`` (two sources),
``§`` (full support), ``‡`` (pointwise parts separately), ``∥`` (global), or
``*`` (simulation evidence).

**Read the scope first.** For a *source list*, the result covers any nonempty list
of finite sources, subject to the property's arity (e.g. Blackwell is bivariate).
For *two sources*, singleton redundancy is mutual information by convention,
M0 compares the pair with its singletons and includes subset equality, TE adds a
copy of the target to one source, and LP means LP0. These results say nothing
about how a larger lattice is filled in. With a common source context :math:`C`,
the bivariate SCR compares the redundancy of :math:`(A,C)` and :math:`(B,C)`
with :math:`I(C;T)` plus the average of the conditional bivariate redundancies.
The *coordinate* proof for CI applies to a single nonempty collection of coordinates,
not to arbitrary overlap properties of that construction.

Continuity (CO) concerns the closed probability simplex on a fixed finite sample
space, including boundary distributions. Differentiability (DI) means two-sided
directional differentiability along all zero-sum directions at full **sample**
support. The observations need not fill their Cartesian alphabet, and this is
not the same as almost-everywhere differentiability. In particular, GK can be
discontinuous when the support changes yet differentiable on fixed support.
A negative closed-simplex CO verdict for projection redundancy does not refute
its published full-support continuity. The IG sparse-support counterexamples
likewise do not refute an interior result on the full observed Cartesian alphabet.

The proofs apply to exact scores, including unrestricted auxiliary optimizations,
not solver convergence, floating-point sign tests, or user-imposed cardinality limits.
``check`` evaluates a property on a distribution; the Hypothesis tests sample small
laws and regularity paths. Neither of these substitutes for a proof. For incomplete
PIDs, a missing lattice value remains undetermined unless the known equations or an
enabled inference rule identifies it. In particular, RA, MES, Do, IG and ``dep_b``
do not use the heuristic that presumes monotonicity *and* nonnegative atoms.

Source-list formulas
^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Class
     - What the finite evidence establishes
   * - :class:`PID_WB`
     - The eventwise minimum of specific informations is continuous and has
       nonnegative atoms at every arity. It fails copy identity even for independent
       sources, and its optimum can kink.
   * - :class:`PID_MMI`
     - The minimum of singleton MIs is monotone under target refinement and yields
       nonnegative atoms. It fails independent identity, additivity, and both chain
       rules; its minimum can kink.
   * - :class:`PID_GK`
     - The common deterministic function gives the lower bound with equality. The
       score is additive and satisfies the source chain rule. Changing the coupling
       at fixed source–target marginals can destroy the common function (failure of
       assumption ``*``); it does not satisfy local positivity.
   * - :class:`PID_PM`
     - Separate minima of pointwise specificity and ambiguity satisfy both chain
       rules. Their signed difference need not be positive or lattice monotone.
       The mean is continuous but need not be differentiable.
   * - :class:`PID_SX`
     - Union-of-events specificity and ambiguity give both chain rules and fixed-sample
       differentiability. The signed PID does not satisfy positivity or monotonicity.
       Results for the informative and misinformative parts alone are not signed-PID results.
   * - :class:`PID_Prec`, :class:`PID_Deg`
     - The same Blackwell intersection value. It satisfies assumption ``*``, the
       Blackwell property, additivity, and the common-function bound. It need not
       give nonnegative atoms or be continuous on the closed simplex.
   * - :class:`PID_LN`, :class:`PID_MC`
     - Less-noisy and more-capable intersections relax the degradation order. They
       are additive, depend only on source–target marginals, and preserve independent
       copy identity. They do not satisfy the Blackwell biconditional or guarantee
       nonnegative atoms.
   * - :class:`PID_GH`
     - Simultaneous Markov constraints give additivity and the source chain rule.
       Inserting a source that determines an existing one can add a nonredundant
       constraint, so subset equality, M0 and M1 fail.
   * - :class:`PID_CT`
     - Uses the last-link eligibility rule over ordered subcollections, falling back
       to all paths if none qualify. Eligibility can change under insertion,
       refinement, products or arbitrarily small probability perturbations, refuting
       SE, TE, TM, AD and CO. The verdicts are about this convention, not every
       interpretation of causal tensors.
   * - :class:`PID_RDR`
     - The reachable-region join yields nonnegative atoms and strong monotonicity
       at every arity. Eventwise binary garblings need not give a single forward
       garbling for the whole target; the Blackwell biconditional fails.
   * - :class:`PID_RAV`
     - The maximum over deterministic auxiliary partitions is continuous, can kink,
       and obeys the source chain rule and common-function lower bound. Third-source
       insertions refute SE, M0, TE and M1 for lists; the published two-source
       M0/TE/M1 results are not refuted.

Two-source formulas
^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Class
     - What the finite evidence establishes
   * - :class:`PID_BROJA`
     - Fixing the two source–target marginals yields nonnegative atoms, additivity,
       continuity and the Blackwell property. Target refinement and both chain rules
       can fail; the optimum can be nondifferentiable.
   * - :class:`PID_dep`, :class:`PID_dep_a`
     - For two sources the edge minimum reduces to the larger of the pairwise and
       conditional-independence reference co-informations. The result is nonnegative
       and continuous, but can fall below the common-function lower bound and is not
       additive. The multivariate variants take different sets of edges.
   * - :class:`PID_RA`
     - The maximum-entropy pairwise reference gives a signed score. It is strongly
       symmetric, additive, continuous, differentiable on full sample support, and
       obeys the source chain rule. It need not be nonnegative.
   * - :class:`PID_PR`
     - The positive part of RA repairs local positivity and preserves strong symmetry
       and continuity, but can introduce a kink and loses additivity and the source
       chain rule.
   * - :class:`PID_MES`, :class:`PID_Do`, :class:`PID_dep_b`
     - The same exact conditional-independence reference. The scores are nonnegative,
       additive and differentiable on full sample support, but synergy can be
       negative. For two sources ``dep_b`` satisfies the accounting identities;
       its larger-lattice extension can still be inconsistent.
   * - :class:`PID_HiFi`
     - The positive part of *observed* co-information, not of a maximum-entropy fit.
       It is the lowest redundancy compatible with nonnegative bivariate atoms and
       is strongly symmetric, but can kink and fail the common-function bound.
   * - :class:`PID_CCS`
     - Uses an exact same-sign gate after fitting the pairwise reference. Deterministic
       source insertion can change the gate even if the co-information terms cancel.
       It obeys independent, but not correlated, copy identity; a fixed-support
       perturbation can make it jump. The higher-arity implementation has no Lean card.
   * - :class:`PID_RR`
     - The rescaled redundancy has nonnegative atoms and independent copy identity.
       Correlated copy identity and the common-function bound fail (the latter on
       ``'rdn xor'``).
   * - :class:`PID_IG`
     - The exact common-support, log-affine infimum can give negative redundancy even
       on W. Refining a constant target to W refutes the empirical TM flag; an escaping
       weight can cause a jump on fixed sparse support. The numerical search uses a
       finite cutoff where the formula allows unbounded weights.
   * - :class:`PID_Proj`
     - Posterior KL projection has nonnegative atoms. A convex hull of posteriors
       need not furnish a forward garbling; expanding a hull at the boundary refutes
       closed-simplex CO. Crossed independent channels refute additivity.
   * - :class:`PID_Delta`
     - Weighted output KL deficiency yields nonnegative atoms and the Blackwell
       property. It is continuous but not additive. It is not the Gaussian
       :math:`I_\delta` column in Table 5.
   * - :class:`PID_DeltaLambda`
     - With default ``lam=1`` it is continuous, Blackwell-consistent and locally
       nonnegative, but fails copy identity, target monotonicity and additivity.
       Do not read these verdicts as claims for all penalty weights.
   * - :class:`PID_IPID`
     - The target-auxiliary formula has nonnegative atoms and continuous redundancy.
       Less-noisy dominance need not be Blackwell degradation; crossed noisy and
       erasure channels refute additivity.
   * - :class:`PID_SKAR_owa_UI`
     - The source-sender lift is continuous, has nonnegative atoms and obeys target
       monotonicity, but fails both chain rules and additivity (crossed erasures).
   * - :class:`PID_SKAR_owb_UI`
     - The target-sender lift is continuous and has nonnegative atoms; it satisfies
       assumption ``*`` but fails target monotonicity, Blackwell and additivity. For both
       one-way UI lifts, exact rates already obey the cap, so clipping does not change
       the exact score.

Coordinate, directed and bounded constructions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* :class:`PID_CI` uses a coordinate partition for union information. The Lean
  result is singleton normalization (SR); other claims in the registry have
  separate evidence. It is not a theorem of multivariate nonnegativity.
  ``dit`` refutes additivity and differentiability without a published
  source. The union information is the smaller of the information the sources
  together have about the target and its value under the conditionally
  independent coupling, each additive. The smaller one can
  differ between the factors of a product, and the two cross where the sources are
  independent given the target, which kinks the redundancy. The redundancy is
  continuous: each conditionally independent coupling is continuous in the
  distribution, and, as in the corrected definition (arXiv:2403.16575v3), no
  source is removed for being a function of another.
* :class:`PID_SKAR_nw`, :class:`PID_SKAR_owa`, :class:`PID_SKAR_owb` and
  :class:`PID_SKAR_tw` expose directed rate premeasures as unique informations.
  Directed rates need not agree on a single redundancy. They do not inherit
  the scorecards of the one-way UI constructions.
* :class:`PID_SKAR_tw_UI` instead uses intervals from bounds on the two-way rates.
  It clips to the feasible atom interval; the redundancy can be undetermined
  when the bounds do not identify it. The finite Lean interval result does not
  identify the operational rate or certify numerical tightness of the bounds.
  Where the bounds pin the rates, ``dit`` refutes target monotonicity, strong
  symmetry, additivity, differentiability and the source chain rule on a *pair
  erasure*: fair bits :math:`A, B` equal with probability 3/4, and :math:`E = (A, B)`
  erased with probability 1/5. By merging its erasures with some of its
  observations, :math:`E` makes :math:`A` and :math:`B` independent, so their
  intrinsic information, and with it their two-way rate against :math:`E`, is 0
  :cite:`maurer1997intrinsic`. :math:`E` and :math:`B` reach :math:`I(E : B | A)`
  with a one-way protocol in which :math:`E` announces its erasures
  :cite:`ahlswede1993common`. So the two terms of the UI construction differ.
  Products, a context known to the sources, and telling :math:`B` where :math:`E`
  is erased combine the terms differently. A mixture of the erasure and its
  exchange kinks the redundancy on their fixed sparse support. No published
  source covers these constructions. Independent bits and the target :math:`(X_0 \oplus X_1, X_0)`
  refute the target chain rule without any rate, as the redundancy is at most
  :math:`I(X_0 : X_1)`. Continuity is left open: it would follow from the
  continuity of the two-way rate itself.

Weakenings of identity
^^^^^^^^^^^^^^^^^^^^^^

Monotone identity (MID) and the disjunction bound (DB) have their own Lean cards
(revision ``597a2bd``, ``validation/copy-axioms.md``), kept apart from the published
properties. Identity implies both, so every measure with an identity proof satisfies
both. A positive redundancy for independent sources refutes MID for WB, MMI, PM, SX,
RDR, IG and DeltaLambda. Independent fair bits refute DB for WB, MMI, PM and RDR. SX
attains the bound on every copy, and the cards also prove DB for GK, GH and CCS.
``dit`` determines the rest without a published source or a Lean proof. For a copy
target, GK, GH, Prec, Deg, LN and MC give the Gács–Körner common information of the
sources, which satisfies both. On a copy, CCS is an f-divergence between the joint
distribution of the sources and the product of their marginals, so it satisfies MID.
RR fails both, and IG and DeltaLambda fail DB.

To trace the Lean proofs and independent ``dit`` fixtures at the recorded revision,
start with ``validation/roadmap.md`` in the formalization. Its bundled
``validation/Check*.lean`` files audit the scorecards and the theorems they use.

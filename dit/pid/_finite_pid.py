"""Verdicts of the exact finite PID formalization, not of numerical solvers.

Snapshot: pid-lean 36fb894, and 597a2bd for the copy cards. The names below map
to dit implementations of these formulas. In the registry we attach the scope
before presenting the verdict as evidence about a measure. No Lean installation
is needed at runtime.
"""

REVISION = "36fb894ff11dd9f72b255a40b4b6fffa598cae49"
KEYS = (
    "SR",
    "S0",
    "M0",
    "GP",
    "LP0",
    "LP1",
    "LP",
    "IID",
    "ID",
    "TM",
    "TC",
    "SE",
    "LB",
    "TE",
    "M1",
    "S1",
    "*",
    "BP",
    "AD",
    "CO",
    "DI",
    "EI",
    "SCR",
)

# Two-source formulas only, even when the dit class can populate a larger lattice.
BIVARIATE = {
    "BROJA",
    "dep",
    "dep_a",
    "dep_b",
    "RA",
    "PR",
    "MES",
    "Do",
    "CCS",
    "HiFi",
    "Delta",
    "Proj",
    "DeltaLambda",
    "RR",
    "IG",
    "IPID",
    "SKAR_owa_UI",
    "SKAR_owb_UI",
}

# A dash is outside the scope of the Lean scorecard, not a refutation.
CARDS = {
    "WB": "TTTTTTTFFFFTTTTFTFFTFTF",
    "MMI": "TTTTTTTFFTFTTTTFTFFTFTF",
    "GK": "TTTTFFFTFTFTTFFFFFTFTTT",
    "PM": "TTFFFFFFFFTTFFFFFFFTFTT",
    "SX": "TTFFFFFFFFTTFFFFFFFTTTT",
    "Prec": "TTTTFFFTFFFTTTTFTTTFFTF",
    "LN": "TTTTFFFTFFFTTTTFTFTFFTF",
    "MC": "TTTTFFFTFFFTTTTFTFTFFTF",
    "GH": "TTFTFFFTFFFFTTFFFFTFFTT",
    "CT": "TTFTFFFTTFFFTFFFFFFFFTF",
    "RDR": "TTTTTTTFFFFTTTTFTFFTFTF",
    "RAV": "TTFTTFFTTFFFTFFFFFFTFTT",
    "BROJA": "TTTTT-TTTFFTTTTFTTTTFTF",
    "dep": "TTTTT-TTTFFTFTTFFFFTFTF",
    "RA": "TTTFF-FTTFFTFTTTFFTTTTT",
    "PR": "TTTTT-TTTFFTFTTTFFFTFTF",
    "MES": "TTFTF-FTTFFFFTFFTFTTTTF",
    "CCS": "TTFFF-FTFFFFFFFFFFFFFTF",
    "HiFi": "TTTTT-TTTFFTFTTTFFFTFTF",
    "Delta": "TTTTT-TTTFFTTTTFTTFTFTF",
    "Proj": "TTTTT-TTTFFTTTTFTFFFFTF",
    "DeltaLambda": "TTTTT-TFFFFTTTTFTTFTFTF",
    "RR": "TTTTT-TTFFFTFTTFFFFTFTF",
    "IG": "TTTFF-FFFFFTFTTFFFFFFTF",
    "IPID": "TTTTT-TTTFFTTTTFTFFTFTF",
    "SKAR_owa_UI": "TTTTT-TTTTFTTTTFFFFTFTF",
    "SKAR_owb_UI": "TTTTT-TTTFFTTTTFTFFTFTF",
}

ALIASES = {"Deg": "Prec", "Do": "MES", "dep_a": "dep", "dep_b": "MES"}

# Opposite published flags that do not assert exactly the same proposition.
SCOPE_DIFFERENCES = {
    ("RAV", "M0"),
    ("RAV", "TE"),
    ("RAV", "M1"),
    ("Proj", "CO"),
    ("IG", "CO"),
    ("IG", "DI"),
    ("GK", "DI"),
    ("MES", "DI"),
}

CAVEATS = {
    ("CT", "M0"): "'max min': the last-link rule admits a zero-information path after inserting a superset",
    ("CT", "SE"): "'max min': inserting a source that determines an existing source changes the minimum",
    ("CT", "TE"): "'prob. 1': a copy of the target admits a weaker path",
    ("CT", "TM"): "refining a copy target with an extra bit changes path eligibility and halves the score",
    ("CT", "CO"): "supported path eligibility can change under an arbitrarily small perturbation",
    ("CT", "DI"): "a support-preserving path-eligibility jump refutes directional differentiability",
    ("CT", "AD"): "a weaker path excluded in both factors becomes eligible on the crossed product",
    ("GH", "M0"): "inserting a source that determines an existing one adds a nonredundant Markov constraint",
    ("GH", "SE"): "'max min': a grouped source that contains an existing one changes the optimum",
    ("CCS", "SE"): "a redundant source can change the sign gate even when it leaves co-information unchanged",
    ("CCS", "CO"): "the sign gate jumps even along a fixed-support perturbation",
    ("RAV", "CO"): "a maximum of finitely many continuous partition scores; attainment can switch partitions",
    ("RAV", "DI"): "the optimum is a positive-part kink at an interior bias on a six-atom sample space",
    ("RAV", "M0"): "fails after inserting a third source; the two-source theorem (Prop. 35) still holds",
    ("RAV", "TE"): "fails after appending the target to two sources; singleton-to-pair equality (Prop. 37) holds",
    ("RAV", "M1"): "fails in the list law; the bivariate version still holds",
    ("RAV", "LB"): "using a common deterministic function as the auxiliary proves the bound for all arities",
    ("RDR", "TE"): "a source determining the target gives the perfect ROC point; all inserted terms cancel",
    ("RDR", "M1"): "all arities for the reachable-region join and inclusion-exclusion formula",
    ("RDR", "BP"): "a garbling for each binary target event need not give one garbling for the whole target",
    ("IG", "TM"): "refining a constant target to W gives negative redundancy (common-support formula)",
    ("IG", "CO"): "the unbounded-weight common-support extension jumps on a fixed sparse support",
    ("IG", "DI"): "fails on fixed sparse observation support; not a claim about the full Cartesian interior",
    ("Proj", "CO"): "closed-simplex discontinuity from an expanding posterior hull; full-support CO is not refuted",
    ("Proj", "BP"): "posterior hull membership does not imply a single forward Blackwell garbling",
    ("GK", "DI"): "on fixed sample support the common-function partition is locally constant",
    ("MES", "DI"): "the conditional-independence reference is smooth on fixed sample support",
    ("IPID", "BP"): "less-noisy dominance can give zero unique information without Blackwell degradation",
    ("IPID", "AD"): "strict superadditivity on crossed BSC(1/4) and BEC(7/8) channels",
    ("SKAR_owb_UI", "BP"): "less-noisy dominance can give zero unique information without Blackwell degradation",
    ("SKAR_owb_UI", "AD"): "strict superadditivity on crossed BSC(1/4) and BEC(7/8) channels",
    ("SKAR_owa_UI", "AD"): "crossed independent erasures give 3/4 bit rather than the sum of 1/2 bit",
    ("RA", "S1"): "permuting the variables preserves the pairwise fit up to permutation and its co-information",
    ("RA", "SCR"): "with common context on both sources, max-entropy reference laws restrict and glue by slice",
}

# Monotone identity (MID) and the disjunction bound (DB), two weakenings of identity
# without a published source. A question mark is pending: neither proved nor refuted.
COPY_REVISION = "597a2bd3c3658538f86abfcddc987c1acfbcc911"
COPY_KEYS = ("MID", "DB")
COPY_CARDS = {
    "WB": "FF",
    "MMI": "FF",
    "GK": "?T",
    "PM": "FF",
    "SX": "FT",
    "Prec": "??",
    "LN": "??",
    "MC": "??",
    "GH": "?T",
    "CT": "TT",
    "RDR": "FF",
    "RAV": "TT",
    "BROJA": "TT",
    "dep": "TT",
    "RA": "TT",
    "PR": "TT",
    "MES": "TT",
    "CCS": "?T",
    "HiFi": "TT",
    "Delta": "TT",
    "Proj": "TT",
    "DeltaLambda": "F?",
    "RR": "??",
    "IG": "F?",
    "IPID": "TT",
    "SKAR_owa_UI": "TT",
    "SKAR_owb_UI": "TT",
}

COPY_CAVEATS = {
    ("WB", "MID"): "two constants share nothing about their copy, but independent fair bits share 1 bit",
    ("MMI", "MID"): "two constants share nothing about their copy, but independent fair bits share 1 bit",
    ("PM", "MID"): "two constants share nothing about their copy, but independent fair bits share 1 bit",
    ("RDR", "MID"): "two constants share nothing about their copy, but independent fair bits share 1 bit",
    ("SX", "MID"): "two constants share nothing about their copy, but independent fair bits share log2(4/3) bit",
    ("DeltaLambda", "MID"): "two constants share nothing about their copy, but independent fair bits share 0.402 bit",
    ("IG", "MID"): "two constants share nothing about their copy, but independent bits with bias 1/4 share at least"
    " 81/25088 nat",
    ("WB", "DB"): "independent fair bits share 1 bit about their copy, more than the bound log2(4/3)",
    ("MMI", "DB"): "independent fair bits share 1 bit about their copy, more than the bound log2(4/3)",
    ("PM", "DB"): "independent fair bits share 1 bit about their copy, more than the bound log2(4/3)",
    ("RDR", "DB"): "independent fair bits share 1 bit about their copy, more than the bound log2(4/3)",
    ("SX", "DB"): "on a copy the redundancy is the bound itself",
    ("GK", "DB"): "the Gács-Körner meet W of the sources has I(W : T) <= H(W) <= I(X0 : X1)",
    ("GH", "DB"): "an auxiliary Q with T - X0 - Q and T - X1 - Q has I(Q : T) <= I(Q : X0) <= I(X0 : X1)",
    ("CCS", "DB"): "the sign gate passes either i(x0 : x1) <= -log P(X0 = x0 or X1 = x1), or 0",
}

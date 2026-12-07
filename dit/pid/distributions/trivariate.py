"""
Example trivariate distributions. The last index is designed to be the output.
"""

from itertools import permutations, product

from ...distconst import uniform
from ...example_dists import jeff

__all__ = (
    "anddup",
    "cat",
    "copy_partner",
    "dblxor",
    "giant_xor",
    "jeff_3",
    "max_min",
    "null",
    "perm",
    "rdn",
    "shared_xor",
    "sum_",
    "syn",
    "uni",
    "xor_cat",
    "xor_giant",
    "xor_shared",
)


# independent bits
uni = uniform("".join(_) for _ in product("01", repeat=4))

# correlated inputs, independent of output
null = uniform(["0000", "0001", "1110", "1111"])

# targets {0}{1}{2}
rdn = uniform(["0000", "1111"])

# targets {012}, all events have even parity
syn = uniform(["0000", "0011", "0101", "0110", "1001", "1010", "1100", "1111"])

# output is concatenated inputs
cat = uniform(["0000", "0011", "0102", "0113", "1004", "1015", "1106", "1117"])

# output is the sum of the inputs
sum_ = uniform(["0000", "0011", "0101", "0112", "1001", "1012", "1102", "1113"])

# problematic for everyone
xor_cat = uniform(["0000", "0111", "1012", "1103"])

# targets {01}{12}
shared_xor = uniform(["0000", "0110", "0211", "0301", "1011", "1101", "1200", "1310"])

# targets {0}{12}
xor_shared = uniform(["0000", "1011", "2101", "3110"])

# targets {01}{02}{12}
giant_xor = uniform(
    [
        "0000",
        "0120",
        "0231",
        "0311",
        "1031",
        "1111",
        "1200",
        "1320",
        "2010",
        "2130",
        "2221",
        "2301",
        "3021",
        "3101",
        "3210",
        "3330",
    ]
)

xor_giant = uniform(["0000", "0211", "1021", "1230", "2101", "2310", "3120", "3331"])

# difficult to interpret
jeff_3 = jeff(3)

# anddup, from griffith
anddup = uniform(["0000", "0100", "1010", "1111"])

dblxor = uniform(["0000", "0011", "0103", "0112", "1002", "1013", "1101", "1110"])

# the context S2 = C decides which of S0 = max(C, T), S1 = min(C, T) copies the
# target; the source chain rule and local positivity disagree here (gutknecht2026partial)
max_min = uniform(["0000", "1001", "1010", "1111"])

# a copy and a partner: X0 = (a, b), X1 = a, X2 = c, Y = (a, b xor c) for independent bits.
# Redundancy with the copy and synergy with the partner cancel against (X1, X2), so every
# nonnegative PID has a bit of overlap there (vansanten2026between, Example 1)
copy_partner = uniform(f"{2 * a + b}{a}{c}{2 * a + (b ^ c)}" for a, b, c in product((0, 1), repeat=3))

# the inputs and output all differ: uniform over the permutations of 0123. as in the bivariate
# case, every input reaches the output through the same channel: mmi and broja find no unique
# information, while the maximal unique decomposition gives each input all of its log2(4/3) bits.
# no published source is known.
perm = uniform("".join(p) for p in permutations("0123"))

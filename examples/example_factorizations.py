"""
Recover the hidden structure of the dyadic and triadic distributions.

Dyadic and triadic have identical Shannon information diagrams, but different
mechanisms: dyadic is three bits, each shared by a pair of variables, and
triadic is a bit copied to all three variables plus a bit of three-way parity.
This script hides those mechanisms by relabeling every variable's symbols, then
adds two kinds of noise, and shows that :mod:`dit.factorizations` still
recovers each mechanism and its matroid.

Run with ``python examples/example_factorizations.py``.
"""

import numpy as np

import dit
from dit.example_dists import dyadic, triadic
from dit.factorizations import (
    entropic_matroid,
    entropic_polymatroid,
    factorization_pareto,
    matroid_representation,
    subspace_arrangement,
    subvariable_factorization,
)
from dit.shannon import entropy

SYMBOLS = "abcdefghijklmnop"


def hide(dist, seed):
    """
    Relabel the symbols of each variable at random.
    """
    rng = np.random.default_rng(seed)
    maps = [
        dict(zip(alphabet, rng.permutation(list(SYMBOLS[: len(alphabet)])), strict=True)) for alphabet in dist.alphabet
    ]
    outcomes = ["".join(m[s] for m, s in zip(maps, o, strict=True)) for o in dist.outcomes]
    return dit.Distribution(outcomes, dist.pmf)


def attach(structure, noise):
    """
    Pair each variable's symbol with its bit of an independent noise source.
    """
    outcomes, pmf = [], []
    for s, p in structure.zipped():
        for n, q in noise.zipped():
            outcomes.append("".join(str(2 * int(a) + int(b)) for a, b in zip(s, n, strict=True)))
            pmf.append(p * q)
    return dit.Distribution(outcomes, pmf)


def denoise(factor):
    """
    Keep the outcomes of a factor that are more likely than half the uniform weight.
    """
    size = np.prod([len(a) for a in factor.dist.alphabet])
    return dit.uniform([o for o, p in factor.dist.zipped() if p > 0.5 / size])


def section(title):
    print()
    print(title)
    print("=" * len(title))


def main():
    pairs = [("dyadic", dyadic), ("triadic", triadic)]

    section("1. The structure, hidden by relabeling")
    for seed, (name, dist) in enumerate(pairs):
        hidden = hide(dist, seed)
        f = subvariable_factorization(hidden)
        print(f"\n{name}: {sorted(''.join(o) for o in hidden.outcomes)}")
        print(f)
        print("encoding of X0:", f.encodings[0])
        print("status:", f.status, "| reconstructs:", f.reconstruct().is_approx_equal(hidden))

    section("2. Noise from an independent source")
    noise = dit.Distribution(["000", "111", "001", "010", "100"], [0.4, 0.3, 0.1, 0.1, 0.1])
    print(f"noise: a noisy copy of one bit, H = {entropy(noise):.3f} bits")
    for seed, (name, dist) in enumerate(pairs):
        hidden = hide(attach(dist, noise), seed)
        f = subvariable_factorization(hidden)
        print(f"\n{name} with noise: {len(hidden.outcomes)} outcomes over 8 symbols per variable")
        print(f)

    section("3. Noise mixed into the table")
    everything = dit.uniform([a + b + c for a in "0123" for b in "0123" for c in "0123"])
    for seed, (name, dist) in enumerate(pairs):
        noisy = hide(dit.mixture_distribution([dist, everything], [0.95, 0.05]), seed)
        print(f"\n{name} mixed with 5% uniform noise")
        print("exact factorization:", subvariable_factorization(noisy).hypergraph())
        for g in factorization_pareto(noisy):
            print(f"  {len(g.factors)} factors, defect {g.defect:.3f} bits: {g.hypergraph()}")
        print("with tol=0.2:", subvariable_factorization(noisy, tol=0.2).hypergraph())

    section("4. Matroids of the decomposed structure")
    for name, dist in pairs:
        poly = entropic_polymatroid(dist)
        _, reason = entropic_matroid(dist, return_reason=True)
        print(f"\n{name} on its variables: H in bits = {poly.integer_values()}; {reason}")
        rep = matroid_representation(dist)
        print(f"{name} on its micro-variables: {rep.name}, {rep.kind} over GF({rep.field})")
        print("  components:", [sorted(c) for c in rep.matroid.components()])
        print("  circuits:  ", [sorted(c) for c in rep.matroid.circuits()])
        print("  columns:   ", rep.labels)
        print("  generator over GF(2):")
        print(rep.generator)
        print("  intersection of the three variables' subspaces:", subspace_arrangement(dist)[(0, 1, 2)])

    section("5. The same matroids, recovered through the noise")
    for seed, (name, dist) in enumerate(pairs):
        f = subvariable_factorization(hide(attach(dist, noise), seed))
        noise_factor = next(x for x in f.factors if x.type == "generic")
        structure = [label for label in f.micro_labels() if label not in noise_factor.labels]
        clean = f.micro_distribution().marginal(structure)
        print(f"{name}, independent noise dropped: {matroid_representation(clean).name}")

        noisy = hide(dit.mixture_distribution([dist, everything], [0.95, 0.05]), seed)
        g = subvariable_factorization(noisy, tol=0.2)
        names = [matroid_representation(denoise(x), level="variables").name for x in g.factors]
        print(f"{name}, mixed noise, each factor denoised: {' + '.join(names)}")


if __name__ == "__main__":
    main()

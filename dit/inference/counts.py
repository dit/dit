"""
Counts and distributions of the words in sequences of samples.
"""

import contextlib

import numpy as np

from ._symbols import dense_codes, standardize_trials, word_codes, word_counts

__all__ = (
    "distribution_from_data",
    "get_counts",
)


def _observed_words(trials, L, M):
    """
    The distinct overlapping length-`L` words of standardized `trials`, as tuples
    of codes, and how often each occurs.
    """
    ids = word_codes(trials, L, M)
    codes, _ = dense_codes(ids)
    counts = np.bincount(codes)
    first = np.full(len(counts), len(codes))
    np.minimum.at(first, codes, np.arange(len(codes)))
    # window g of the concatenation is window g - offsets[t] of the trial t that owns it
    offsets = np.cumsum([0] + [max(len(t) - L + 1, 0) for t in trials])
    owners = np.searchsorted(offsets, first, side="right") - 1
    starts = first - offsets[owners]
    words = [tuple(trials[t][s : s + L].tolist()) for t, s in zip(owners, starts, strict=True)]
    return words, counts


def _distribution_from_word_counts(word_counts, alphabet, L, trim, base):
    """
    Build the plug-in distribution over length-`L` words from their counts.

    With ``trim=True`` only observed words are materialized, rather than all
    ``len(alphabet) ** L`` of them.
    """
    from itertools import product

    from dit.distribution import Distribution
    from dit.params import ditParams

    from .. import modify_outcomes
    from ..exceptions import ditException

    if base is None:
        base = ditParams["base"]

    all_words = sorted(word_counts) if trim else list(product(alphabet, repeat=L))
    counts_arr = np.array([word_counts.get(w, 0) for w in all_words], dtype=float)
    total = counts_arr.sum()
    pmf = counts_arr / total if total > 0 else np.zeros_like(counts_arr)

    # Flatten nested-tuple words: ((0,), (1,)) -> (0, 1)
    def _flatten_word(w):
        flat = []
        for elem in w:
            if isinstance(elem, tuple) and len(elem) != 1:
                flat.extend(elem)
            else:
                flat.append(elem[0] if isinstance(elem, tuple) else elem)
        return tuple(flat)

    words = [_flatten_word(w) for w in all_words]

    # Always build in linear space so zero probabilities are stored as 0.
    # set_base will then correctly convert 0 -> -inf for log bases.
    dist = Distribution(words, pmf, trim=trim, base="linear")

    if L == 1:
        with contextlib.suppress(ditException):
            # Only unwrap 1-tuples (e.g. (0,) -> 0), not multi-variable outcomes (e.g. (0,1,0))
            dist = modify_outcomes(dist, lambda o: o[0] if isinstance(o, tuple) and len(o) == 1 else o)

    # Call set_base after modify_outcomes: modify_outcomes creates a new Distribution
    # with base from the original; if we converted to log first, it would use np.zeros
    # for unfilled positions, giving 0 instead of -inf in log space (which becomes p=1).
    dist.set_base(base)

    return dist


def distribution_from_data(d, L, trim=True, base=None):
    """
    Returns a distribution over words of length `L` from `d`.

    The returned distribution is the naive estimate of the distribution,
    which assigns probabilities equal to the number of times a particular
    word appeared in the data divided by the total number of times a word
    could have appeared in the data.

    Roughly, it corresponds to the stationary distribution of a maximum
    likelihood estimate of the transition matrix of an (L-1)th order Markov
    chain.

    Parameters
    ----------
    d : list or Trials
        A list of symbols to be converted into a distribution, or independent
        :class:`~dit.inference.Trials`, whose word counts are pooled without
        any word spanning two trials.
    L : integer
        The length of the words for the distribution.
    trim : bool
        If true, then words with zero probability are trimmed from the
        distribution.
    base : int or string
        The desired base of the returned distribution. If `None`, then the
        value of `dit.ditParams['base']` is used.

    Notes
    -----
    With ``trim=True`` only the observed words are built, rather than all
    ``len(alphabet) ** L`` of them. A :class:`~dit.Distribution` still indexes
    its outcomes densely by each variable's alphabet, so for large alphabets
    and word lengths use the count-level estimators
    (:func:`~dit.inference.block_entropy`,
    :func:`~dit.inference.conditional_entropy_rate`), which never build a
    distribution.
    """
    trials, alphabet = standardize_trials(d)
    words, counts = _observed_words(trials, L, len(alphabet))
    word_counts = {tuple(alphabet[c] for c in w): n for w, n in zip(words, counts.tolist(), strict=True)}
    return _distribution_from_word_counts(word_counts, tuple(alphabet), L, trim, base)


def get_counts(data, length):
    """
    Count the occurrences of all words of `length` in `data`.

    Parameters
    ----------
    data : iterable or Trials
        The sequence of samples, or independent :class:`~dit.inference.Trials`
        (words never span two trials).
    length : int
        The length to group samples into.

    Returns
    -------
    counts : np.array
        The count of each observed word, in lexicographic order of the words.
    """
    trials, alphabet = standardize_trials(data)
    return word_counts(trials, length, len(alphabet))

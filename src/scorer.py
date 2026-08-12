"""Stage 1 — local FM3S + Hungarian scorer matching the official algorithm.

FM3S is a WordNet-based semantic similarity metric. We
implement an FM3S-style score over short text fields:
  - tokenize each field
  - for every token in A, take its best WordNet path-similarity to any token in B
  - average over both directions (symmetric)
  - identical strings short-circuit to 1.0
"""
from __future__ import annotations
import re
from functools import lru_cache
import numpy as np
from scipy.optimize import linear_sum_assignment

try:
    from nltk.corpus import wordnet as wn
    _ = wn.synsets("test")  # trigger LookupError if missing
except LookupError:
    import nltk
    nltk.download("wordnet", quiet=True)
    from nltk.corpus import wordnet as wn

_TOK = re.compile(r"[A-Za-z][A-Za-z\-]+")
_STOP = {"a", "an", "the", "of", "to", "in", "on", "for", "with", "and", "or", "is", "are", "be", "by", "at", "as"}


def _tokens(s: str) -> list[str]:
    return [t.lower() for t in _TOK.findall(s or "") if t.lower() not in _STOP]


@lru_cache(maxsize=200_000)
def _word_sim(a: str, b: str) -> float:
    if a == b:
        return 1.0
    sa, sb = wn.synsets(a), wn.synsets(b)
    if not sa or not sb:
        return 0.0
    best = 0.0
    for x in sa[:6]:
        for y in sb[:6]:
            try:
                v = x.path_similarity(y) or 0.0
            except Exception:
                v = 0.0
            if v > best:
                best = v
    return best


@lru_cache(maxsize=100_000)
def fm3s_field(a: str, b: str) -> float:
    """FM3S-style symmetric token-level similarity for two short strings."""
    if a == b:
        return 1.0
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return 0.0
    def directional(xs, ys):
        return sum(max(_word_sim(x, y) for y in ys) for x in xs) / len(xs)
    return 0.5 * (directional(ta, tb) + directional(tb, ta))


def triple_sim(t1: tuple[str, str, str], t2: tuple[str, str, str]) -> float:
    return sum(fm3s_field(t1[k], t2[k]) for k in range(3)) / 3.0


def row_score(gold: list[tuple[str, str, str]], pred: list[tuple[str, str, str]]) -> float:
    if not gold and not pred:
        return 1.0
    if not gold or not pred:
        return 0.0
    n, m = len(gold), len(pred)
    sim = np.zeros((n, m))
    for i, g in enumerate(gold):
        for j, p in enumerate(pred):
            sim[i, j] = triple_sim(g, p)
    cost = -sim
    ri, ci = linear_sum_assignment(cost)
    matched = [sim[i, j] for i, j in zip(ri, ci)]
    # pad with zeros for unmatched on the larger side
    pad = max(n, m) - len(matched)
    matched.extend([0.0] * pad)
    return float(np.mean(matched))


def corpus_score(golds: list[list[tuple]], preds: list[list[tuple]]) -> float:
    assert len(golds) == len(preds)
    return float(np.mean([row_score(g, p) for g, p in zip(golds, preds)]))


if __name__ == "__main__":
    g = [("Study", "has inclusion criteria", "Inclusion Criteria"),
         ("Inclusion Criteria", "includes criterion", "Inclusion Criterion 1")]
    print("self:", row_score(g, g))
    print("empty:", row_score(g, []))
    print("partial:", row_score(g, [g[0]]))

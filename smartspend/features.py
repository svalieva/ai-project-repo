"""Text -> tokens -> vectors. Bag of words and TF-IDF written with NumPy only."""
from collections import Counter

import numpy as np

from .text import clean


# Words that only describe the amount of money, not what it was spent on
AMOUNT_WORDS = {"k", "к", "sum", "сум", "so'm", "som", "ming", "тыс", "тысяч",
                "uzs", "сумов", "mln", "млн"}


def tokenize(text, units="words", drop_digits=False, ngram_range=(2, 4),
             drop_amounts=False):
    """Turn raw text into feature tokens.

    units="words": the words from clean().
    units="chars": character n-grams of each word, e.g. "<taksi>" -> "<t", "ta", ...
                   They survive typos and Uzbek/Russian word endings.
    units="both":  words + character n-grams.
    drop_digits:   remove tokens with digits ("15000", "84к").
    drop_amounts:  also remove money words ("k", "сум", "ming") left after the number.
    """
    words = clean(text)
    if drop_digits:
        words = [w for w in words if not any(ch.isdigit() for ch in w)]
    if drop_amounts:
        words = [w for w in words if w not in AMOUNT_WORDS]
    out = []
    if units in ("words", "both"):
        out.extend(words)
    if units in ("chars", "both"):
        lo, hi = ngram_range
        for w in words:
            w = f"<{w}>"
            for n in range(lo, hi + 1):
                out.extend("#" + w[i:i + n] for i in range(len(w) - n + 1))
    return out


class Vectorizer:
    """Vocabulary + count / TF-IDF matrices."""

    def __init__(self, min_count=1, tfidf=False):
        self.min_count = min_count
        self.tfidf = tfidf
        self.vocab = {}
        self.idf = None

    def fit(self, docs):
        freq = Counter(t for d in docs for t in d)
        kept = sorted(t for t, c in freq.items() if c >= self.min_count)
        self.vocab = {t: i for i, t in enumerate(kept)}
        if self.tfidf:
            df = np.zeros(len(self.vocab))
            for d in docs:
                for t in set(d):
                    if t in self.vocab:
                        df[self.vocab[t]] += 1
            n = len(docs)
            self.idf = np.log((1 + n) / (1 + df)) + 1.0   # smoothed idf
        return self

    def counts(self, docs):
        X = np.zeros((len(docs), len(self.vocab)), dtype=np.float64)
        for r, d in enumerate(docs):
            for t in d:
                j = self.vocab.get(t)
                if j is not None:
                    X[r, j] += 1
        return X

    def transform(self, docs):
        X = self.counts(docs)
        if self.tfidf:
            X = np.log1p(X) * self.idf               # sublinear tf * idf
            norms = np.linalg.norm(X, axis=1, keepdims=True)
            X = X / np.where(norms == 0, 1, norms)   # L2-normalise each row
        return X

"""Признаки из текста (свой код, NumPy). Один Vectorizer = один вариант подготовки текста."""
from collections import Counter
from math import log10

import numpy as np

from .amount import parse_amount
from .text import clean


class Vectorizer:
    """words: слова; char_range=(lo, hi): символьные n-граммы слов; numbers: токен порядка суммы
    (amt4 = тысячи ...); min_df: отбросить признаки, встреченные в меньшем числе текстов;
    tfidf: TF-IDF с L2-нормой, иначе просто счётчики."""

    def __init__(self, words=True, char_range=None, numbers=False, min_df=1, tfidf=False):
        self.words, self.char_range, self.numbers, self.min_df, self.tfidf = words, char_range, numbers, min_df, tfidf

    def tokens(self, text):
        ws = clean(text)
        feats = list(ws) if self.words else []
        if self.char_range:
            lo, hi = self.char_range
            for w in ws:
                p = f"<{w}>"
                feats += [f"#{p[i:i + n]}" for n in range(lo, hi + 1) for i in range(len(p) - n + 1)]
        if self.numbers:
            a = parse_amount(text)
            feats.append("amt-none" if a is None else f"amt{len(str(int(a)))}")
        return feats

    def fit(self, texts):
        docs = [self.tokens(t) for t in texts]
        df = Counter(f for d in docs for f in set(d))
        self.vocab_ = {f: i for i, f in enumerate(sorted(f for f, c in df.items() if c >= self.min_df))}
        n = len(docs)
        self.idf_ = np.ones(len(self.vocab_))
        for f, i in self.vocab_.items():
            self.idf_[i] = log10((1 + n) / (1 + df[f])) + 1
        return self

    def transform(self, texts):
        X = np.zeros((len(texts), len(self.vocab_)))
        for r, t in enumerate(texts):
            for f in self.tokens(t):
                i = self.vocab_.get(f)
                if i is not None:
                    X[r, i] += 1
        if self.tfidf:
            X = X * self.idf_
            norm = np.linalg.norm(X, axis=1, keepdims=True)
            X = X / np.where(norm == 0, 1, norm)
        return X

    def fit_transform(self, texts):
        return self.fit(texts).transform(texts)

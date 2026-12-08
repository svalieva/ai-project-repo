"""Мультиномиальный наивный Байес, написанный с нуля (только стандартная библиотека)."""
import math
from collections import Counter, defaultdict

from . import CATEGORIES


def features(words, char_ngrams=0):
    """Слова + (по желанию) символьные n-граммы слов: помогают при опечатках."""
    feats = list(words)
    if char_ngrams:
        for w in words:
            p = f"<{w}>"
            feats += [f"#{p[i:i + char_ngrams]}" for i in range(len(p) - char_ngrams + 1)]
    return feats


class NaiveBayes:
    def __init__(self, alpha=1.0, char_ngrams=0):
        self.alpha, self.char_ngrams = alpha, char_ngrams

    def fit(self, docs, labels):
        self.counts = defaultdict(Counter)
        self.prior = Counter(labels)
        self.vocab = set()
        for words, y in zip(docs, labels):
            self.vocab.update(words)
            self.counts[y].update(features(words, self.char_ngrams))
        self.feat_vocab = {f for c in self.counts.values() for f in c}
        self.totals = {c: sum(self.counts[c].values()) for c in CATEGORIES}
        self.n = sum(self.prior.values())
        return self

    def predict_proba(self, words):
        feats = [f for f in features(words, self.char_ngrams) if f in self.feat_vocab]
        V = len(self.feat_vocab)
        logp = []
        for c in CATEGORIES:
            lp = math.log((self.prior[c] + 1) / (self.n + len(CATEGORIES)))
            for f in feats:
                lp += math.log((self.counts[c][f] + self.alpha) / (self.totals[c] + self.alpha * V))
            logp.append(lp)
        m = max(logp)
        exps = [math.exp(x - m) for x in logp]
        s = sum(exps)
        return [e / s for e in exps]


class MajorityBaseline:
    """Baseline: всегда самая частая категория обучающей выборки."""
    vocab = None

    def fit(self, docs, labels):
        self.top = Counter(labels).most_common(1)[0][0]
        return self

    def predict_proba(self, words):
        return [1.0 if c == self.top else 0.0 for c in CATEGORIES]

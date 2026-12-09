"""All models, written from scratch. Only NumPy and the standard library.

Every model has the same interface:
    fit(token_docs, y, val=None)  y = list of class indices
    predict_proba(token_docs) -> (n_docs, n_classes) array of probabilities
"""
import numpy as np

from . import CATEGORIES
from .features import Vectorizer, tokenize

N_CLASSES = len(CATEGORIES)


def softmax(Z):
    Z = Z - Z.max(axis=1, keepdims=True)   # stability: avoid exp overflow
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


def cross_entropy(P, y):
    return float(-np.mean(np.log(P[np.arange(len(y)), y] + 1e-12)))


def balanced_weights(y, k=N_CLASSES):
    """Per-example weights n / (k * count(class)): every class gets the same total weight,
    so a big class (e.g. Food) does not drown the small ones during training."""
    counts = np.bincount(y, minlength=k).astype(float)
    w = len(y) / (k * np.maximum(counts, 1))
    return w[y]


def one_hot(y, k=N_CLASSES):
    Y = np.zeros((len(y), k))
    Y[np.arange(len(y)), y] = 1
    return Y


# ---------------------------------------------------------------- baseline
class MajorityBaseline:
    """Always answers the most frequent class in the training data."""

    def fit(self, docs, y, val=None):
        counts = np.bincount(y, minlength=N_CLASSES)
        self.p = counts / counts.sum()
        return self

    def predict_proba(self, docs):
        P = np.zeros((len(docs), N_CLASSES))
        P[:, int(np.argmax(self.p))] = 1.0
        return P


# ---------------------------------------------------------------- rules
KEYWORDS = {
    "Food": ["еда", "обед", "ужин", "завтрак", "кафе", "ресторан", "продукт", "хлеб",
             "молок", "кофе", "чай", "пицц", "бургер", "плов", "самс", "шаурм",
             "магазин", "супермаркет", "korzinka", "makro", "фрукт", "овощ", "мяс",
             "ovqat", "non", "tushlik", "nonushta", "kechki", "choy", "qahva", "osh",
             "food", "lunch", "dinner", "breakfast", "coffee", "groceries", "snack",
             "evos", "kfc", "lavash", "вода", "suv"],
    "Transport": ["такси", "taksi", "taxi", "yandex", "яндекс", "метро", "metro",
                  "автобус", "avtobus", "bus", "бензин", "benzin", "fuel", "газ",
                  "заправк", "проезд", "маршрутк", "поезд", "poyezd", "train",
                  "самолет", "билет на", "парковк", "uber", "mytaxi", "transport",
                  "yo'l", "проездной", "карта метро"],
    "Study": ["книг", "kitob", "book", "учебник", "тетрад", "daftar", "ручк", "ruchka",
              "курс", "kurs", "course", "контракт", "kontrakt", "tuition", "печать",
              "распечат", "print", "принтер", "ксерокс", "репетитор", "repetitor",
              "udemy", "coursera", "экзамен", "imtihon", "exam", "ielts", "учеб",
              "o'qish", "university", "universitet", "канцеляр", "notebook"],
    "Health": ["аптек", "apteka", "pharmacy", "лекарств", "dori", "medicine", "врач",
               "shifokor", "doctor", "больниц", "kasalxona", "hospital", "клиник",
               "klinika", "clinic", "стоматолог", "tish", "dentist", "анализ", "tahlil",
               "витамин", "vitamin", "таблет", "tabletka", "pills", "спортзал", "gym",
               "zal", "массаж", "очки", "линз"],
    "Entertainment": ["кино", "kino", "cinema", "movie", "фильм", "концерт", "konsert",
                      "concert", "игр", "o'yin", "game", "steam", "playstation",
                      "netflix", "spotify", "подписк", "obuna", "subscription", "клуб",
                      "боулинг", "bowling", "караоке", "karaoke", "театр", "teatr",
                      "парк", "park", "аттракцион", "вечеринк", "party", "музей"],
}


class KeywordRules:
    """Hand-written dictionary. A word matches if it starts with a keyword
    (so 'аптеке', 'аптека' both match 'аптек'). Most matches wins; no match -> Other."""

    def __init__(self, keywords=KEYWORDS):
        self.keywords = keywords

    def fit(self, docs, y, val=None):
        return self   # nothing to learn

    def predict_proba(self, docs):
        other = CATEGORIES.index("Other")
        P = np.zeros((len(docs), N_CLASSES))
        for r, words in enumerate(docs):
            text = " ".join(words)
            scores = np.zeros(N_CLASSES)
            for c, kws in self.keywords.items():
                ci = CATEGORIES.index(c)
                for kw in kws:
                    if " " in kw:
                        scores[ci] += kw in text
                    else:
                        scores[ci] += sum(w.startswith(kw) for w in words)
            if scores.max() == 0:
                P[r, other] = 1.0
            else:
                P[r] = scores / scores.sum()
        return P


# ---------------------------------------------------------------- naive bayes
class NaiveBayes:
    """Multinomial Naive Bayes with Laplace (add-alpha) smoothing.

    P(class | words) is proportional to P(class) * product of P(word | class).
    P(word | class) = (count(word, class) + alpha) / (total words in class + alpha * |V|)
    We work with logarithms so the product of many small numbers does not underflow.
    """

    def __init__(self, alpha=1.0, min_count=1):
        self.alpha = alpha
        self.min_count = min_count

    def fit(self, docs, y, val=None):
        self.vec = Vectorizer(min_count=self.min_count).fit(docs)
        X = self.vec.counts(docs)
        y = np.asarray(y)
        class_counts = np.bincount(y, minlength=N_CLASSES)
        # +1 so a class missing from train does not give log(0)
        self.log_prior = np.log((class_counts + 1) / (class_counts.sum() + N_CLASSES))
        word_counts = np.zeros((N_CLASSES, X.shape[1]))
        for c in range(N_CLASSES):
            word_counts[c] = X[y == c].sum(axis=0)
        smoothed = word_counts + self.alpha
        self.log_likelihood = np.log(smoothed / smoothed.sum(axis=1, keepdims=True))
        return self

    def predict_proba(self, docs):
        X = self.vec.counts(docs)
        return softmax(X @ self.log_likelihood.T + self.log_prior)


# ---------------------------------------------------------------- softmax regression
class SoftmaxRegression:
    """Multiclass logistic regression on TF-IDF, trained with full-batch gradient descent.

    scores = X W + b ; P = softmax(scores) ; loss = cross-entropy + l2/2 * |W|^2
    gradient: dW = X^T (P - Y) / n + l2 * W ,  db = mean(P - Y)
    Keeps the weights from the epoch with the lowest validation loss (early stopping).
    class_weight=True multiplies each example's gradient by its class weight.
    """

    def __init__(self, lr=1.0, l2=1e-4, epochs=400, min_count=1, seed=42, class_weight=False):
        self.lr, self.l2, self.epochs = lr, l2, epochs
        self.min_count, self.seed = min_count, seed
        self.class_weight = class_weight

    def fit(self, docs, y, val=None):
        self.vec = Vectorizer(min_count=self.min_count, tfidf=True).fit(docs)
        X, y = self.vec.transform(docs), np.asarray(y)
        Y = one_hot(y)
        rng = np.random.default_rng(self.seed)
        W = rng.normal(0, 0.01, (X.shape[1], N_CLASSES))
        b = np.zeros(N_CLASSES)
        sw = balanced_weights(y) if self.class_weight else np.ones(len(y))
        Xv = yv = None
        if val is not None:
            Xv, yv = self.vec.transform(val[0]), np.asarray(val[1])
        self.curve = []
        best = (np.inf, W.copy(), b.copy())
        for epoch in range(self.epochs):
            P = softmax(X @ W + b)
            G = (P - Y) * sw[:, None] / len(y)
            W -= self.lr * (X.T @ G + self.l2 * W)
            b -= self.lr * G.sum(axis=0)
            train_loss = cross_entropy(P, y) + 0.5 * self.l2 * float((W ** 2).sum())
            val_loss = cross_entropy(softmax(Xv @ W + b), yv) if Xv is not None else np.nan
            self.curve.append((epoch + 1, train_loss, val_loss))
            if Xv is not None and val_loss < best[0]:
                best = (val_loss, W.copy(), b.copy())
        self.W, self.b = (best[1], best[2]) if Xv is not None else (W, b)
        return self

    def predict_proba(self, docs):
        return softmax(self.vec.transform(docs) @ self.W + self.b)


# ---------------------------------------------------------------- neural network
class MLP:
    """One hidden layer neural network: TF-IDF -> Linear -> ReLU -> Linear -> softmax.

    Backpropagation by hand:
        dZ2 = (P - Y) / n
        dW2 = H^T dZ2            db2 = sum(dZ2)
        dH  = dZ2 W2^T           dZ1 = dH * (Z1 > 0)     # ReLU derivative
        dW1 = X^T dZ1            db1 = sum(dZ1)
    Mini-batch gradient descent, early stopping on validation loss.
    class_weight=True multiplies each example's gradient by its class weight.
    """

    def __init__(self, hidden=64, lr=0.5, l2=1e-4, epochs=60, batch=32,
                 min_count=1, seed=42, class_weight=False):
        self.class_weight = class_weight
        self.hidden, self.lr, self.l2 = hidden, lr, l2
        self.epochs, self.batch = epochs, batch
        self.min_count, self.seed = min_count, seed

    def _forward(self, X):
        Z1 = X @ self.W1 + self.b1
        H = np.maximum(Z1, 0)
        return Z1, H, softmax(H @ self.W2 + self.b2)

    def fit(self, docs, y, val=None):
        self.vec = Vectorizer(min_count=self.min_count, tfidf=True).fit(docs)
        X, y = self.vec.transform(docs), np.asarray(y)
        Y = one_hot(y)
        sw = balanced_weights(y) if self.class_weight else np.ones(len(y))
        rng = np.random.default_rng(self.seed)
        d = X.shape[1]
        self.W1 = rng.normal(0, np.sqrt(2.0 / d), (d, self.hidden))   # He init for ReLU
        self.b1 = np.zeros(self.hidden)
        self.W2 = rng.normal(0, np.sqrt(1.0 / self.hidden), (self.hidden, N_CLASSES))
        self.b2 = np.zeros(N_CLASSES)
        Xv = yv = None
        if val is not None:
            Xv, yv = self.vec.transform(val[0]), np.asarray(val[1])

        self.curve = []
        best = (np.inf, None)
        for epoch in range(self.epochs):
            order = rng.permutation(len(y))
            for s in range(0, len(y), self.batch):
                i = order[s:s + self.batch]
                Xb, Yb = X[i], Y[i]
                Z1, H, P = self._forward(Xb)
                dZ2 = (P - Yb) * sw[i][:, None] / len(i)
                dW2 = H.T @ dZ2 + self.l2 * self.W2
                db2 = dZ2.sum(axis=0)
                dZ1 = (dZ2 @ self.W2.T) * (Z1 > 0)
                dW1 = Xb.T @ dZ1 + self.l2 * self.W1
                db1 = dZ1.sum(axis=0)
                self.W1 -= self.lr * dW1; self.b1 -= self.lr * db1
                self.W2 -= self.lr * dW2; self.b2 -= self.lr * db2
            train_loss = cross_entropy(self._forward(X)[2], y)
            val_loss = cross_entropy(self._forward(Xv)[2], yv) if Xv is not None else np.nan
            self.curve.append((epoch + 1, train_loss, val_loss))
            if Xv is not None and val_loss < best[0]:
                best = (val_loss, [a.copy() for a in (self.W1, self.b1, self.W2, self.b2)])
        if best[1] is not None:
            self.W1, self.b1, self.W2, self.b2 = best[1]
        return self

    def predict_proba(self, docs):
        return self._forward(self.vec.transform(docs))[2]


class RulesModel:
    """Fallback for the app when models/model.pkl does not exist yet:
    the keyword rules, with the same predict_proba(texts) as a saved Pipeline."""

    name = "keyword rules (fallback)"

    def __init__(self):
        self.rules = KeywordRules()

    def predict_proba(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        docs = [tokenize(t) for t in texts]
        P = self.rules.predict_proba(docs)
        # no keyword matched: say "I don't know" (equal probabilities -> low confidence)
        for r, words in enumerate(docs):
            if not any(w.startswith(kw) for kws in self.rules.keywords.values()
                       for kw in kws if " " not in kw for w in words):
                P[r] = 1.0 / N_CLASSES
        return P

"""Модели, написанные с нуля (NumPy + стандартная библиотека). Готовых классификаторов нет.
Общий интерфейс: fit(texts, labels), predict_proba(text) -> список из 6 вероятностей (порядок CATEGORIES)."""
from collections import Counter

import numpy as np

from . import CATEGORIES
from .text import clean

K = len(CATEGORIES)
IDX = {c: i for i, c in enumerate(CATEGORIES)}


def _y(labels):
    return np.array([IDX[c] for c in labels])


def class_weights(y):
    """Вес примера = n / (K * число примеров его класса): редкие категории не тонут среди частых."""
    cnt = np.bincount(y, minlength=K).astype(float)
    return len(y) / (K * np.maximum(cnt, 1))[y]


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class MajorityBaseline:
    """Всегда самая частая категория обучающей выборки."""
    vocab = None

    def fit(self, texts, labels):
        self.top = IDX[Counter(labels).most_common(1)[0][0]]
        return self

    def predict_proba(self, text):
        return [1.0 if i == self.top else 0.0 for i in range(K)]


RULES = {  # словарь, составленный вручную
    "Food": "еда обед ужин завтрак кофе капучино чай пицца бургер шаурма хлеб молоко мясо овощи фрукты продукты кафе ресторан плов самса лагман манты сок вода мороженое торт сладости перекус суши шашлык lunch dinner breakfast coffee pizza burger groceries snacks food ovqat tushlik choy kafe non",
    "Transport": "такси метро автобус маршрутка бензин заправка проезд парковка билет поезд самолёт электричка каршеринг самокат uber taxi bus fuel gas parking train metro taksi benzin avtobus",
    "Study": "книга учебник тетрадь ручки канцелярия печать ксерокс курс курсы репетитор экзамен лекция семестр контракт udemy coursera ielts textbook notebook printing tuition exam course kitob daftar kurs",
    "Health": "аптека лекарство таблетки витамины врач стоматолог анализы массаж спортзал фитнес бассейн йога очки прививка больница pharmacy medicine doctor dentist gym vitamins clinic dori shifokor apteka",
    "Entertainment": "кино netflix spotify steam игра игры боулинг караоке концерт театр музей квест аквапарк клуб вечеринка экскурсия поездка отель cinema movie game concert trip theatre karaoke party kino konsert teatr",
    "Other": "подарок одежда футболка кроссовки куртка телефон интернет связь аренда ремонт мебель стрижка маникюр цветы налог штраф комиссия gift clothes rent haircut utilities shoes flowers sovg'a kiyim ijara",
}
_RULE_INDEX = {w: IDX[c] for c, ws in RULES.items() for w in ws.split()}


class RulesModel:
    """Правила по ключевым словам: без обучения. Нет совпадений -> Other."""
    vocab = set(_RULE_INDEX)

    def fit(self, texts, labels):
        return self

    def predict_proba(self, text):
        score = np.zeros(K)
        for w in clean(text):
            if w in _RULE_INDEX:
                score[_RULE_INDEX[w]] += 1
        if score.sum() == 0:
            score[IDX["Other"]] = 1
        return list(0.9 * score / score.sum() + 0.1 / K)


class NaiveBayes:
    """Мультиномиальный наивный Байес: частоты признаков по категориям + сглаживание Лапласа."""

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, labels):
        y = _y(labels)
        self.log_prior = np.full(K, -np.log(K))  # равные априорные вероятности: перекос классов в данных не влияет
        counts = np.array([X[y == k].sum(axis=0) for k in range(K)]) + self.alpha
        self.log_lik = np.log(counts / counts.sum(axis=1, keepdims=True))
        return self

    def proba(self, X):
        return softmax(X @ self.log_lik.T + self.log_prior)


class SoftmaxRegression:
    """Мультиклассовая логистическая регрессия: градиентный спуск, L2, ранняя остановка по val."""

    def __init__(self, lr=1.0, epochs=300, l2=1e-4):
        self.lr, self.epochs, self.l2 = lr, epochs, l2

    def fit(self, X, labels, Xval=None, val_labels=None):
        y = _y(labels)
        Y = np.eye(K)[y]
        sw = class_weights(y)[:, None]
        self.W, self.b = np.zeros((X.shape[1], K)), np.zeros(K)
        best, self.curve = (np.inf, self.W.copy(), self.b.copy()), []
        for ep in range(self.epochs):
            P = softmax(X @ self.W + self.b)
            G = (P - Y) * sw / len(y)
            self.W -= self.lr * (X.T @ G + self.l2 * self.W)
            self.b -= self.lr * G.sum(axis=0)
            tr = -np.log(P[np.arange(len(y)), y] + 1e-12).mean()
            if Xval is not None:
                Pv = softmax(Xval @ self.W + self.b)
                vl = -np.log(Pv[np.arange(len(val_labels)), _y(val_labels)] + 1e-12).mean()
                self.curve.append((ep, tr, vl))
                if vl < best[0]:
                    best = (vl, self.W.copy(), self.b.copy())
        if Xval is not None:
            _, self.W, self.b = best  # веса с минимальной ошибкой на val
        return self

    def proba(self, X):
        return softmax(X @ self.W + self.b)


class MLP:
    """Нейросеть: вход -> скрытый слой (ReLU) -> softmax. Обратное распространение вручную, мини-батчи."""

    def __init__(self, hidden=64, lr=0.5, epochs=60, l2=1e-4, batch=32, seed=0):
        self.hidden, self.lr, self.epochs, self.l2, self.batch, self.seed = hidden, lr, epochs, l2, batch, seed

    def _forward(self, X):
        H = np.maximum(0, X @ self.W1 + self.b1)
        return H, softmax(H @ self.W2 + self.b2)

    def fit(self, X, labels, Xval=None, val_labels=None):
        rng = np.random.default_rng(self.seed)
        y = _y(labels)
        sw = class_weights(y)
        d = X.shape[1]
        self.W1 = rng.normal(0, np.sqrt(2 / d), (d, self.hidden))
        self.b1 = np.zeros(self.hidden)
        self.W2 = rng.normal(0, np.sqrt(2 / self.hidden), (self.hidden, K))
        self.b2 = np.zeros(K)
        best, self.curve = (np.inf, None), []
        for ep in range(self.epochs):
            order = rng.permutation(len(y))
            for s in range(0, len(y), self.batch):
                i = order[s:s + self.batch]
                Xb, Yb = X[i], np.eye(K)[y[i]]
                H, P = self._forward(Xb)
                dZ2 = (P - Yb) * sw[i][:, None] / len(i)
                dW2, db2 = H.T @ dZ2 + self.l2 * self.W2, dZ2.sum(axis=0)
                dH = dZ2 @ self.W2.T
                dH[H <= 0] = 0  # производная ReLU
                dW1, db1 = Xb.T @ dH + self.l2 * self.W1, dH.sum(axis=0)
                self.W1 -= self.lr * dW1
                self.b1 -= self.lr * db1
                self.W2 -= self.lr * dW2
                self.b2 -= self.lr * db2
            if Xval is not None:
                Pv = self.proba(Xval)
                vl = -np.log(Pv[np.arange(len(val_labels)), _y(val_labels)] + 1e-12).mean()
                self.curve.append((ep, vl))
                if vl < best[0]:
                    best = (vl, [a.copy() for a in (self.W1, self.b1, self.W2, self.b2)])
        if best[1] is not None:
            self.W1, self.b1, self.W2, self.b2 = best[1]
        return self

    def proba(self, X):
        return self._forward(X)[1]


class Pipeline:
    """Vectorizer + модель, принимает сырой текст. Именно это сохраняется в models/model.pkl."""

    def __init__(self, vectorizer, clf):
        self.vectorizer, self.clf = vectorizer, clf
        self.vocab = None

    def predict_proba(self, text):
        return list(self.clf.proba(self.vectorizer.transform([text]))[0])

    def proba_many(self, texts):
        return self.clf.proba(self.vectorizer.transform(texts))

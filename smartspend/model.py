"""load_model() и predict(): интерфейс между моделью и приложением.

Контракт модели (согласовать с участницей 3): объект с методом
    predict_proba(words) -> список из 6 вероятностей в порядке CATEGORIES
где words = clean(text). Необязательно: атрибут `vocab` (множество известных слов),
по нему приложение предупреждает про незнакомые слова.
"""
import pickle

from .text import clean
from . import CATEGORIES


def load_model(path="models/model.pkl"):
    with open(path, "rb") as f:
        return pickle.load(f)


def predict(model, text):
    probs = list(model.predict_proba(clean(text)))
    total = float(sum(probs)) or 1.0
    ranked = sorted(zip(CATEGORIES, (p / total for p in probs)), key=lambda x: -x[1])
    top3 = [[c, round(p, 2)] for c, p in ranked[:3]]
    return {"category": ranked[0][0], "confidence": round(ranked[0][1], 2), "top3": top3}

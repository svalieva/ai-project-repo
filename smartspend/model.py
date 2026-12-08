"""load_model() и predict(): интерфейс между моделью и приложением.

Модель (models/model.pkl) = smartspend.models.Pipeline: метод predict_proba(text) возвращает
6 вероятностей в порядке CATEGORIES. Обучения здесь нет, только загрузка файла."""
import pickle

from . import CATEGORIES


def load_model(path="models/model.pkl"):
    with open(path, "rb") as f:
        return pickle.load(f)


def predict(model, text):
    probs = [float(p) for p in model.predict_proba(text)]
    total = sum(probs) or 1.0
    ranked = sorted(zip(CATEGORIES, (p / total for p in probs)), key=lambda x: -x[1])
    top3 = [[c, round(p, 2)] for c, p in ranked[:3]]
    return {"category": ranked[0][0], "confidence": round(ranked[0][1], 2), "top3": top3}

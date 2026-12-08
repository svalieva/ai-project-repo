"""ЗАГЛУШКА вместо настоящей модели (пока нет models/model.pkl).
Простой поиск по ключевым словам; отвечает в том же формате, что и будущая модель."""
from . import CATEGORIES

_KEYWORDS = {
    "Food": "еда обед ужин завтрак кафе кофе пицца хлеб молоко магазин продукты food lunch dinner coffee pizza cafe",
    "Transport": "такси метро автобус бензин проезд билет taxi bus metro fuel uber",
    "Study": "книга курс учеба университет тетрадь ручка репетитор book course tuition study",
    "Health": "аптека лекарство врач таблетки стоматолог pharmacy doctor medicine",
    "Entertainment": "кино игра концерт netflix подписка боулинг cinema game concert",
}
_INDEX = {w: c for c, ws in _KEYWORDS.items() for w in ws.split()}


class StubModel:
    vocab = set(_INDEX)

    def predict_proba(self, words):
        score = {c: 0.0 for c in CATEGORIES}
        hits = [_INDEX[w] for w in words if w in _INDEX]
        if not hits:
            score["Other"] = 1.0
        for c in hits:
            score[c] += 1.0
        total = sum(score.values())
        # небольшое сглаживание, чтобы уверенность не была ровно 100%
        return [0.9 * score[c] / total + 0.1 / len(CATEGORIES) for c in CATEGORIES]

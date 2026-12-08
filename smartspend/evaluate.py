"""Единая оценка для всех моделей: accuracy, macro-F1, матрица ошибок."""
from . import CATEGORIES


def confusion_matrix(y_true, y_pred):
    idx = {c: i for i, c in enumerate(CATEGORIES)}
    m = [[0] * len(CATEGORIES) for _ in CATEGORIES]
    for t, p in zip(y_true, y_pred):
        m[idx[t]][idx[p]] += 1
    return m  # строки = истина, столбцы = ответ


def evaluate(y_true, y_pred):
    m = confusion_matrix(y_true, y_pred)
    n = len(y_true)
    acc = sum(m[i][i] for i in range(len(m))) / n
    f1s = []
    for i in range(len(m)):
        tp = m[i][i]
        fp = sum(m[r][i] for r in range(len(m))) - tp
        fn = sum(m[i]) - tp
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return {"accuracy": acc, "macro_f1": sum(f1s) / len(f1s), "per_class_f1": f1s, "confusion": m}

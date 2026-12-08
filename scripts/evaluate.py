"""Оценивает сохранённую models/model.pkl на test.csv: accuracy, macro-F1, матрица ошибок, ошибки."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from smartspend import CATEGORIES  # noqa: E402
from smartspend.model import load_model, predict  # noqa: E402
from train import load, metrics  # noqa: E402

model = load_model(ROOT / "models" / "model.pkl")
X, y = load("test")
acc, f1 = metrics(model, X, y)
print(f"test: accuracy={acc:.3f} macro_f1={f1:.3f} (n={len(y)})")
conf = {(a, b): 0 for a in CATEGORIES for b in CATEGORIES}
errors = []
for words, true in zip(X, y):
    pred = predict(model, " ".join(words))["category"]
    conf[(true, pred)] += 1
    if pred != true:
        errors.append((" ".join(words), true, pred))
print("\nистина \\ ответ " + " ".join(c[:6].ljust(6) for c in CATEGORIES))
for a in CATEGORIES:
    print(a.ljust(14), " ".join(str(conf[(a, b)]).ljust(6) for b in CATEGORIES))
print("\nПримеры ошибок:")
for t, true, pred in errors[:10]:
    print(f"  {t!r}: истина {true}, ответ {pred}")

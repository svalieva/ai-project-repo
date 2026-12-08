"""Оценка сохранённой models/model.pkl на test.csv: метрики, матрица ошибок, список ошибок.
Ошибки сохраняются в experiments/errors.csv для анализа."""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from smartspend import CATEGORIES  # noqa: E402
from smartspend.evaluate import evaluate  # noqa: E402
from smartspend.model import load_model, predict  # noqa: E402

model = load_model(ROOT / "models" / "model.pkl")
with open(ROOT / "data" / "processed" / "test.csv", encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f))
preds = [predict(model, r["text"]) for r in rows]
res = evaluate([r["category"] for r in rows], [p["category"] for p in preds])
print(f"test (n={len(rows)}): accuracy={res['accuracy']:.3f} macro_f1={res['macro_f1']:.3f}")
print("F1 по классам:", {c: round(v, 2) for c, v in zip(CATEGORIES, res["per_class_f1"])})
print("\nистина \\ ответ   " + " ".join(c[:6].ljust(6) for c in CATEGORIES))
for c, line in zip(CATEGORIES, res["confusion"]):
    print(c.ljust(16), " ".join(str(v).ljust(6) for v in line))
errs = [(r["text"], r["category"], p["category"], p["confidence"]) for r, p in zip(rows, preds) if r["category"] != p["category"]]
with open(ROOT / "experiments" / "errors.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["text", "true", "predicted", "confidence"])
    w.writerows(errs)
print(f"\nОшибок: {len(errs)}. Сохранены в experiments/errors.csv. Первые 25:")
for t, a, b, c in errs[:25]:
    print(f"  {t!r}: истина {a}, ответ {b} ({c})")
import statistics  # noqa: E402
conf_ok = [p["confidence"] for r, p in zip(rows, preds) if r["category"] == p["category"]]
print(f"\nСредняя уверенность: верные {statistics.mean(conf_ok):.2f}, ошибки {statistics.mean(e[3] for e in errs):.2f}")
for th in (0.4, 0.5, 0.6, 0.7):
    keep = [(r["category"] == p["category"]) for r, p in zip(rows, preds) if p["confidence"] >= th]
    print(f"порог {th}: отвечает на {len(keep)/len(rows):.0%} вводов, точность среди них {sum(keep)/max(1,len(keep)):.2f}")

"""Запускает эксперименты, пишет experiments/log.csv и сохраняет лучшую модель.
Выбор по macro-F1 на val; test используется только для итоговой таблицы сравнения."""
import csv
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from smartspend import CATEGORIES  # noqa: E402
from smartspend.nb import MajorityBaseline, NaiveBayes  # noqa: E402
from smartspend.text import clean  # noqa: E402


def load(name):
    with open(ROOT / "data" / "processed" / f"{name}.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return [clean(r["text"]) for r in rows], [r["category"] for r in rows]


def metrics(model, docs, labels):
    pred = []
    for d in docs:
        p = model.predict_proba(d)
        pred.append(CATEGORIES[p.index(max(p))])
    acc = sum(a == b for a, b in zip(pred, labels)) / len(labels)
    f1s = []
    for c in CATEGORIES:
        tp = sum(a == c and b == c for a, b in zip(pred, labels))
        fp = sum(a == c and b != c for a, b in zip(pred, labels))
        fn = sum(a != c and b == c for a, b in zip(pred, labels))
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return acc, sum(f1s) / len(f1s)


def main():
    (Xtr, ytr), (Xva, yva), (Xte, yte) = load("train"), load("val"), load("test")
    configs = [("Majority baseline", "всегда самая частая категория", lambda: MajorityBaseline())]
    for a in (1.0, 0.5, 0.1):
        configs.append(("Naive Bayes (слова)", f"alpha={a}", lambda a=a: NaiveBayes(a, 0)))
    for a in (1.0, 0.5, 0.1):
        configs.append(("Naive Bayes (слова + char 3-граммы)", f"alpha={a}", lambda a=a: NaiveBayes(a, 3)))
    results = []
    for i, (name, change, make) in enumerate(configs, 1):
        m = make().fit(Xtr, ytr)
        results.append((i, name, change, m, metrics(m, Xva, yva)[1], metrics(m, Xte, yte)))
    best = max(results, key=lambda r: r[4])  # по val
    final = best[3]
    with open(ROOT / "experiments" / "log.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "approach", "what_changed", "accuracy", "macro_f1", "selected"])
        for i, name, change, _, vf1, (acc, f1) in results:
            w.writerow([i, name, change, round(acc, 3), round(f1, 3), "yes" if i == best[0] else ""])
            print(f"{i} {name:38s} {change:30s} val_f1={vf1:.3f} test_acc={acc:.3f} test_f1={f1:.3f}")
    (ROOT / "models").mkdir(exist_ok=True)
    with open(ROOT / "models" / "model.pkl", "wb") as f:
        pickle.dump(final, f)
    print(f"Выбрана модель #{best[0]} ({best[1]}, {best[2]}), сохранена в models/model.pkl")


if __name__ == "__main__":
    main()

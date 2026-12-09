"""Одна команда: python scripts/train.py
Прогоняет все эксперименты, подбирает гиперпараметры ТОЛЬКО по val, пишет experiments/log.csv,
выбирает финальную модель по macro-F1 на val и сохраняет её в models/model.pkl.
test.csv используется только для итоговых цифр (accuracy, macro-F1) в таблице."""
import csv
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from smartspend import CATEGORIES  # noqa: E402
from smartspend.evaluate import evaluate  # noqa: E402
from smartspend.features import Vectorizer  # noqa: E402
from smartspend.models import MLP, MajorityBaseline, NaiveBayes, Pipeline, RulesModel, SoftmaxRegression  # noqa: E402
from smartspend.text import clean  # noqa: E402

D = ROOT / "data" / "processed"


def read(split):
    """Строки одного разбиения из all_with_source.csv: (тексты, категории, источники)."""
    with open(D / "all_with_source.csv", encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]
    return [r["text"] for r in rows], [r["category"] for r in rows], [r["source"] for r in rows]


def score(model, texts, labels):
    if hasattr(model, "proba_many"):
        P = model.proba_many(texts)
        pred = [CATEGORIES[int(i)] for i in P.argmax(axis=1)]
    else:
        pred = [CATEGORIES[max(range(6), key=lambda i: p[i])] for p in map(model.predict_proba, texts)]
    return evaluate(labels, pred)


def build(vec_kw, family, params, Xt, yt, Xv, yv):
    vec = Vectorizer(**vec_kw).fit(Xt)
    A, B = vec.transform(Xt), vec.transform(Xv)
    if family == "nb":
        clf = NaiveBayes(**params).fit(A, yt)
    elif family == "softmax":
        clf = SoftmaxRegression(**params).fit(A, yt, B, yv)
    else:
        clf = MLP(**params).fit(A, yt, B, yv)
    pipe = Pipeline(vec, clf)
    pipe.vocab = {w for t in Xt for w in clean(t)}
    return pipe


class _Base:
    """Обёртка baseline под общий интерфейс (оценка по тексту)."""
    vocab = None

    def __init__(self, m):
        self.m = m

    def predict_proba(self, text):
        return self.m.predict_proba(text)


def main():
    Xt, yt, st = read("train")
    Xv, yv, _ = read("val")
    Xe, ye, _ = read("test")
    rows, cache = [], {}

    def log(approach, change, data, params, model, selectable=True, config=None):
        v, t = score(model, Xv, yv), score(model, Xe, ye)
        rows.append(dict(id=len(rows) + 1, approach=approach, what_changed=change, data=data, params=params,
                         accuracy=round(t["accuracy"], 3), macro_f1=round(t["macro_f1"], 3),
                         val_macro_f1=round(v["macro_f1"], 3), selected="", conclusion=""))
        cache[len(rows)] = (model, v["macro_f1"], selectable, config)
        print(f"{len(rows):2d} {approach:24s} {change:45s} val_f1={v['macro_f1']:.3f} test_f1={t['macro_f1']:.3f}")

    def tune(approach, change, vec_kw, family, grid, data="train", Xtr=Xt, ytr=yt, selectable=True):
        best = None
        for params in grid:
            m = build(vec_kw, family, params, Xtr, ytr, Xv, yv)
            f = score(m, Xv, yv)["macro_f1"]
            if best is None or f > best[0]:
                best = (f, params, m)
        log(approach, change, data, str(best[1]), best[2], selectable, (vec_kw, family))
        return best

    log("Baseline", "всегда самая частая категория", "train", "-", _Base(MajorityBaseline().fit(Xt, yt)), False)
    log("Правила", "словарь ключевых слов вручную, без обучения", "train", "-", RulesModel(), False)

    nb_grid = [{"alpha": a} for a in (1.0, 0.5, 0.1, 0.05)]
    W = dict(words=True)
    tune("Naive Bayes", "слова, без цифр", W, "nb", nb_grid)
    tune("Naive Bayes", "слова + токен порядка суммы", dict(W, numbers=True), "nb", nb_grid)
    tune("Naive Bayes", "символьные 3-граммы + слова", dict(W, char_range=(3, 3)), "nb", nb_grid)
    tune("Naive Bayes", "слова+3-граммы, отброшены редкие (min_df=2)", dict(W, char_range=(3, 3), min_df=2), "nb", nb_grid)
    sm_grid = [{"lr": lr, "l2": l2, "epochs": 300} for lr in (1.0, 3.0) for l2 in (1e-4, 1e-3)]
    tune("Softmax + TF-IDF", "TF-IDF по словам", dict(W, tfidf=True), "softmax", sm_grid)
    tune("Softmax + TF-IDF", "TF-IDF по словам + 2-4-граммы", dict(W, char_range=(2, 4), tfidf=True), "softmax", sm_grid)
    mlp_grid = [{"hidden": h, "lr": lr, "epochs": 40} for h in (32, 128) for lr in (0.3, 1.0)]
    tune("MLP (1 скрытый слой)", "TF-IDF слова + 2-4-граммы", dict(W, char_range=(2, 4), tfidf=True), "mlp", mlp_grid)

    # выбор по val среди обучаемых моделей
    sel = max((i for i, (m, f, ok, _) in cache.items() if ok), key=lambda i: cache[i][1])
    best_model = cache[sel][0]
    kw_row = rows[sel - 1]

    # эксперимент с данными: та же лучшая конфигурация на разных источниках
    vec_kw, family = cache[sel][3]
    params = eval(kw_row["params"])
    present = sorted(set(st))
    src_sets = {f"только {src}": {src} for src in present}
    real = {"own", "survey"} & set(present)
    if real and len(real) > 1:
        src_sets["только реальные (own+survey)"] = real
    for name, keep in src_sets.items():
        idx = [i for i, s in enumerate(st) if s in keep]
        m = build(vec_kw, family, params, [Xt[i] for i in idx], [yt[i] for i in idx], Xv, yv)
        log("Эксперимент с данными", f"лучшая модель, обучение: {name} ({len(idx)} строк)", name, str(params), m, False)
    log("Эксперимент с данными", f"лучшая модель, обучение: все источники ({len(Xt)} строк)", "все источники", str(params), best_model, False)

    base = rows[2]["macro_f1"]
    for r in rows:
        r["conclusion"] = f"macro-F1 {r['macro_f1']:.3f} ({r['macro_f1'] - base:+.3f} к NB по словам)"
    rows[sel - 1]["selected"] = "yes"
    rows[sel - 1]["conclusion"] += "; ВЫБРАНА по val"
    (ROOT / "experiments").mkdir(exist_ok=True)
    with open(ROOT / "experiments" / "log.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "approach", "what_changed", "accuracy", "macro_f1", "selected",
                                          "data", "params", "val_macro_f1", "conclusion"])
        w.writeheader()
        w.writerows(rows)
    sm = cache[[i for i, r in enumerate(rows, 1) if r["what_changed"].endswith("2-4-граммы") and r["approach"].startswith("Softmax")][0]][0]
    with open(ROOT / "experiments" / "loss_curve_softmax.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "train_loss", "val_loss"])
        w.writerows(sm.clf.curve)
    (ROOT / "models").mkdir(exist_ok=True)
    with open(ROOT / "models" / "model.pkl", "wb") as f:
        pickle.dump(best_model, f)
    print(f"\nВыбрана #{sel}: {kw_row['approach']}, {kw_row['what_changed']}, {kw_row['params']} -> models/model.pkl")


if __name__ == "__main__":
    main()

"""Run every experiment, write experiments/log.csv, save the best model.

    python scripts/train.py                      # real data in data/processed/
    python scripts/train.py --data data/sample   # synthetic data, code check only

Rules this script follows:
  * hyper-parameters and the final choice are decided ONLY on val.csv;
  * test.csv is used once per experiment to fill the table, never to tune;
  * every model is measured with smartspend.evaluate.evaluate;
  * fixed seeds, so running it again gives the same table and the same model.
"""
import argparse
import csv
import itertools
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from smartspend import CATEGORIES                                          # noqa: E402
from smartspend.evaluate import evaluate, format_confusion                 # noqa: E402
from smartspend.model import Pipeline, save_model                          # noqa: E402
from smartspend.models import (MLP, KeywordRules, MajorityBaseline,        # noqa: E402
                               NaiveBayes, SoftmaxRegression)

LOG_COLUMNS = ["id", "approach", "what_changed", "data", "params",
               "val_macro_f1", "accuracy", "macro_f1", "selected", "conclusion"]


def read_csv(path):
    """Rows of one split. If the folder has all_with_source.csv (participant 2's file with
    a source column), take the split from there so the data experiment can use `source`."""
    folder, name = os.path.split(path)
    combined = os.path.join(folder, "all_with_source.csv")
    if os.path.exists(combined):
        split = name.removesuffix(".csv")
        with open(combined, encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r["split"] == split]
    else:
        with open(path, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    bad = {r["category"] for r in rows} - set(CATEGORIES)
    if bad:
        raise SystemExit(f"{path}: unknown categories {bad}")
    return rows


def texts(rows):
    return [r["text"] for r in rows]


def labels(rows):
    return [r["category"] for r in rows]


# Each experiment: (approach, what_changed, text settings, model factory, grid)
EXPERIMENTS = [
    ("baseline", "always the most frequent class", dict(units="words"),
     lambda: MajorityBaseline(), {}),
    ("keyword rules", "hand-made keyword dictionary, no learning", dict(units="words"),
     lambda: KeywordRules(), {}),
    ("naive bayes", "bag of words", dict(units="words"),
     lambda alpha: NaiveBayes(alpha=alpha), {"alpha": [0.1, 0.5, 1.0]}),
    ("naive bayes", "words, digits removed", dict(units="words", drop_digits=True),
     lambda alpha: NaiveBayes(alpha=alpha), {"alpha": [0.1, 0.5, 1.0]}),
    ("naive bayes", "words, rare words (<2) dropped", dict(units="words"),
     lambda alpha: NaiveBayes(alpha=alpha, min_count=2), {"alpha": [0.1, 0.5, 1.0]}),
    ("naive bayes", "character 2-4-grams", dict(units="chars", drop_digits=True),
     lambda alpha: NaiveBayes(alpha=alpha), {"alpha": [0.1, 0.5, 1.0]}),
    ("naive bayes", "character 2-4-grams, money words (k, сум, ming) removed",
     dict(units="chars", drop_digits=True, drop_amounts=True),
     lambda alpha: NaiveBayes(alpha=alpha), {"alpha": [0.1, 0.5, 1.0]}),
    ("softmax regression", "TF-IDF words", dict(units="words", drop_digits=True),
     lambda lr, l2: SoftmaxRegression(lr=lr, l2=l2), {"lr": [1.0, 4.0], "l2": [0.0, 1e-3]}),
    ("softmax regression", "TF-IDF character 2-4-grams", dict(units="chars", drop_digits=True),
     lambda lr, l2: SoftmaxRegression(lr=lr, l2=l2), {"lr": [1.0, 4.0], "l2": [0.0, 1e-3]}),
    ("softmax regression", "TF-IDF character 2-4-grams + class weights",
     dict(units="chars", drop_digits=True),
     lambda lr, l2: SoftmaxRegression(lr=lr, l2=l2, class_weight=True),
     {"lr": [1.0, 4.0], "l2": [0.0, 1e-3]}),
    ("neural network", "TF-IDF words, 1 hidden ReLU layer", dict(units="words", drop_digits=True),
     lambda hidden, lr: MLP(hidden=hidden, lr=lr), {"hidden": [32, 128], "lr": [0.1, 0.5]}),
    ("neural network", "TF-IDF character 2-4-grams, 1 hidden ReLU layer",
     dict(units="chars", drop_digits=True),
     lambda hidden, lr: MLP(hidden=hidden, lr=lr), {"hidden": [32, 128], "lr": [0.1, 0.5]}),
    ("neural network", "TF-IDF character 2-4-grams + class weights",
     dict(units="chars", drop_digits=True),
     lambda hidden, lr: MLP(hidden=hidden, lr=lr, class_weight=True),
     {"hidden": [32, 128], "lr": [0.1, 0.5]}),
    ("neural network", "TF-IDF character 2-4-grams, money words removed",
     dict(units="chars", drop_digits=True, drop_amounts=True),
     lambda hidden, lr: MLP(hidden=hidden, lr=lr), {"hidden": [32, 128], "lr": [0.1, 0.5]}),
]


def run(spec, train, val):
    """Fit every grid point on train, keep the one with the best val macro-F1."""
    approach, _, text_cfg, factory, grid = spec
    best = None
    keys = list(grid)
    for values in itertools.product(*grid.values()) if keys else [()]:
        params = dict(zip(keys, values))
        pipe = Pipeline(factory(**params), name=approach, **text_cfg)
        pipe.fit(texts(train), labels(train), val=(texts(val), labels(val)))
        score = evaluate(labels(val), pipe.predict_labels(texts(val)))["macro_f1"]
        if best is None or score > best[0]:
            best = (score, params, pipe)
    return best


def save_curve(pipe, path):
    curve = getattr(pipe.model, "curve", None)
    if not curve:
        return
    with open(path + ".csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "train_loss", "val_loss"])
        w.writerows(curve)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        e, tr, va = zip(*curve)
        plt.figure(figsize=(5, 3.2))
        plt.plot(e, tr, label="train")
        plt.plot(e, va, label="val")
        plt.xlabel("epoch"); plt.ylabel("cross-entropy loss"); plt.legend()
        plt.title(pipe.name); plt.tight_layout()
        plt.savefig(path + ".png", dpi=120); plt.close()
    except ImportError:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--log", default="experiments/log.csv")
    ap.add_argument("--out", default="models/model.pkl")
    ap.add_argument("--added-source", default="participant2",
                    help="value of the source column for data added by participant 2")
    args = ap.parse_args()

    train = read_csv(os.path.join(args.data, "train.csv"))
    val = read_csv(os.path.join(args.data, "val.csv"))
    test = read_csv(os.path.join(args.data, "test.csv"))
    os.makedirs(os.path.dirname(args.log), exist_ok=True)
    os.makedirs("experiments/curves", exist_ok=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    data_name = f"{os.path.basename(args.data.rstrip('/'))} train={len(train)}"
    print(f"train {len(train)}  val {len(val)}  test {len(test)}\n")

    rows, pipes = [], {}
    for i, spec in enumerate(EXPERIMENTS, start=1):
        val_f1, params, pipe = run(spec, train, val)
        res = evaluate(labels(test), pipe.predict_labels(texts(test)))
        save_curve(pipe, f"experiments/curves/{i:02d}")
        rows.append({"id": i, "approach": spec[0], "what_changed": spec[1],
                     "data": data_name, "params": params or "-",
                     "val_macro_f1": round(val_f1, 4), "accuracy": round(res["accuracy"], 4),
                     "macro_f1": round(res["macro_f1"], 4), "selected": "", "conclusion": ""})
        pipes[i] = (spec, params, pipe)
        print(f"{i:2d} {spec[0]:20s} {spec[1]:45s} val F1 {val_f1:.3f}  "
              f"test acc {res['accuracy']:.3f}  test F1 {res['macro_f1']:.3f}")

    # Final choice: best validation macro-F1 among learned models (ties -> simpler = earlier)
    learned = [r for r in rows if r["approach"] not in ("baseline", "keyword rules")]
    chosen = max(learned, key=lambda r: r["val_macro_f1"])
    chosen["selected"] = "yes"
    spec, params, final = pipes[chosen["id"]]
    base_f1 = rows[0]["macro_f1"]
    for r in rows:
        r["conclusion"] = (f"test macro-F1 {r['macro_f1'] - base_f1:+.3f} vs baseline"
                           + ("; chosen: best on val" if r["selected"] else ""))

    # Data experiment: chosen setup trained before vs after adding participant 2's data
    if "source" in train[0]:
        before = [r for r in train if r.get("source") != args.added_source]
        if 0 < len(before) < len(train):
            pipe = Pipeline(spec[3](**params), name=spec[0], **spec[2])
            pipe.fit(texts(before), labels(before), val=(texts(val), labels(val)))
            vres = evaluate(labels(val), pipe.predict_labels(texts(val)))
            res = evaluate(labels(test), pipe.predict_labels(texts(test)))
            diff = chosen["macro_f1"] - res["macro_f1"]
            rows.append({"id": len(rows) + 1, "approach": spec[0],
                         "what_changed": f"same as #{chosen['id']} but WITHOUT "
                                         f"source={args.added_source} data",
                         "data": f"train={len(before)}", "params": params,
                         "val_macro_f1": round(vres["macro_f1"], 4),
                         "accuracy": round(res["accuracy"], 4),
                         "macro_f1": round(res["macro_f1"], 4), "selected": "",
                         "conclusion": f"adding participant 2 data changes test macro-F1 by {diff:+.3f}"})
            print(f"{len(rows):2d} data experiment: without added data test F1 {res['macro_f1']:.3f}")
        else:
            print(f"(data experiment skipped: no rows with source={args.added_source})")

    with open(args.log, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    save_model(final, args.out)

    res = evaluate(labels(test), final.predict_labels(texts(test)))
    print(f"\nChosen: #{chosen['id']} {chosen['approach']} ({chosen['what_changed']}), "
          f"params {params}")
    print(f"test accuracy {res['accuracy']:.3f}  macro-F1 {res['macro_f1']:.3f}")
    print(format_confusion(res))
    print(f"\nSaved {args.out}, wrote {args.log}")


if __name__ == "__main__":
    main()

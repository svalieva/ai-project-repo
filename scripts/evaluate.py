"""Final evaluation of the saved model on test.csv + list of its mistakes.

    python scripts/evaluate.py                       # data/processed/test.csv
    python scripts/evaluate.py --data data/sample

Writes experiments/errors.csv (text, true, predicted, confidence, why) for error analysis;
fill the "why" column by hand for 15-20 mistakes.
"""
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from smartspend.evaluate import evaluate, format_confusion   # noqa: E402
from smartspend.model import load_model, predict             # noqa: E402
from smartspend.text import clean                            # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--model", default="models/model.pkl")
    ap.add_argument("--errors", default="experiments/errors.csv")
    args = ap.parse_args()

    with open(os.path.join(args.data, "test.csv"), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    model = load_model(args.model)
    y_true = [r["category"] for r in rows]
    proba = model.predict_proba([r["text"] for r in rows])
    y_pred = model.predict_labels([r["text"] for r in rows])

    res = evaluate(y_true, y_pred)
    print(f"model: {model.name}  ({model.units}, drop_digits={model.drop_digits}, drop_amounts={getattr(model, 'drop_amounts', False)})")
    print(f"test accuracy {res['accuracy']:.3f}  macro-F1 {res['macro_f1']:.3f}\n")
    print(format_confusion(res), "\n")
    for c, m in res["per_class"].items():
        print(f"{c:14s} P {m['precision']:.2f}  R {m['recall']:.2f}  "
              f"F1 {m['f1']:.2f}  n={m['support']}")

    # Near-duplicates ("такси 15000" in train, "такси 20000" in test) make the score optimistic.
    # Also report test rows whose cleaned text never appears in train.
    train_path = os.path.join(args.data, "train.csv")
    if os.path.exists(train_path):
        with open(train_path, encoding="utf-8") as f:
            seen = {" ".join(clean(r["text"])) for r in csv.DictReader(f)}
        new = [i for i, r in enumerate(rows) if " ".join(clean(r["text"])) not in seen]
        if new:
            nres = evaluate([y_true[i] for i in new], [y_pred[i] for i in new])
            print(f"\nonly test texts not seen in train ({len(new)} rows): "
                  f"accuracy {nres['accuracy']:.3f}  macro-F1 {nres['macro_f1']:.3f}")

    errors = [(r["text"], t, p, round(float(pr.max()), 3))
              for r, t, p, pr in zip(rows, y_true, y_pred, proba) if t != p]
    os.makedirs(os.path.dirname(args.errors), exist_ok=True)
    with open(args.errors, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["text", "true", "predicted", "confidence", "why"])
        w.writerows(e + ("",) for e in errors)
    print(f"\n{len(errors)} mistakes written to {args.errors}")

    print("\nExample predict() output:")
    for text in ["такси 15000", "apteka 30k", "непонятное слово"]:
        print(f"  {text!r} -> {predict(model, text)}")


if __name__ == "__main__":
    main()

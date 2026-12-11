"""How well does the model work on REAL expenses of a person it has never seen?

    python scripts/real_check.py

Real expenses: data/raw/own_<name>.csv (one file per team member, source=own).
For each person (leave-one-person-out) we train the final model's setup twice and
test on that person's notes only:
  A) WITHOUT any real data   (synthetic + ai_draft, as before)
  B) WITH the other people's real data added to train
Validation (early stopping) and the frozen test set are not touched.
Writes experiments/real_check.csv.
"""
import copy
import csv
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from smartspend.evaluate import evaluate      # noqa: E402
from smartspend.model import load_model       # noqa: E402
from smartspend.text import normalize         # noqa: E402

D = "data/processed"


def read(path):
    with open(path, encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r.get("text")]


def key(t):
    return normalize(t)


def main():
    rows = read(os.path.join(D, "all_with_source.csv"))
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val"]
    people = {os.path.basename(p)[4:-4]: read(p) for p in sorted(glob.glob("data/raw/own_*.csv"))}
    if not people:
        sys.exit("no data/raw/own_*.csv files")
    own_keys = {key(r["text"]) for rs in people.values() for r in rs}
    base = [r for r in train if r["source"] != "own" and key(r["text"]) not in own_keys]

    final = load_model()          # copy the final model's setup (features + hyper-parameters)
    def fit(rows_):
        p = copy.deepcopy(final)
        p.model = type(final.model)(**{k: getattr(final.model, k) for k in
                                        ("hidden", "lr", "l2", "epochs", "batch", "min_count", "seed", "class_weight")
                                        if hasattr(final.model, k)})
        return p.fit([r["text"] for r in rows_], [r["category"] for r in rows_],
                     val=([r["text"] for r in val], [r["category"] for r in val]))

    print(f"setup: {final.name}, units={final.units}; base train {len(base)} rows\n")
    model_a = fit(base)
    out, all_t, all_a, all_b = [], [], [], []
    for name, test in people.items():
        mine = {key(r["text"]) for r in test}
        others = [r for n, rs in people.items() if n != name for r in rs if key(r["text"]) not in mine]
        model_b = fit(base + others)
        texts, y = [r["text"] for r in test], [r["category"] for r in test]
        pa, pb = model_a.predict_labels(texts), model_b.predict_labels(texts)
        ra, rb = evaluate(y, pa), evaluate(y, pb)
        out.append([name, len(test), round(ra["accuracy"], 3), round(rb["accuracy"], 3),
                    round(ra["macro_f1"], 3), round(rb["macro_f1"], 3), len(others)])
        all_t += y; all_a += pa; all_b += pb
        print(f"{name:8s} n={len(test):3d}  accuracy {ra['accuracy']:.3f} -> {rb['accuracy']:.3f}   "
              f"macro-F1 {ra['macro_f1']:.3f} -> {rb['macro_f1']:.3f}   (+{len(others)} real rows of others)")
        for t, a, b, c in zip(texts, pa, pb, y):
            if a != c or b != c:
                print(f"    {t:28s} true {c:13s} without {a:13s} with {b}")
    ta, tb = evaluate(all_t, all_a), evaluate(all_t, all_b)
    out.append(["all", len(all_t), round(ta["accuracy"], 3), round(tb["accuracy"], 3),
                round(ta["macro_f1"], 3), round(tb["macro_f1"], 3), ""])
    print(f"\nall      n={len(all_t)}  accuracy {ta['accuracy']:.3f} -> {tb['accuracy']:.3f}   "
          f"macro-F1 {ta['macro_f1']:.3f} -> {tb['macro_f1']:.3f}")
    os.makedirs("experiments", exist_ok=True)
    with open("experiments/real_check.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["held_out_person", "rows", "acc_without_real", "acc_with_others_real",
                    "macro_f1_without_real", "macro_f1_with_others_real", "real_rows_added"])
        w.writerows(out)
    print("\nwrote experiments/real_check.csv")


if __name__ == "__main__":
    main()

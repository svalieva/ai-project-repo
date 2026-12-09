#!/usr/bin/env python3
"""Проверка качества разметки (шаг 9).

  python scripts/label_check.py sample
      -> data/label_check/self_review_50.csv       50 случайных строк (все наборы) - просмотри сама
      -> data/label_check/test_50_for_annotator.csv  50 строк из test БЕЗ категорий - отдай другой участнице
      -> data/label_check/test_50_key.csv          правильные ответы (не показывать разметчице!)

  python scripts/label_check.py score data/label_check/test_50_filled.csv
      сравнивает заполненный файл (колонки text,category) с ключом и считает долю совпадений и kappa Коэна.
      -> data/label_check/agreement_report.txt
"""
import csv
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data/label_check"
CATS = ["Food", "Transport", "Study", "Health", "Entertainment", "Other"]


def read(p):
    with open(p, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(p, header, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def sample(n=50, seed=1):
    rng = random.Random(seed)
    allr = read(ROOT / "data/processed/all_with_source.csv")
    me = rng.sample(allr, min(n, len(allr)))
    write(OUT / "self_review_50.csv", ["text", "category", "source", "ok?(да/нет)", "правильная категория"],
          [[r["text"], r["category"], r["source"], "", ""] for r in me])
    test = read(ROOT / "data/processed/test.csv")
    ann = rng.sample(test, min(n, len(test)))
    write(OUT / "test_50_for_annotator.csv", ["text", "category"], [[r["text"], ""] for r in ann])
    write(OUT / "test_50_key.csv", ["text", "category"], [[r["text"], r["category"]] for r in ann])
    print("Созданы файлы в data/label_check/. Дай разметчице ТОЛЬКО test_50_for_annotator.csv и LABELING.md.")


def score(path):
    key = {r["text"].strip(): r["category"] for r in read(OUT / "test_50_key.csv")}
    ann = {r["text"].strip(): (r["category"] or "").strip() for r in read(path)}
    pairs = [(key[t], ann.get(t, "")) for t in key]
    answered = [(a, b) for a, b in pairs if b]
    agree = sum(a == b for a, b in answered)
    n = len(answered)
    po = agree / n if n else 0
    ca, cb = Counter(a for a, _ in answered), Counter(b for _, b in answered)
    pe = sum(ca[c] * cb[c] for c in CATS) / (n * n) if n else 0
    kappa = (po - pe) / (1 - pe) if pe < 1 else 1.0
    lines = [f"Размечено разметчицей: {n} из {len(key)}", f"Совпадений: {agree} ({po:.0%})",
             f"Kappa Коэна: {kappa:.2f}", "", "Расхождения (ключ -> разметчица):"]
    for t, k in key.items():
        if ann.get(t) and ann[t] != k:
            lines.append(f"  {t!r}: {k} -> {ann[t]}")
    txt = "\n".join(lines)
    print(txt)
    (OUT / "agreement_report.txt").write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "sample":
        sample()
    elif len(sys.argv) == 3 and sys.argv[1] == "score":
        score(sys.argv[2])
    else:
        print(__doc__)

"""Проверка надёжности разметки.
  python scripts/agreement.py make    -> data/agreement_sheet.csv: 50 случайных строк test БЕЗ категорий
  (вторая участница заполняет колонку label, не заглядывая в test.csv)
  python scripts/agreement.py check   -> доля совпадений с разметкой в test.csv"""
import csv
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEST = ROOT / "data" / "processed" / "test.csv"
SHEET = ROOT / "data" / "agreement_sheet.csv"
rows = list(csv.DictReader(open(TEST, encoding="utf-8", newline="")))
if sys.argv[1:] == ["make"]:
    pick = random.Random(7).sample(rows, 50)
    with open(SHEET, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["text", "label"])
        w.writerows([[r["text"], ""] for r in pick])
    print("Создан", SHEET)
elif sys.argv[1:] == ["check"]:
    truth = {r["text"]: r["category"] for r in rows}
    sheet = list(csv.DictReader(open(SHEET, encoding="utf-8", newline="")))
    done = [r for r in sheet if r["label"].strip()]
    same = sum(truth[r["text"]] == r["label"].strip() for r in done)
    print(f"Совпадений: {same}/{len(done)} = {same / max(1, len(done)):.0%}")
    for r in done:
        if truth[r["text"]] != r["label"].strip():
            print(f"  {r['text']!r}: в test {truth[r['text']]}, вторая участница {r['label']}")
else:
    print(__doc__)

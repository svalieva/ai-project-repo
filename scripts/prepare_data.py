"""Очистка и разбиение данных: data/raw/expenses_raw.csv -> data/processed/{train,val,test}.csv.
Шаги (после каждого печатается число строк): пустые/короткие -> проверка категорий ->
единый вид (normalize) -> точные дубликаты -> противоречия -> стратифицированное разбиение 70/15/15.
Отчёт: data/cleaning_report.txt, статистика: data/stats.txt.
Тест замораживается: если data/processed/test.csv уже есть, он не меняется (новые строки идут в train/val).
Чтобы пересобрать заново: python scripts/prepare_data.py --refreeze"""
import csv
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from smartspend import CATEGORIES  # noqa: E402
from smartspend.text import clean, normalize  # noqa: E402

SEED = 42
RAW = ROOT / "data" / "raw" / "expenses_raw.csv"
OUT = ROOT / "data" / "processed"


def write(path, rows, header=("text", "category")):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def split_groups(keys, ratios, rng):
    keys = sorted(keys)
    rng.shuffle(keys)
    n = len(keys)
    a = round(n * ratios[0])
    b = a + round(n * ratios[1])
    return keys[:a], keys[a:b], keys[b:]


def main():
    refreeze = "--refreeze" in sys.argv
    log = []

    def step(name, rows, note=""):
        line = f"{name}: {len(rows)} строк" + (f" ({note})" if note else "")
        print(line)
        log.append(line)

    with open(RAW, encoding="utf-8", newline="") as f:
        rows = [(r["text"], r["category"].strip(), r.get("source", "unknown")) for r in csv.DictReader(f)]
    step("0. Сырой файл", rows)
    before = list(rows)

    kept = [r for r in rows if len(clean(r[0])) >= 1 and len("".join(clean(r[0]))) >= 3]
    step("1. Убраны пустые и слишком короткие (меньше 3 букв)", kept, f"-{len(rows) - len(kept)}")
    rows = kept
    kept = [r for r in rows if r[1] in CATEGORIES]
    step("2. Оставлены строки с одной из 6 категорий", kept, f"-{len(rows) - len(kept)}")
    rows = [(normalize(t), c, s, t) for t, c, s in kept]
    step("3. Текст приведён к единому виду (normalize/clean)", rows)

    seen, uniq = set(), []
    for r in rows:
        if (r[0], r[1]) not in seen:
            seen.add((r[0], r[1]))
            uniq.append(r)
    step("4. Удалены точные дубликаты", uniq, f"-{len(rows) - len(uniq)}")
    rows = uniq

    by_key = defaultdict(set)
    for t, c, s, _ in rows:
        by_key[tuple(clean(t))].add(c)
    conflicts = {k for k, v in by_key.items() if len(v) > 1}
    kept = [r for r in rows if tuple(clean(r[0])) not in conflicts]
    step("5. Убраны противоречия (одни слова, разные категории)", kept, f"-{len(rows) - len(kept)}")
    conflict_lines = [f"  {' '.join(k)}: {sorted(by_key[k])}" for k in sorted(conflicts)]
    rows = kept

    # разбиение по группам одинаковых очищенных слов: суммы не создают утечку между наборами
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(clean(r[0]))].append(r)
    test_csv = OUT / "test.csv"
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    split = {"train": [], "val": [], "test": []}
    frozen = test_csv.exists() and not refreeze
    if frozen:
        with open(test_csv, encoding="utf-8", newline="") as f:
            frozen_test = {tuple(clean(r["text"])) for r in csv.DictReader(f)}
        print(f"Тест заморожен: {len(frozen_test)} групп из test.csv сохранены")
    for cat in CATEGORIES:
        keys = [k for k, v in groups.items() if v[0][1] == cat]
        if frozen:
            tr_keys, va_keys, _ = split_groups([k for k in keys if k not in frozen_test], (0.82, 0.18), rng)
            te_keys = []
        else:
            tr_keys, va_keys, te_keys = split_groups(keys, (0.70, 0.15), rng)
        for name, ks in (("train", tr_keys), ("val", va_keys), ("test", te_keys)):
            split[name] += [r for k in ks for r in groups[k]]
    if not frozen:
        write(test_csv, [(t, c) for t, c, _, _ in split["test"]])
    for name in ("train", "val"):
        write(OUT / f"{name}.csv", [(t, c) for t, c, _, _ in split[name]])
    write(OUT / "train_with_source.csv", [(t, c, s) for t, c, s, _ in split["train"]], ("text", "category", "source"))
    step("6. Разбиение train/val/test", rows,
         ", ".join(f"{n}={len(v) if n != 'test' or not frozen else '(заморожен)'}" for n, v in split.items()))

    # проверки
    sets = {n: {tuple(clean(r[0])) for r in v} for n, v in split.items() if not (n == "test" and frozen)}
    if frozen:
        with open(test_csv, encoding="utf-8", newline="") as f:
            sets["test"] = {tuple(clean(r["text"])) for r in csv.DictReader(f)}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        assert not (sets[a] & sets[b]), f"Пересечение {a} и {b}!"
    with open(test_csv, encoding="utf-8", newline="") as f:
        test_cats = Counter(r["category"] for r in csv.DictReader(f))
    assert all(test_cats[c] >= 1 for c in CATEGORIES), "В test нет какой-то категории"
    print("Проверки пройдены: наборы не пересекаются, в test есть все категории", dict(test_cats))

    rep = ["ОТЧЁТ ОБ ОЧИСТКЕ", "", *log, "", "Противоречия (удалены; решить вручную, если нужны):",
           *(conflict_lines or ["  нет"]), "", "10 примеров до → после:"]
    changed = [r for r in rows if r[0] != r[3]]
    sample = random.Random(1).sample(changed, min(10, len(changed)))
    for t, c, s, o in sample:
        rep.append(f"  {o!r} → {t!r}  [{c}, {s}]")
    rep.append("")
    rep.append("Все 'до' берутся из сырого файла; 'после' = normalize(): регистр, апострофы, '15 000'->'15000', '15к'->'15k'.")
    (ROOT / "data" / "cleaning_report.txt").write_text("\n".join(rep) + "\n", encoding="utf-8")

    # статистика для слайдов
    allrows = rows
    n = len(allrows)
    cats = Counter(r[1] for r in allrows)
    srcs = Counter(r[2] for r in allrows)
    cyr = sum(bool(re.search("[а-яё]", r[0])) for r in allrows)
    avg = sum(len(r[0]) for r in allrows) / n
    st = [f"Всего строк после очистки: {n}", "По категориям: " + ", ".join(f"{c}={cats[c]}" for c in CATEGORIES),
          "Источники: " + ", ".join(f"{s}={v} ({v / n:.0%})" for s, v in srcs.items()),
          f"Средняя длина текста: {avg:.1f} символов",
          f"Кириллица: {cyr / n:.0%}, латиница (узбекский/английский): {(n - cyr) / n:.0%}",
          f"train/val/test: {len(split['train'])}/{len(split['val'])}/{sum(test_cats.values())}"]
    (ROOT / "data" / "stats.txt").write_text("\n".join(st) + "\n", encoding="utf-8")
    print("\n".join(st))


if __name__ == "__main__":
    main()

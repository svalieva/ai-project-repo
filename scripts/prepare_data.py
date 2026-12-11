#!/usr/bin/env python3
"""SmartSpend - подготовка данных (участница 2).

Запуск одной командой из корня репозитория:
    python scripts/prepare_data.py

Что делает (после каждого шага печатает число строк):
  1. убирает пустые и слишком короткие строки
  2. проверяет, что категория - одна из шести
  3. приводит текст к единому виду через normalize() из smartspend/text.py
     (регистр, апострофы, «15 000» -> «15000»; суммы в тексте сохраняются,
     а clean() потом убирает их уже при обучении и в приложении)
  4. удаляет точные дубликаты
  5. находит противоречия (один текст - разные категории); решения берёт из
     data/conflicts_resolved.csv (колонки text,category), нерешённые убирает и пишет
     в data/conflicts_to_review.csv
  6. (опционально) ограничивает долю synthetic: --max-synthetic-share 0.33
  7. стратифицированно делит на train/val/test (70/15/15, random_state=42)
Сохраняет: data/processed/{train,val,test}.csv, data/processed/all_with_source.csv,
           data/cleaning_report.txt

Заморозка теста: если test.csv уже существует, скрипт его НЕ перезапишет.
Чтобы добавить новые данные, не трогая val/test:  python scripts/prepare_data.py --add-to-train
(новые строки попадут только в train). Перегенерировать всё с нуля: --force.

Только стандартная библиотека Python.
"""
from __future__ import annotations

import argparse
import csv
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

CATEGORIES = ["Food", "Transport", "Study", "Health", "Entertainment", "Other"]
SOURCE_PRIORITY = {"own": 0, "survey": 1, "ai_draft": 2, "synthetic": 3}
MIN_LEN = 3

# ------------------------------------------------------------------ clean()
try:
    from smartspend.text import normalize      # ЕДИНАЯ функция команды для строк датасета

    def clean(text: str) -> list[str]:
        """Слова строки датасета после normalize(): числа остаются (clean() их бы убрала)."""
        return normalize(text).split()
    CLEAN_IMPL = "smartspend.text.normalize (настоящая функция проекта)"
except Exception as exc:                        # pragma: no cover
    CLEAN_IMPL = "ЗАПАСНАЯ clean() из этого скрипта - smartspend/text.py не найден"
    print(f"!!! ВНИМАНИЕ: не удалось импортировать smartspend.text.normalize ({exc}).\n"
          f"!!! Используется запасная версия. Файлы нужно пересоздать, когда text.py будет в репозитории.\n",
          file=sys.stderr)
    _APOS = str.maketrans({"’": "'", "‘": "'", "ʻ": "'", "ʼ": "'", "`": "'", "´": "'", "‛": "'"})

    def clean(text: str) -> list[str]:
        t = str(text).translate(_APOS).lower()
        t = re.sub(r"(?<=\d)[ \u00a0\u202f](?=\d{3}(?!\d))", "", t)      # 15 000 -> 15000
        t = re.sub(r"[^\w']+|_", " ", t)                                   # лишние знаки
        t = re.sub(r"(?<![^\W\d_])'|'(?![^\W\d_])", " ", t)                # апостроф только внутри слова
        return t.split()


# ------------------------------------------------------------------ вспомогательное
class Log:
    def __init__(self):
        self.lines: list[str] = []

    def p(self, s: str = ""):
        print(s)
        self.lines.append(s)


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, header: list[str], rows: list[list]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def nodigits(t: str) -> str:
    return " ".join(re.sub(r"\d+", " ", t).split())


def stratified_split(rows, rng, val_frac, test_frac):
    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)
    train, val, test = [], [], []
    for cat in CATEGORIES:
        items = sorted(by_cat[cat], key=lambda r: r["text"])
        if len(items) < 3:
            sys.exit(f"Ошибка: в категории {cat} меньше 3 примеров ({len(items)}), разбить нельзя.")
        rng.shuffle(items)
        n_test = max(1, round(len(items) * test_frac))
        n_val = max(1, round(len(items) * val_frac))
        test += items[:n_test]
        val += items[n_test:n_test + n_val]
        train += items[n_test + n_val:]
    for part in (train, val, test):
        rng.shuffle(part)
    return train, val, test


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default="data/raw/expenses_raw.csv")
    ap.add_argument("--out-dir", default="data/processed")
    ap.add_argument("--report", default="data/cleaning_report.txt")
    ap.add_argument("--seed", type=int, default=42, help="random_state для разбиения и примеров в отчёте")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--max-synthetic-share", type=float, default=None,
                    help="например 0.33: лишние synthetic-строки отбрасываются случайно")
    ap.add_argument("--add-to-train", action="store_true",
                    help="не менять val/test: новые строки идут только в train")
    ap.add_argument("--force", action="store_true", help="перезаписать уже замороженный test.csv")
    a = ap.parse_args()

    raw_path, out_dir, report_path = ROOT / a.raw, ROOT / a.out_dir, ROOT / a.report
    train_p, val_p, test_p = (out_dir / n for n in ("train.csv", "val.csv", "test.csv"))
    if test_p.exists() and not a.add_to_train and not a.force:
        sys.exit(f"{test_p.relative_to(ROOT)} уже существует и считается ЗАМОРОЖЕННЫМ.\n"
                 f"  --add-to-train  добавить новые данные только в train\n"
                 f"  --force         перегенерировать всё (тест изменится! предупредите команду)")

    log = Log()
    rng = random.Random(a.seed)
    log.p("SmartSpend - отчёт об очистке данных")
    log.p("=" * 60)
    log.p(f"Сырой файл: {a.raw}")
    log.p(f"clean(): {CLEAN_IMPL}")
    log.p(f"random_state: {a.seed}; разбиение train/val/test = "
          f"{round((1 - a.val_frac - a.test_frac) * 100)}/{round(a.val_frac * 100)}/{round(a.test_frac * 100)} (stratified)")
    log.p("")

    raw = read_csv(raw_path)
    need = {"text", "category", "source"}
    if not raw or not need.issubset(raw[0].keys()):
        sys.exit(f"В {a.raw} должны быть колонки: text,category,source")
    rows = [{"text": (r["text"] or ""), "category": (r["category"] or "").strip(),
             "source": (r["source"] or "").strip().lower() or "unknown"} for r in raw]
    steps = [("Исходный файл", len(rows))]
    log.p("ШАГИ ОЧИСТКИ (число строк)")
    log.p("-" * 60)
    log.p(f"0. Исходный файл: {len(rows)}")

    # 1. пустые и слишком короткие
    kept = [r for r in rows if len(r["text"].strip()) >= MIN_LEN and re.search(r"\w", r["text"])]
    log.p(f"1. Убраны пустые и короткие (< {MIN_LEN} символов): {len(rows)} -> {len(kept)} (убрано {len(rows) - len(kept)})")
    steps.append(("пустые/короткие", len(kept)))
    rows = kept

    # 2. категория
    canon = {c.lower(): c for c in CATEGORIES}
    kept, bad = [], []
    for r in rows:
        c = canon.get(r["category"].lower())
        if c:
            r["category"] = c
            kept.append(r)
        else:
            bad.append(r)
    log.p(f"2. Проверка категории (6 допустимых): {len(rows)} -> {len(kept)} (убрано {len(bad)})")
    if bad:
        write_csv(ROOT / "data/rejected_rows.csv", ["text", "category", "source"],
                  [[r["text"], r["category"], r["source"]] for r in bad])
        log.p(f"   Отклонённые строки -> data/rejected_rows.csv; исправьте категории в сыром файле")
    steps.append(("категория", len(kept)))
    rows = kept

    # 3. clean()
    kept, changed = [], []
    for r in rows:
        cleaned = " ".join(clean(r["text"]))
        if len(cleaned) < 2:
            continue
        if cleaned != r["text"]:
            changed.append((r["text"], cleaned))
        kept.append({**r, "raw_text": r["text"], "text": cleaned})
    log.p(f"3. clean() - единый вид текста: {len(rows)} -> {len(kept)} (пустых после очистки: {len(rows) - len(kept)}; "
          f"изменено строк: {len(changed)})")
    steps.append(("clean()", len(kept)))
    rows = kept

    # 4. точные дубликаты (оставляем самый «настоящий» источник)
    rows.sort(key=lambda r: (SOURCE_PRIORITY.get(r["source"], 9), r["text"]))
    seen, kept = set(), []
    for r in rows:
        k = (r["text"], r["category"])
        if k not in seen:
            seen.add(k)
            kept.append(r)
    log.p(f"4. Удалены точные дубликаты: {len(rows)} -> {len(kept)} (убрано {len(rows) - len(kept)})")
    steps.append(("дубликаты", len(kept)))
    rows = kept

    # 5. противоречия
    resolved = {}
    res_path = ROOT / "data/conflicts_resolved.csv"
    if res_path.exists():
        for r in read_csv(res_path):
            if r.get("category") in CATEGORIES:
                resolved[r["text"].strip()] = r["category"]
    by_text = defaultdict(list)
    for r in rows:
        by_text[r["text"]].append(r)
    conflicts = {t: v for t, v in by_text.items() if len({x["category"] for x in v}) > 1}
    kept, review, n_resolved = [], [], 0
    for t, v in by_text.items():
        if t not in conflicts:
            kept += v
        elif t in resolved:
            kept.append(next(x for x in v if x["category"] == resolved[t]) if any(x["category"] == resolved[t] for x in v)
                        else {**v[0], "category": resolved[t]})
            n_resolved += 1
        else:
            review.append([t, " | ".join(sorted({x["category"] for x in v})), " | ".join(x["source"] for x in v)])
    log.p(f"5. Противоречия (один текст - разные категории): найдено {len(conflicts)}, "
          f"решено вручную {n_resolved}, убрано нерешённых {len(review)}; {len(rows)} -> {len(kept)}")
    if review:
        write_csv(ROOT / "data/conflicts_to_review.csv", ["text", "categories", "sources"], review)
        log.p("   Нерешённые -> data/conflicts_to_review.csv. Впишите решение в data/conflicts_resolved.csv "
              "(колонки text,category) и запустите скрипт снова.")
    steps.append(("противоречия", len(kept)))
    rows = kept

    # 6. доля synthetic
    if a.max_synthetic_share is not None:
        syn = [r for r in rows if r["source"] == "synthetic"]
        non = [r for r in rows if r["source"] != "synthetic"]
        max_syn = int(a.max_synthetic_share / (1 - a.max_synthetic_share) * len(non))
        if len(syn) > max_syn:
            syn.sort(key=lambda r: r["text"])
            rng_s = random.Random(a.seed)
            rng_s.shuffle(syn)
            new = non + syn[:max_syn]
            log.p(f"6. Ограничена доля synthetic <= {a.max_synthetic_share:.0%}: {len(rows)} -> {len(new)}")
            rows = new
        else:
            log.p(f"6. Ограничение synthetic не потребовалось (доля уже <= {a.max_synthetic_share:.0%})")
        steps.append(("лимит synthetic", len(rows)))
    log.p("")

    # ---------------- примеры до -> после
    log.p("10 ПРИМЕРОВ «ДО -> ПОСЛЕ»")
    log.p("-" * 60)
    ex_rng = random.Random(a.seed)
    examples = ex_rng.sample(changed, min(10, len(changed)))
    for before, after in examples:
        log.p(f"  {before!r}  ->  {after!r}")
    log.p("")

    # ---------------- разбиение
    rows.sort(key=lambda r: r["text"])
    if a.add_to_train and test_p.exists():
        old = {n: read_csv(p) for n, p in (("train", train_p), ("val", val_p), ("test", test_p))}
        # compare normalized text, so "59к" already in the sets is not added again as "59k"
        known = {" ".join(clean(r["text"])) for part in old.values() for r in part}
        new_rows = [r for r in rows if r["text"] not in known]
        train = [{"text": r["text"], "category": r["category"]} for r in old["train"]] + new_rows
        val, test = old["val"], old["test"]
        log.p("РЕЖИМ --add-to-train: val и test НЕ менялись, новые строки добавлены только в train")
        log.p(f"  новых строк в train: {len(new_rows)}; пропущено (уже были в наборах): {len(rows) - len(new_rows)}")
    else:
        train, val, test = stratified_split(rows, rng, a.val_frac, a.test_frac)

    # ---------------- проверки
    T = {n: {r["text"] for r in p} for n, p in (("train", train), ("val", val), ("test", test))}
    overlap = {k: len(T[x] & T[y]) for k, (x, y) in
               {"train∩val": ("train", "val"), "train∩test": ("train", "test"), "val∩test": ("val", "test")}.items()}
    assert not any(overlap.values()), f"Пересечение наборов: {overlap}"
    src_of = {r["text"]: r["source"] for r in rows}
    key = lambda t: " ".join(clean(t))           # "59к" and "59k" are the same row
    src_of.update({key(t): v for t, v in list(src_of.items())})
    train_nd = {nodigits(t) for t in T["train"]}
    near = sum(1 for t in T["test"] if nodigits(t) in train_nd)

    log.p("РАЗБИЕНИЕ")
    log.p("-" * 60)
    total = len(train) + len(val) + len(test)
    for name, part in (("train", train), ("val", val), ("test", test)):
        log.p(f"  {name}: {len(part)} ({len(part) / total:.1%})")
    log.p("")
    log.p(f"  {'категория':<15}{'train':>7}{'val':>6}{'test':>6}{'всего':>7}")
    ct = {n: Counter(r["category"] for r in p) for n, p in (("train", train), ("val", val), ("test", test))}
    for c in CATEGORIES:
        log.p(f"  {c:<15}{ct['train'][c]:>7}{ct['val'][c]:>6}{ct['test'][c]:>6}"
              f"{ct['train'][c] + ct['val'][c] + ct['test'][c]:>7}")
    log.p("")
    log.p("ПРОВЕРКИ")
    log.p("-" * 60)
    log.p(f"  Пересечения по очищенному тексту: {overlap}  -> OK (должно быть 0)")
    log.p(f"  В test есть все 6 категорий: {all(ct['test'][c] >= 1 for c in CATEGORIES)}")
    log.p(f"  Почти-дубликаты (тот же текст без цифр) между train и test: {near} из {len(T['test'])} строк test "
          f"({near / max(1, len(T['test'])):.0%}) - сумма отличается, слово то же. Чем больше synthetic, тем выше эта доля.")

    warnings = []
    cat_tot = Counter(r["category"] for r in train + val + test)
    src_tot = Counter(src_of.get(key(r["text"]), "unknown") for r in train + val + test)
    if total < 900:
        warnings.append(f"всего {total} примеров, цель - не менее 900")
    low = [c for c in CATEGORIES if cat_tot[c] < 120]
    if low:
        warnings.append(f"меньше 120 примеров в категориях: {', '.join(low)}")
    syn_share = src_tot.get("synthetic", 0) / max(1, total)
    if syn_share > 1 / 3:
        warnings.append(f"доля synthetic {syn_share:.0%} > 33%. Добавьте реальные данные (own/survey)")
    if src_tot.get("own", 0) + src_tot.get("survey", 0) == 0:
        warnings.append("в данных нет ни одной реальной строки (own/survey) - это только стартовый набор")
    if "ЗАПАСНАЯ" in CLEAN_IMPL:
        warnings.append("использована запасная clean(); пересоздайте файлы с настоящим smartspend/text.py")
    log.p("")
    log.p("ПРЕДУПРЕЖДЕНИЯ (что ещё не выполнено по требованиям)")
    log.p("-" * 60)
    for w in warnings or ["нет"]:
        log.p(f"  ! {w}" if warnings else f"  {w}")

    # ---------------- запись
    cols = ["text", "category"]
    write_csv(train_p, cols, [[r["text"], r["category"]] for r in train])
    write_csv(val_p, cols, [[r["text"], r["category"]] for r in val])
    write_csv(test_p, cols, [[r["text"], r["category"]] for r in test])
    all_rows = []
    for name, part in (("train", train), ("val", val), ("test", test)):
        for r in part:
            all_rows.append([r["text"], r["category"], src_of.get(key(r["text"]), "unknown"), name])
    write_csv(out_dir / "all_with_source.csv", ["text", "category", "source", "split"], all_rows)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(log.lines) + "\n", encoding="utf-8")
    print(f"\nГотово: {train_p.relative_to(ROOT)}, {val_p.relative_to(ROOT)}, {test_p.relative_to(ROOT)}, "
          f"{report_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

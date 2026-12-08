"""Собирает data/raw/expenses_raw.csv (text,category,source) из:
  ai_written : фразы из seed_phrases.py + разные форматы суммы (15000, 15k, 15 000, 15к, без суммы)
  synthetic  : слово + модификатор + сумма + опечатки по шаблонам (не больше трети файла)
  own/survey : data/raw/own.csv и data/raw/survey.csv (text,category), если они есть
Запуск: python scripts/build_raw.py"""
import csv
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from seed_phrases import PHRASES  # noqa: E402
from smartspend import CATEGORIES  # noqa: E402

AMOUNTS = [3, 5, 7, 8, 10, 12, 15, 18, 20, 25, 30, 40, 45, 60, 80, 100, 150]
MODS = ["", "", "", "вчера", "сегодня", "в центре", "с друзьями", "online", "срочно", "утром", "вечером",
        "для дома", "yana", "bugun", "today", "again"]
SYN_WORDS = {  # короткие слова для шаблонов (меньше, чем в seed_phrases)
    "Food": "обед ужин кофе чай пицца бургер хлеб молоко мясо овощи кафе плов сок продукты lunch coffee food ovqat",
    "Transport": "такси метро автобус бензин проезд билет парковка поезд taxi bus fuel uber yo'l",
    "Study": "книга учебник курс тетрадь репетитор лекция экзамен печать book course exam kitob",
    "Health": "аптека лекарство врач таблетки стоматолог витамины массаж doctor pharmacy dori shifokor",
    "Entertainment": "кино игра концерт подписка боулинг театр квест netflix cinema game kino",
    "Other": "подарок одежда телефон интернет аренда стрижка цветы штраф gift clothes rent haircut",
}


def fmt_amount(rng):
    n = rng.choice(AMOUNTS)
    return rng.choice([f"{n}000", f"{n}k", f"{n}к", f"{n} 000", f"{n}000", f"{n}000"])


def typo(w, rng):
    if len(w) < 4:
        return w
    i = rng.randrange(1, len(w) - 1)
    return rng.choice([w[:i] + w[i + 1:], w[:i] + w[i + 1] + w[i] + w[i + 2:] if i + 2 < len(w) else w, w[:i] + w[i] + w[i:]])


def with_amount(phrase, rng):
    if rng.random() < 0.15:
        return phrase
    a = fmt_amount(rng)
    text = f"{a} {phrase}" if rng.random() < 0.2 else f"{phrase} {a}"
    return messy(text, rng)


def messy(text, rng):
    """Как люди пишут на самом деле: заглавные, лишние пробелы и знаки."""
    r = rng.random()
    if r < 0.08:
        return text.capitalize()
    if r < 0.14:
        return text + rng.choice(["!", ".", "!!", " ??"])
    if r < 0.18:
        return "  " + text.replace(" ", "  ", 1)
    if r < 0.21:
        return text.upper()
    return text


def main():
    rng = random.Random(2024)
    rows = []
    for cat in CATEGORIES:
        for p in PHRASES[cat].split("|"):
            for _ in range(3):
                rows.append((with_amount(p.strip(), rng), cat, "ai_written"))
    n_ai = len(rows)
    n_syn = int(n_ai * 0.38 / 6) * 6 // 6 * 6  # ~ <= трети итогового файла
    per_cat = n_syn // 6
    for cat in CATEGORIES:
        words = SYN_WORDS[cat].split()
        for _ in range(per_cat):
            w = rng.choice(words)
            if rng.random() < 0.25:
                w = typo(w, rng)
            parts = [w, rng.choice(MODS)]
            if rng.random() < 0.15:
                parts.append(rng.choice(rng.choice(list(SYN_WORDS.values())).split()))
            rows.append((with_amount(" ".join(p for p in parts if p), rng), cat, "synthetic"))
    for src in ("own", "survey"):
        f = ROOT / "data" / "raw" / f"{src}.csv"
        if f.exists():
            with open(f, encoding="utf-8", newline="") as fh:
                rows += [(r["text"], r["category"], src) for r in csv.DictReader(fh)]
            print("добавлено из", f.name)
    out = ROOT / "data" / "raw" / "expenses_raw.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["text", "category", "source"])
        w.writerows(rows)
    syn = sum(r[2] == "synthetic" for r in rows)
    print(f"{len(rows)} строк в {out.name}, synthetic: {syn} ({syn / len(rows):.0%})")


if __name__ == "__main__":
    main()

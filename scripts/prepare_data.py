"""Готовит данные: (1) если нет data/raw/expenses_raw.csv, генерирует СИНТЕТИЧЕСКИЙ
стартовый набор по шаблонам; (2) чистит, убирает дубли, делит на train/val/test (70/15/15)
по группам одинаковых очищенных текстов, чтобы test не пересекался с train."""
import csv
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from smartspend import CATEGORIES  # noqa: E402
from smartspend.text import clean  # noqa: E402

ITEMS = {
    "Food": "обед ужин завтрак кофе чай пицца бургер шаурма хлеб молоко мясо овощи фрукты продукты кафе ресторан плов самса лагман десерт торт сок вода food lunch dinner coffee pizza burger snacks groceries ovqat non".split(),
    "Transport": "такси метро автобус бензин проезд билет маршрутка парковка поезд самолёт каршеринг заправка taxi bus metro fuel uber train parking ticket yandex yo'l benzin".split(),
    "Study": "книга учебник курс университет тетрадь ручка репетитор лекция экзамен принтер канцелярия семинар олимпиада book course tuition textbook exam notebook printer kitob kurs".split(),
    "Health": "аптека лекарство врач таблетки стоматолог анализы витамины массаж больница очки прививка pharmacy doctor medicine dentist vitamins clinic dori shifokor".split(),
    "Entertainment": "кино игра концерт подписка боулинг театр квест нетфликс клуб парк музей аттракционы стрим cinema game concert netflix spotify bowling theatre museum kino o'yin".split(),
    "Other": "подарок одежда телефон интернет аренда ремонт стрижка цветы налог штраф банк обувь связь коммуналка gift clothes phone rent haircut repair bank fine flowers kiyim".split(),
}
MODS = ["", "", "", "для дома", "вчера", "в центре", "с друзьями", "online", "срочно", "утром", "вечером", "в городе", "weekly", "дешёвый", "большой", "новый"]


def typo(w, rng):
    if len(w) < 4:
        return w
    i = rng.randrange(1, len(w) - 1)
    return rng.choice([w[:i] + w[i + 1:], w[:i] + w[i + 1] + w[i] + w[i + 2:] if i + 2 < len(w) else w])


def generate(path, n_per_cat=140, seed=7):
    rng = random.Random(seed)
    rows = []
    for cat in CATEGORIES:
        for _ in range(n_per_cat):
            item = rng.choice(ITEMS[cat])
            if rng.random() < 0.12:
                item = typo(item, rng)
            parts = [item, rng.choice(MODS)]
            if rng.random() < 0.25:  # слово из чужой категории: шум
                parts.append(rng.choice(ITEMS[rng.choice(CATEGORIES)]))
            amount = str(rng.choice([5, 8, 10, 12, 15, 20, 25, 30, 45, 60, 100]) * 1000)
            text = " ".join(p for p in parts if p)
            text = rng.choice([f"{text} {amount}", f"{amount} {text}", f"{text} {amount}"])
            rows.append((text, cat))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["text", "category"])
        w.writerows(rows)


def write(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["text", "category"])
        w.writerows(rows)


def main():
    raw = ROOT / "data" / "raw" / "expenses_raw.csv"
    if not raw.exists():
        generate(raw)
        print("Создан синтетический", raw)
    with open(raw, encoding="utf-8", newline="") as f:
        rows = [(r["text"].strip(), r["category"]) for r in csv.DictReader(f)]
    seen, clean_rows, dropped = set(), [], 0
    for text, cat in rows:
        key = (tuple(clean(text)), cat)
        if cat not in CATEGORIES or not key[0] or key in seen:
            dropped += 1
            continue
        seen.add(key)
        clean_rows.append((text, cat))
    groups = defaultdict(list)
    for r in clean_rows:
        groups[tuple(clean(r[0]))].append(r)
    keys = sorted(groups)
    random.Random(42).shuffle(keys)
    n = len(keys)
    cut = {"train": keys[: int(.7 * n)], "val": keys[int(.7 * n): int(.85 * n)], "test": keys[int(.85 * n):]}
    out = ROOT / "data" / "processed"
    out.mkdir(parents=True, exist_ok=True)
    for name, ks in cut.items():
        write(out / f"{name}.csv", [r for k in ks for r in groups[k]])
        print(name, sum(len(groups[k]) for k in ks))
    print(f"Всего {len(rows)}, отброшено (дубли/пустые/неверные категории): {dropped}")
    print("Примеры до → после очистки:")
    for text, _ in rows[:5]:
        print(f"  {text!r} → {clean(text)}")


if __name__ == "__main__":
    main()

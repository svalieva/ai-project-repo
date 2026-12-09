#!/usr/bin/env python3
"""Стартовый набор для data/raw/expenses_raw.csv.

ВАЖНО (честность данных):
  * source=ai_draft  - примеры, придуманные ИИ-ассистентом (Claude) вручную, не реальные расходы.
  * source=synthetic - примеры, сгенерированные этим скриптом из шаблонов (слово + сумма + опечатки).
Это ЗАГЛУШКА, чтобы команда могла начать работу (этап 1). Реальные данные (source=own, source=survey)
нужно добавить отдельно и дописать в тот же CSV. Не помечайте придуманные строки как own/survey.

Запуск:  python scripts/make_starter_data.py            (перезапишет data/raw/expenses_raw.csv)
         python scripts/make_starter_data.py --append   (добавит только новые строки, не трогая ваши)
"""
import argparse
import csv
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CATEGORIES = ["Food", "Transport", "Study", "Health", "Entertainment", "Other"]

# ---------------------------------------------------------------- ai_draft
AI_DRAFT = {
    "Food": [
        "обед в столовой 25000", "кофе перед парой 18к", "продукты в Корзинке 134 000", "samsa 8000",
        "ужин в кафе 85к", "лагман 32000", "plov 40 000", "нон 4000", "суши доставка 120000",
        "latte starbucks 35000", "bozordan meva 60 ming", "kebab 30000", "burger king 55 000",
        "вода и сок 9000", "чай с лимоном 7к", "шаурма", "pizza 90000", "завтрак в кафе 28к",
        "milk and bread 14000", "ovqat 25000", "tushlik 30 ming", "go’sht 150000", "non va sut 12000",
        "чипсы и шоколадка 11к", "coffee to go 22000", "мороженое 9 000", "ужин с друзьями в ресторане 300к",
        "yandex eda 75000", "манты 35к", "kofe 15000", "fruits at bazaar 45k", "обед 30к",
        "kechki ovqat uyda uchun maxsulot 98000", "тандыр самса 3 шт 21000", "grocery shopping 210k",
        "кофэ с собой 17000",
    ],
    "Transport": [
        "такси 15000", "taksi 12 ming", "yandex go 18к", "метро 1400", "автобус 2000", "bus 1500",
        "бензин 200000", "benzin 150k", "заправка АИ-92 250 000", "парковка 5000", "мойка машины 30к",
        "uber 25000", "проезд 1400", "маршрутка 3000", "marshrutka 2500", "пополнил карту на метро 20000",
        "yoqilg’i 180000", "метан 60 000", "газ в машину 50к", "такси домой 22к", "taksi universitetga 14000",
        "ремонт колеса 40к", "шиномонтаж 50000", "замена масла в машине 200к", "avto moyka 25000",
        "avtobus 1700", "самокат аренда 7000", "яндекс такси ночью 30 000", "проездной на месяц 150000",
        "metro kartasini to‘ldirish 20 ming", "taxi to airport 60k", "тролейбус 1500", "petrol 180k",
        "электричка до Чирчика 6000", "yo'l kira 3000", "каршеринг 45к",
    ],
    "Study": [
        "книга по питону 95000", "kitob 45 ming", "печать курсовой 12к", "ксерокс 3000",
        "ручки и тетради 18000", "курсы английского 600к", "IELTS exam 3 000 000", "репетитор по математике 100000",
        "coursera 200k", "канцелярия 15 000", "печать диплома 40000", "контракт универ 5 000 000",
        "ingliz tili kursi 400000", "lecture notes print 8000", "учебник по физике 70к", "kopiya 2000",
        "переплёт 10к", "udemy course 150k", "ruchka daftar 10000", "bosma 5000", "взнос за олимпиаду 50к",
        "экзамен TOEFL", "курс по SQL 300000", "calculator for exam 85k", "tarjima kitobi 60000",
        "распечатка лекций 6000", "учебные материалы 25к", "textbook 120k", "kontrakt to‘lovi 4 500 000",
        "printing slides 7k", "словарь 40000", "kurs ishini chop etish 15 ming", "тетрадь 5000",
        "маркеры для доски 20к", "math tutor 150k", "репетитор англ 120к",
    ],
    "Health": [
        "аптека 35000", "dori 20 ming", "витамины 90к", "врач 150000", "стоматолог 300к",
        "анализы крови 80 000", "спортзал абонемент 250000", "fitnes 300k", "массаж 120к",
        "pharmacy paracetamol 5000", "антибиотики 48000", "капли для глаз 25к", "shifokor 100000",
        "tish davolash 400k", "зал 200к", "бассейн 80000", "yoga class 70000", "контактные линзы 150к",
        "очки для зрения 350000", "vaccine 90k", "dorixona 45000", "таблетки от головы 12000",
        "gym membership 280k", "приём терапевта 90к", "УЗИ 130000", "x-ray 60k", "vitaminlar 70 ming",
        "анализы 55 000", "поликлиника 40000", "термометр 30к", "ko‘z tomchisi 28000", "dentist 350k",
        "лекарства для бабушки 85к", "trener 200 ming", "пластырь и бинт 9000",
    ],
    "Entertainment": [
        "кино 40000", "kino 35 ming", "netflix 60k", "steam игра 150000", "spotify 35000",
        "караоке с друзьями 120к", "боулинг 80 000", "концерт 250000", "билеты на концерт 300к",
        "поездка на Чимган 200к", "trip to Samarkand 400k", "playstation club 30000", "игровой клуб 20к",
        "квест комната 60000", "парк аттракционов 50000", "youtube premium 25к", "в театр 70000",
        "музей 20000", "tungi klub 100 ming", "camping trip 180000", "каток 30к", "paintball 90000",
        "донат в mobile legends 50000", "PUBG UC 100k", "kinoga bordik 30 ming", "стендап билет 90к",
        "выставка 25000", "movie tickets 80k", "Chimyonga sayohat 150000", "лазертаг 60к", "bowling 70k",
        "konsert chiptasi 200 ming", "настолки с друзьями 40000", "поездка на озеро 120к", "аквапарк 90000",
        "игра в steam 99000",
    ],
    "Other": [
        "одежда 250000", "kiyim 200k", "кроссовки 600к", "аренда 1500000", "коммуналка 300000",
        "интернет 90000", "связь 25000", "пополнил телефон 20к", "парикмахер 60000", "подарок маме 200к",
        "sovg’a 150 ming", "косметика 120000", "ремонт телефона 150к", "перевод другу 100000",
        "чехол на телефон 40000", "сумка 300k", "долг отдал 50000", "sadaqa 20000", "donation 50k",
        "платёж по кредиту 500к", "страховка 100к", "стрижка 40000", "разное 20к", "misc 15000",
        "unknown payment 10000", "zaryadka 35000", "наушники 180к", "ucell 15000", "beeline 20k",
        "духи 250 000", "ijara 1 200 000", "kommunal to‘lov 280 ming", "куртка зимняя 700к", "цветы 80000",
        "mebel 900k", "химчистка 45к",
    ],
}

# ---------------------------------------------------------------- synthetic vocab
VOCAB = {
    "Food": {
        "ru": ["обед", "ужин", "завтрак", "кофе", "чай", "продукты", "хлеб", "молоко", "плов", "лагман", "самса",
               "шаурма", "пицца", "бургер", "суши", "доставка еды", "столовая", "кафе", "ресторан", "фрукты",
               "овощи", "мясо", "сок", "вода", "перекус", "шоколад", "мороженое", "манты", "шашлык", "лепёшки",
               "торт", "макароны", "яйца", "сыр", "курица", "рис", "сахар", "сливочное масло"],
        "uz": ["tushlik", "kechki ovqat", "nonushta", "kofe", "choy", "maxsulot", "non", "sut", "osh", "lag'mon",
               "somsa", "shawarma", "pitsa", "burger", "sushi", "ovqat", "oshxona", "kafe", "restoran", "meva",
               "sabzavot", "go'sht", "sok", "suv", "shirinlik", "muzqaymoq", "manti", "shashlik", "tort", "tuxum",
               "pishloq", "tovuq", "guruch", "qand"],
        "en": ["lunch", "dinner", "breakfast", "coffee", "tea", "groceries", "bread", "milk", "pizza", "burger",
               "sushi", "snack", "fast food", "cafe", "restaurant", "fruit", "vegetables", "meat", "juice", "water",
               "chocolate", "ice cream", "kebab", "sandwich", "cake", "pasta", "eggs", "cheese", "chicken", "rice",
               "takeaway"],
    },
    "Transport": {
        "ru": ["такси", "метро", "автобус", "маршрутка", "бензин", "заправка", "парковка", "мойка машины", "проезд",
               "яндекс такси", "электричка", "самокат", "газ в машину", "метан", "шиномонтаж", "замена масла в машине",
               "штраф за парковку", "проездной", "каршеринг", "билет на метро", "такси домой", "такси в универ",
               "троллейбус", "ремонт колеса"],
        "uz": ["taksi", "metro", "avtobus", "marshrutka", "benzin", "yoqilg'i", "zapravka", "parkovka", "moyka",
               "yo'l haqi", "yandex taksi", "elektrichka", "samokat", "metan", "gaz", "shinomontaj",
               "moy almashtirish", "avto ta'mir", "yo'l kira", "universitetga taksi", "uyga taksi", "trolleybus",
               "karshering"],
        "en": ["taxi", "uber", "bus", "metro", "subway", "fuel", "gas station", "petrol", "parking", "car wash",
               "bus ticket", "metro card", "train commute", "scooter rental", "carsharing", "tire repair",
               "oil change", "ride home", "ride to uni", "commute", "tram", "highway toll"],
    },
    "Study": {
        "ru": ["книга", "учебник", "тетради", "ручки", "канцелярия", "печать", "ксерокс", "курсы английского",
               "курс по питону", "репетитор", "контракт за учёбу", "экзамен", "IELTS", "переплёт", "курсовая печать",
               "лекции распечатка", "coursera", "udemy", "олимпиада взнос", "словарь", "калькулятор для экзамена",
               "папка для документов", "маркеры", "учебные материалы", "курс SQL", "подготовка к TOEFL",
               "лабораторная печать"],
        "uz": ["kitob", "darslik", "daftar", "ruchka", "kantselyariya", "bosma", "kserokopiya", "ingliz tili kursi",
               "python kursi", "repetitor", "kontrakt to'lovi", "imtihon", "ielts", "muqova", "kurs ishi chop etish",
               "ma'ruza chop", "coursera", "udemy", "olimpiada to'lovi", "lug'at", "kalkulyator", "papka", "marker",
               "o'quv materiallari", "sql kursi", "toefl tayyorgarlik"],
        "en": ["book", "textbook", "notebooks", "pens", "stationery", "printing", "photocopy", "english course",
               "python course", "tutor", "tuition payment", "exam fee", "ielts", "binding", "thesis printing",
               "lecture notes print", "coursera", "udemy", "olympiad fee", "dictionary", "exam calculator", "folder",
               "markers", "study materials", "sql course", "toefl prep", "lab report printing"],
    },
    "Health": {
        "ru": ["аптека", "лекарства", "витамины", "врач", "стоматолог", "анализы", "спортзал", "фитнес", "массаж",
               "бассейн", "йога", "антибиотики", "капли для глаз", "контактные линзы", "очки для зрения", "прививка",
               "поликлиника", "приём терапевта", "УЗИ", "рентген", "градусник", "таблетки от головы", "пластырь",
               "абонемент в зал", "тренер", "пробиотики"],
        "uz": ["dorixona", "dori", "vitamin", "shifokor", "stomatolog", "tahlil", "sport zal", "fitnes", "massaj",
               "basseyn", "yoga", "antibiotik", "ko'z tomchisi", "kontakt linza", "ko'zoynak", "emlash",
               "poliklinika", "terapevt qabuli", "uzi", "rentgen", "termometr", "bosh og'rig'i tabletka", "plaster",
               "zalga abonement", "trener", "probiotik"],
        "en": ["pharmacy", "medicine", "vitamins", "doctor", "dentist", "blood test", "gym", "fitness", "massage",
               "swimming pool", "yoga", "antibiotics", "eye drops", "contact lenses", "glasses", "vaccine", "clinic",
               "therapist visit", "ultrasound", "x-ray", "thermometer", "painkillers", "band-aids",
               "gym membership", "personal trainer", "probiotics"],
    },
    "Entertainment": {
        "ru": ["кино", "нетфликс", "стим игра", "спотифай", "караоке", "боулинг", "концерт", "билет на концерт",
               "театр", "музей", "квест", "аттракционы", "игровой клуб", "плейстейшн клуб", "каток", "пейнтбол",
               "поездка на Чимган", "поездка в Самарканд", "поездка на озеро", "кемпинг", "донат в игру",
               "подписка на ютуб", "ночной клуб", "вечеринка", "настолки", "билет в кино", "парк развлечений",
               "стендап", "выставка"],
        "uz": ["kino", "netflix", "steam o'yin", "spotify", "karaoke", "bouling", "konsert", "konsert chiptasi",
               "teatr", "muzey", "kvest", "attraksion", "o'yin klubi", "playstation klub", "konki maydoni",
               "paintbol", "Chimyonga sayohat", "Samarqandga sayohat", "ko'lga sayohat", "kemping", "o'yin donat",
               "youtube obuna", "tungi klub", "bazm", "stol o'yinlari", "kinoga chipta", "istirohat bog'i",
               "stendap", "ko'rgazma"],
        "en": ["movie", "cinema", "netflix", "steam game", "spotify", "karaoke", "bowling", "concert",
               "concert ticket", "theater", "museum", "escape room", "amusement park", "gaming club",
               "playstation club", "ice rink", "paintball", "trip to Chimgan", "trip to Samarkand", "lake trip",
               "camping", "game donation", "youtube premium", "night club", "party", "board games", "movie ticket",
               "stand-up show", "exhibition"],
    },
    "Other": {
        "ru": ["одежда", "кроссовки", "куртка", "аренда", "коммуналка", "интернет", "связь", "пополнение телефона",
               "парикмахер", "стрижка", "подарок", "косметика", "ремонт телефона", "чехол для телефона",
               "перевод другу", "долг", "садака", "пожертвование", "кредит", "страховка", "наушники", "зарядка",
               "сумка", "духи", "разное", "непонятный платёж", "сервисный сбор", "мебель", "постельное бельё",
               "лампа", "батарейки", "химчистка", "цветы"],
        "uz": ["kiyim", "krossovka", "kurtka", "ijara", "kommunal", "internet", "aloqa", "telefon hisobini to'ldirish",
               "sartarosh", "soch olish", "sovg'a", "kosmetika", "telefon ta'miri", "telefon g'ilofi",
               "do'stimga o'tkazma", "qarz", "sadaqa", "xayriya", "kredit", "sug'urta", "quloqchin", "zaryadka",
               "sumka", "atir", "turli xil", "tushunarsiz to'lov", "xizmat haqi", "mebel", "ko'rpa-to'shak", "lampa",
               "batareyka", "kimyoviy tozalash", "gul"],
        "en": ["clothes", "sneakers", "jacket", "rent", "utilities", "internet bill", "phone plan", "phone top up",
               "haircut", "barber", "gift", "cosmetics", "phone repair", "phone case", "transfer to friend", "debt",
               "charity", "donation", "loan payment", "insurance", "headphones", "charger", "bag", "perfume", "misc",
               "unknown payment", "service fee", "furniture", "bedding", "lamp", "batteries", "dry cleaning",
               "flowers"],
    },
}

AMOUNT_RANGE = {
    "Food": (3000, 200000), "Transport": (1400, 250000), "Study": (2000, 3000000),
    "Health": (5000, 500000), "Entertainment": (20000, 400000), "Other": (10000, 1500000),
}
LANG_W = [("ru", 0.45), ("uz", 0.30), ("en", 0.25)]
THOUSAND = {"ru": "тыс", "uz": "ming", "en": "k"}
CURRENCY = {"ru": "сум", "uz": "so'm", "en": "sum"}


def pick_amount(rng, cat):
    lo, hi = AMOUNT_RANGE[cat]
    v = int(round(rng.uniform(lo ** 0.5, hi ** 0.5) ** 2))      # больше мелких сумм
    step = 500 if v < 10000 else 1000 if v < 200000 else 10000
    return max(step, (v // step) * step)


def fmt_amount(rng, v, lang):
    r = rng.random()
    if v % 1000 != 0 or r < 0.40:
        return str(v)
    k = v // 1000
    if r < 0.60:
        return f"{v:,}".replace(",", " ")
    if r < 0.72:
        return f"{k}k"
    if r < 0.84:
        return f"{k}к"
    return f"{k} {THOUSAND[lang]}"


def typo(rng, w):
    if len(w) < 4 or rng.random() > 0.15:
        return w
    i = rng.randrange(1, len(w) - 1)
    kind = rng.choice(["swap", "drop", "dup"])
    if kind == "swap":
        return w[:i] + w[i + 1] + w[i] + w[i + 2:]
    if kind == "drop":
        return w[:i] + w[i + 1:]
    return w[:i] + w[i] + w[i:]


def make_one(rng, cat):
    lang = rng.choices([l for l, _ in LANG_W], [w for _, w in LANG_W])[0]
    word = typo(rng, rng.choice(VOCAB[cat][lang]))
    if rng.random() < 0.10:
        word = word.upper() if rng.random() < 0.3 else word.capitalize()
    if rng.random() < 0.12:
        return word                                              # без суммы
    amt = fmt_amount(rng, pick_amount(rng, cat), lang)
    if rng.random() < 0.08:
        amt += " " + CURRENCY[lang]
    return f"{word} {amt}" if rng.random() < 0.65 else f"{amt} {word}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data/raw/expenses_raw.csv"))
    ap.add_argument("--per-category", type=int, default=170, help="сколько synthetic на категорию")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--append", action="store_true", help="не перезаписывать, а добавить новые строки")
    a = ap.parse_args()

    rng = random.Random(a.seed)
    out = Path(a.out)
    rows, seen = [], set()
    if a.append and out.exists():
        with open(out, encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                rows.append((r["text"], r["category"], r["source"]))
                seen.add(r["text"].strip().lower())

    for cat in CATEGORIES:
        for t in AI_DRAFT[cat]:
            if t.strip().lower() not in seen:
                seen.add(t.strip().lower())
                rows.append((t, cat, "ai_draft"))
        n, tries = 0, 0
        while n < a.per_category and tries < 50000:
            tries += 1
            t = make_one(rng, cat)
            if t.strip().lower() in seen:
                continue
            seen.add(t.strip().lower())
            rows.append((t, cat, "synthetic"))
            n += 1

    rng.shuffle(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["text", "category", "source"])
        w.writerows(rows)
    print(f"Записано {len(rows)} строк -> {out}")


if __name__ == "__main__":
    main()

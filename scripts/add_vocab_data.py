"""Добавляет в TRAIN словарные примеры: все блюда/напитки/еда -> Food, лекарства/врачи/здоровье -> Health
(русский, узбекский, английский). Источник: ai_draft (придумано ИИ, не реальные траты).
Тест и val не меняются (заморозка). Запуск: python scripts/add_vocab_data.py (повторный запуск ничего не дублирует)."""
import csv
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from smartspend.text import clean, normalize  # noqa: E402

FOOD = {
    "ru": "борщ|суп|щи|солянка|харчо|уха|окрошка|пельмени|вареники|голубцы|котлета|котлеты|плов|лагман|манты|самса|шашлык|шаурма|бургер|"
          "чизбургер|пицца|паста|спагетти|макароны|гречка|рис|картошка|картошка фри|пюре|омлет|яичница|блины|оладьи|сырники|каша|овсянка|"
          "салат|оливье|цезарь|сэндвич|хот-дог|суши|роллы|лепёшка|хинкали|чебурек|беляш|пирожок|булочка|круассан|торт|пирожное|мороженое|"
          "шоколад|печенье|конфеты|чизкейк|тирамису|кофе|капучино|латте|эспрессо|чай|сок|компот|лимонад|кола|смузи|молочный коктейль|стейк|"
          "курица|колбаса|сосиски|бутерброд|шурпа|мампар|димлама|кебаб|наггетсы|крылышки|фастфуд|десерт|перекус|завтрак|обед|ужин|бизнес-ланч|"
          "хлеб|молоко|сыр|яйца|масло|мясо|рыба|овощи|фрукты|яблоки|бананы|продукты|вода|минералка|энергетик|пиво|йогурт|творог|кефир|варенье|мёд",
    "uz": "osh|palov|lagmon|manti|somsa|shashlik|shurva|mastava|norin|dimlama|chuchvara|non|patir|kabob|qovurma|tuxum|kotlet|pirog|tort|"
          "shirinlik|muzqaymoq|choy|qahva|sharbat|kola|limonad|lavash|xotdog|burger|pitsa|makaron|salat|sut|qatiq|suzma|kefir|halim|"
          "chak-chak|ovqat|tushlik|nonushta|kechki ovqat|taom|go'sht|baliq|sabzavot|meva|olma|banan|mahsulotlar|suv|pivo|yogurt|tvorog|"
          "asal|murabbo|fast food|shashlik non|kabob go'sht|xonim|hasip|sho'rva|bulochka|pirojniy|shokolad|pechenye|konfet",
    "en": "soup|salad|steak|burger|cheeseburger|pizza|pasta|spaghetti|noodles|rice|fries|sandwich|hot dog|sushi|ramen|tacos|burrito|pancakes|"
          "waffles|omelette|eggs|toast|bagel|croissant|cake|cupcake|donut|cookie|ice cream|chocolate|cheesecake|latte|cappuccino|espresso|"
          "coffee|tea|smoothie|milkshake|juice|soda|cola|lemonade|chicken wings|nuggets|kebab|shawarma|falafel|pilaf|dumplings|fried chicken|"
          "bbq|brunch|breakfast|lunch|dinner|snack|dessert|bread|milk|cheese|butter|meat|fish|vegetables|fruits|apples|bananas|groceries|"
          "water|beer|yogurt|honey|takeaway|fast food|pastry|muffin|sausage|bacon|salmon|curry|burger and fries",
}
HEALTH = {
    "ru": "таблетки|таблетка|лекарство|лекарства|витамины|антибиотик|обезболивающее|анальгин|парацетамол|ибупрофен|аспирин|нурофен|цитрамон|"
          "активированный уголь|сироп от кашля|капли в нос|капли для глаз|мазь|пластырь|бинт|йод|перекись|градусник|тонометр|медицинская маска|"
          "анализы|анализ крови|узи|мрт|рентген|флюорография|врач|приём врача|стоматолог|пломба|терапевт|педиатр|невролог|окулист|кардиолог|"
          "гинеколог|массаж|физиотерапия|капельница|прививка|больница|поликлиника|скорая|аптека|очки|линзы|бад|от температуры|от головной боли|"
          "от простуды|средство от аллергии|жаропонижающее|спрей для горла|леденцы от кашля|антисептик|аптечка|лечение зубов|психолог|тренер|абонемент в зал",
    "uz": "tabletka|tabletkalar|dori|dorilar|dorixona|apteka|vitamin|vitaminlar|shifokor|vrach|shifoxona|kasalxona|poliklinika|tish shifokori|"
          "tish davolash|ukol|sirop|malham|plastir|bint|termometr|tonometr|tahlil|qon tahlili|uzi|mrt|rentgen|massaj|ko'zoynak|linza|emlash|"
          "tez yordam|bosh og'rig'i dorisi|shamollash dorisi|antibiotik|og'riq qoldiruvchi|tomchi|burun tomchisi|yo'tal sirobi|isitma dorisi|"
          "allergiya dorisi|davolanish|davolash|davolanish uchun|kasal|og'riq|dori-darmon|vrachga borish|terapevt|psixolog",
    "en": "pills|tablets|medicine|medication|painkillers|ibuprofen|paracetamol|aspirin|antibiotics|vitamins|supplements|cough syrup|nasal spray|"
          "eye drops|ointment|band-aid|bandage|thermometer|blood pressure monitor|blood test|x-ray|mri|ultrasound|doctor visit|doctor|dentist|"
          "filling|therapist|eye doctor|physiotherapy|massage|vaccine|hospital|clinic|ambulance|pharmacy|glasses|contact lenses|first aid kit|"
          "face mask|allergy pills|fever medicine|throat spray|cold medicine|antiseptic|checkup|prescription|psychologist|gym membership",
}
PRE = {"ru": ["", "", "", "купил ", "заказал ", "в магазине "], "uz": ["", "", "", "sotib oldim ", "oldim "],
       "en": ["", "", "", "bought ", "ordered "]}
AMOUNTS = [3, 5, 7, 8, 10, 12, 15, 18, 20, 25, 30, 40, 45, 60, 80, 120, 150]


def amount(rng):
    n = rng.choice(AMOUNTS)
    return rng.choice([f"{n}000", f"{n}k", f"{n}к", f"{n} 000", f"{n}000"])


def main():
    D = ROOT / "data"
    with open(D / "processed" / "all_with_source.csv", encoding="utf-8", newline="") as f:
        allrows = list(csv.DictReader(f))
    exact = {r["text"] for r in allrows}
    by_key = {}
    for r in allrows:
        by_key.setdefault(tuple(clean(r["text"])), set()).add(r["category"])
    rng = random.Random(11)
    new, skipped = [], []
    for cat, groups in (("Food", FOOD), ("Health", HEALTH)):
        for lang, words in groups.items():
            for w in words.split("|"):
                key = tuple(clean(w))
                if key and by_key.get(key, {cat}) - {cat}:
                    skipped.append((w, sorted(by_key[key])))
                    continue
                for _ in range(3):
                    t = normalize(f"{rng.choice(PRE[lang])}{w} {amount(rng)}" if rng.random() > 0.15 else w)
                    if t and t not in exact and len(clean(t)) >= 1:
                        exact.add(t)
                        new.append((t, cat, "ai_draft"))
    if not new:
        print("Нечего добавлять (уже добавлено).")
        return
    for t, c, s in new:
        allrows.append({"text": t, "category": c, "source": s, "split": "train"})
    with open(D / "processed" / "all_with_source.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["text", "category", "source", "split"], lineterminator="\n")
        w.writeheader()
        w.writerows(allrows)
    with open(D / "processed" / "train.csv", "a", newline="", encoding="utf-8") as f:
        csv.writer(f, lineterminator="\n").writerows([(t, c) for t, c, _ in new])
    with open(D / "raw" / "expenses_raw.csv", "a", newline="", encoding="utf-8") as f:
        csv.writer(f, lineterminator="\n").writerows(new)
    print(f"Добавлено в train: {len(new)} строк (Food {sum(c == 'Food' for _, c, _ in new)}, Health {sum(c == 'Health' for _, c, _ in new)})")
    for w, cats in skipped:
        print(f"  пропущено (слово уже размечено как {cats}): {w}")


if __name__ == "__main__":
    main()

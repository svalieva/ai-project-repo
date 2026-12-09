#!/usr/bin/env python3
"""Статистика для слайдов (шаг 10) -> data/stats.md

Читает data/processed/all_with_source.csv (его создаёт prepare_data.py).
Язык определяется ПРИБЛИЗИТЕЛЬНО: кириллица = ru; латиница + узбекские слова/апострофы = uz; иначе en.
"""
import csv
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CATS = ["Food", "Transport", "Study", "Health", "Entertainment", "Other"]
UZ_WORDS = set("""tushlik kechki ovqat nonushta kofe choy maxsulot non sut osh somsa shawarma pitsa oshxona kafe meva
sabzavot suv shirinlik muzqaymoq tort tuxum pishloq tovuq guruch qand taksi avtobus marshrutka benzin zapravka parkovka
moyka yo'l haqi elektrichka samokat gaz shinomontaj kira uyga universitetga kitob darslik daftar ruchka kantselyariya
bosma kserokopiya kursi repetitor kontrakt imtihon muqova chop kurs ishi lug'at kalkulyator papka o'quv materiallari
dorixona dori shifokor tahlil zal massaj basseyn antibiotik tomchisi linza ko'zoynak emlash poliklinika qabuli tabletka
zalga abonement kino konsert chiptasi teatr muzey kvest attraksion o'yin klubi konki maydoni sayohat kemping obuna tungi
klub bazm stol o'yinlari kinoga chipta istirohat bog'i ko'rgazma kiyim krossovka kurtka ijara kommunal aloqa telefon
hisobini sartarosh soch olish sovg'a ta'miri g'ilofi qarz xayriya sug'urta quloqchin atir turli xil tushunarsiz to'lov
xizmat haqi mebel ko'rpa-to'shak batareyka kimyoviy tozalash gul ming va bordik uchun""".split())


def lang(t):
    t = re.sub(r"(?<=\d)\s?k\b", "", t, flags=re.I)      # «15k» - это сумма, а не английский
    cyr = bool(re.search(r"[а-яёА-ЯЁ]", t))
    lat = bool(re.search(r"[a-zA-Z]", t))
    if cyr and lat:
        return "mixed (ru+lat)"
    if cyr:
        return "ru"
    if lat:
        toks = set(re.findall(r"[a-z']+", t.lower()))
        return "uz" if (toks & UZ_WORDS or "'" in t) else "en"
    return "no letters"


def pct(c, n):
    return {k: f"{v} ({v / n:.1%})" for k, v in c.most_common()}


def main():
    with open(ROOT / "data/processed/all_with_source.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    n = len(rows)
    has_amount = sum(bool(re.search(r"\d", r["text"])) for r in rows)
    ch = [len(r["text"]) for r in rows]
    wd = [len(r["text"].split()) for r in rows]
    L = [
        "# Статистика датасета SmartSpend", "",
        f"**Всего строк:** {n}  (train {sum(r['split'] == 'train' for r in rows)}, "
        f"val {sum(r['split'] == 'val' for r in rows)}, test {sum(r['split'] == 'test' for r in rows)})", "",
        "## По категориям", "", "| Категория | Всего | Доля | train | val | test |", "|---|---|---|---|---|---|",
    ]
    for c in CATS:
        sub = [r for r in rows if r["category"] == c]
        s = Counter(r["split"] for r in sub)
        L.append(f"| {c} | {len(sub)} | {len(sub) / n:.1%} | {s['train']} | {s['val']} | {s['test']} |")
    L += ["", "## По источникам", "", "| Источник | Строк |", "|---|---|"]
    for k, v in pct(Counter(r["source"] for r in rows), n).items():
        L.append(f"| {k} | {v} |")
    L += ["", "## Длина текста (после очистки)", "",
          f"- в среднем {sum(ch) / n:.1f} символов и {sum(wd) / n:.2f} слова; минимум/максимум: {min(ch)}/{max(ch)} символов",
          f"- строк с числом (суммой): {has_amount} ({has_amount / n:.1%}); без суммы: {n - has_amount} ({1 - has_amount / n:.1%})",
          "", "## Языки (приблизительно, эвристикой)", "", "| Язык | Строк |", "|---|---|"]
    for k, v in pct(Counter(lang(r["text"]) for r in rows), n).items():
        L.append(f"| {k} | {v} |")
    (ROOT / "data/stats.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()

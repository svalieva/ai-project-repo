"""Очистка текста. Одна функция clean() и для обучения, и для приложения."""
import re

_APOS = "'ʻʼ’‘`"
_W = rf"[^\W\d_]+(?:[{_APOS}][^\W\d_]+)*"  # слово из букв любого языка, допускает o'yin
_WORD = re.compile(_W)
_NORM = re.compile(rf"{_W}|\d+k?")


def _prep(text):
    text = re.sub(f"[{_APOS}]", "'", (text or "").lower())
    text = re.sub(r"(?<=\d)[  ](?=\d{3}\b)", "", text)  # 15 000 -> 15000
    return re.sub(r"(?<=\d)\s*[kк]\b", "k", text)  # 15к / 15 k -> 15k


def clean(text):
    """'Такси 15000!' -> ['такси']. Список слов в нижнем регистре, без цифр и знаков;
    сумма вида 5k / 15к тоже отбрасывается."""
    return _WORD.findall(re.sub(r"(?<=\d)k\b", " ", _prep(text)))


def normalize(text):
    """Единый вид строки для датасета (числа сохраняются): 'Такси,  15 000!!' -> 'такси 15000'."""
    return " ".join(_NORM.findall(_prep(text)))

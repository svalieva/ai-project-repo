"""parse_amount: достаёт сумму из текста расхода."""
import re

_UNIT = r"(?:[kк]|ming|тыс|млн|mln)"
_NUM = re.compile(
    r"(?<![\w.,])(\d{1,3}(?:[ \u00a0,.]\d{3})+|\d+)(?:[.,](\d{1,2}))?"
    rf"(?:(?=\s*{_UNIT}(?![\w]))|(?!\w))", re.IGNORECASE)
_UNIT_AT = re.compile(rf"\s*({_UNIT})(?![\w])", re.IGNORECASE)
_MULT = {"k": 1e3, "к": 1e3, "ming": 1e3, "тыс": 1e3, "млн": 1e6, "mln": 1e6}
MAX_AMOUNT = 1e12


def parse_amount(text):
    """'такси 15000' -> 15000.0; '15 000', '15.000', '15,000' -> 15000.0; '12.5' -> 12.5; '5k'/'5к'/'5 ming'/'5 тыс' -> 5000.0; '2 млн' -> 2000000.0;
    нет суммы (или она абсурдно большая) -> None. Если чисел несколько, берётся последнее."""
    text = text or ""
    found = None
    for m in _NUM.finditer(text):
        whole = re.sub(r"[ \u00a0,.]", "", m.group(1))  # 15.000 / 15,000 / 15 000 = тысячи
        value = float(whole + ("." + m.group(2) if m.group(2) else ""))
        u = _UNIT_AT.match(text, m.end())
        if u:
            value *= _MULT[u.group(1).lower()]
        found = value if 0 < value <= MAX_AMOUNT else found
    return found

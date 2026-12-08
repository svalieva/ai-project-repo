"""parse_amount: достаёт сумму из текста расхода."""
import re

_NUM = re.compile(r"(?<![\w.,])(\d{1,3}(?:[  ,]\d{3})+|\d+)(?:[.,](\d{1,2}))?(?:(?=\s*[kк]\b)|(?!\w))")
_K = re.compile(r"\s*[kк]\b", re.IGNORECASE)


def parse_amount(text):
    """'такси 15000' -> 15000.0; '15 000' -> 15000.0; '5k' -> 5000.0; нет суммы -> None.
    Если чисел несколько, берётся последнее (обычно сумма стоит в конце)."""
    text = text or ""
    found = None
    for m in _NUM.finditer(text):
        whole = re.sub(r"[  ,]", "", m.group(1))
        value = float(whole + ("." + m.group(2) if m.group(2) else ""))
        if _K.match(text, m.end()):
            value *= 1000
        found = value
    return found

"""Общая логика ответа для сайта и Telegram-бота: проверка ввода, предсказание, сумма, неуверенность."""
from pathlib import Path

from .amount import parse_amount
from .model import THRESHOLD, load_model, predict
from .models import RulesModel
from .text import clean

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "model.pkl"
MAX_LEN = 200


def get_model(path=MODEL_PATH):
    """Модель грузится из файла один раз при старте. Если файла нет, простая заглушка на правилах."""
    if Path(path).exists():
        return load_model(path), False
    return RulesModel(), True


def analyze(model, text, threshold=THRESHOLD):
    """Словарь для интерфейса: либо {'error': ...}, либо результат predict + amount, uncertain, warning."""
    text = (text or "").strip()
    if not text:
        return {"error": "Введите текст расхода, например: «такси 15000»."}
    if len(text) > MAX_LEN:
        return {"error": f"Слишком длинный текст ({len(text)} символов). Максимум {MAX_LEN}."}
    words = clean(text)
    if not words:
        return {"error": "В тексте нет слов, только числа или символы. Опишите, на что потрачено."}
    res = predict(model, text)
    res["amount"] = parse_amount(text)
    res["uncertain"] = res["low_confidence"] if threshold == THRESHOLD else res["confidence"] < threshold
    vocab = getattr(model, "vocab", None)
    if vocab is not None and not any(w in vocab for w in words):
        res["warning"] = "Модель не знает этих слов, ответ может быть неточным."
        res["uncertain"] = True
    return res


def format_money(v):
    v = float(v)
    txt = f"{v:,.0f}" if v == int(v) else f"{v:,.2f}"
    return txt.replace(",", " ")


def format_pct(p):
    """Не показываем «100%» и «0%»: модель не бывает абсолютно уверена."""
    n = round(p * 100)
    return "99%+" if n >= 100 else "<1%" if n < 1 else f"{n}%"

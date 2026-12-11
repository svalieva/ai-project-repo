import csv
from pathlib import Path

import pytest

from smartspend import CATEGORIES
from smartspend.evaluate import evaluate
from smartspend.model import load_model, predict
from smartspend.text import clean, normalize

ROOT = Path(__file__).resolve().parent.parent


def test_clean_and_normalize():
    assert clean("Такси 15000!") == ["такси"]
    assert clean("yo'l haqi 5k") == ["yo'l", "haqi"]
    assert normalize("Такси,  15 000!!") == "такси 15000"
    assert normalize("кофе 15к") == "кофе 15k"


def test_evaluate():
    r = evaluate(["Food", "Food", "Other"], ["Food", "Other", "Other"])
    assert r["accuracy"] == pytest.approx(2 / 3)
    assert 0 < r["macro_f1"] < 1


def test_no_exact_overlap_between_splits():
    """Гарантия участницы 2: одинаковый текст не лежит в двух наборах (почти-дубликаты возможны)."""
    def keys(name):
        with open(ROOT / "data" / "processed" / f"{name}.csv", encoding="utf-8", newline="") as f:
            return {r["text"] for r in csv.DictReader(f)}
    tr, va, te = keys("train"), keys("val"), keys("test")
    assert not (tr & te) and not (tr & va) and not (va & te)


def test_saved_model_contract():
    m = load_model(ROOT / "models" / "model.pkl")
    r = predict(m, "такси 15000")
    assert r["category"] in CATEGORIES and len(r["top3"]) == 3
    assert 0 <= r["confidence"] <= 1 and r["top3"][0][0] == r["category"]


def test_predict_has_low_confidence_flag():
    m = load_model(ROOT / "models" / "model.pkl")
    r = predict(m, "asdfghjkl")
    assert set(r) == {"category", "confidence", "top3", "low_confidence"}
    assert r["low_confidence"] == (r["confidence"] < 0.5)
    assert predict(m, "asdfghjkl", threshold=0.0)["low_confidence"] is False

"""Прогон 15-20 вводов: ничего не должно падать (500)."""
import pytest

from app.app import create_app
from smartspend.amount import parse_amount
from smartspend.models import RulesModel

CASES = [
    "такси 15000", "обед в кафе 25 000", "аптека 8000", "кино 12000", "книга по python 45000",
    "taxi 5k", "lunch 12.50", "такс 15000", "обэд 7000", "dori 9000 uchun",  # опечатки / другие языки
    "", "   ", "12345", "!!! ???", "asdfghjkl qwerty",
    "а" * 201, "такси " * 40, "😀😀😀", "<script>alert(1)</script>", "такси\n15000",
]


@pytest.fixture
def client():
    return create_app(RulesModel(), True).test_client()


@pytest.mark.parametrize("text", CASES)
def test_no_crash(client, text):
    r = client.post("/", data={"text": text})
    assert r.status_code == 200


def test_normal(client):
    html = client.post("/", data={"text": "такси 15000"}).get_data(as_text=True)
    assert "Transport" in html and "15 000" in html


@pytest.mark.parametrize("text,msg", [("", "Введите"), ("12345", "только числа"), ("а" * 201, "длинный")])
def test_errors(client, text, msg):
    assert msg in client.post("/", data={"text": text}).get_data(as_text=True)


def test_unknown_words_uncertain(client):
    assert "Не уверена" in client.post("/", data={"text": "asdfghjkl qwerty"}).get_data(as_text=True)


def test_history(client):
    client.post("/", data={"text": "такси 15000"})
    html = client.post("/", data={"text": "аптека 8000"}).get_data(as_text=True)
    assert "Последние расходы" in html and "такси 15000" in html


def test_xss_escaped(client):
    html = client.post("/", data={"text": "<script>alert(1)</script>"}).get_data(as_text=True)
    assert "<script>alert" not in html


@pytest.mark.parametrize("t,v", [("такси 15000", 15000), ("15 000 обед", 15000), ("taxi 5k", 5000),
                                 ("lunch 12.50", 12.5), ("кофе", None), ("2 кофе 30000", 30000)])
def test_amount(t, v):
    assert parse_amount(t) == v

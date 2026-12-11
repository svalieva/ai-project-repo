"""Тесты бота на поддельном Telegram API: сеть и токен не нужны."""
import pytest

from bot.bot import handle_update, format_reply, run
from smartspend.analyze import analyze, get_model

MODEL, _ = get_model()


class FakeAPI:
    def __init__(self):
        self.sent = []

    def call(self, method, **p):
        self.sent.append((method, p))
        return {}

    def texts(self):
        return [p["text"] for m, p in self.sent if m == "sendMessage"]


def msg(text, chat=1, **extra):
    return {"update_id": 1, "message": {"chat": {"id": chat}, "text": text, **extra}}


def test_normal_message():
    api, st = FakeAPI(), {}
    handle_update(api, msg("такси 15000"), st, MODEL)
    t = api.texts()[0]
    assert "Transport" in t and "15 000" in t
    assert st[1][0]["category"] == "Transport"


def test_dot_thousands_example_from_brief():
    api = FakeAPI()
    handle_update(api, msg("taxi to university 15.000 sum"), {}, MODEL)
    assert "Transport" in api.texts()[0] and "15 000" in api.texts()[0]


@pytest.mark.parametrize("text", ["", "   ", "12345", "😀", "а" * 201, "<b>x</b>", "/unknown", "/start", "/history", "/stats", "/clear",
                                  "/help@SmartSpendBot", "asdfghjkl", "такси\n15000"])
def test_never_crashes(text):
    api = FakeAPI()
    handle_update(api, msg(text), {}, MODEL)
    assert api.texts()  # на любой ввод есть ответ


def test_non_text_message():
    api = FakeAPI()
    handle_update(api, {"update_id": 2, "message": {"chat": {"id": 1}, "photo": [{}]}}, {}, MODEL)
    assert "только текст" in api.texts()[0]


def test_uncertain_offers_buttons_and_manual_choice():
    api, st = FakeAPI(), {}
    handle_update(api, msg("asdfghjkl"), st, MODEL)
    m, params = api.sent[0]
    kb = params["reply_markup"]["inline_keyboard"][0]
    assert len(kb) == 3 and st[1][0]["uncertain"]
    chosen = kb[0]["callback_data"]
    cb = {"update_id": 3, "callback_query": {"id": "x", "data": chosen, "message": {"chat": {"id": 1}, "message_id": 5}}}
    handle_update(api, cb, st, MODEL)
    assert not st[1][0]["uncertain"] and st[1][0]["category"] == chosen.removeprefix("set:")


def test_stale_callback_is_safe():
    api = FakeAPI()
    cb = {"update_id": 3, "callback_query": {"id": "x", "data": "set:Food", "message": {"chat": {"id": 9}, "message_id": 5}}}
    handle_update(api, cb, {}, MODEL)
    assert api.sent[0][0] == "answerCallbackQuery"


def test_history_and_stats_and_chats_separate():
    api, st = FakeAPI(), {}
    handle_update(api, msg("такси 15000", chat=1), st, MODEL)
    handle_update(api, msg("такси 5000", chat=1), st, MODEL)
    handle_update(api, msg("кино 40000", chat=2), st, MODEL)
    handle_update(api, msg("/stats", chat=1), st, MODEL)
    assert "20 000" in api.texts()[-1] and "Entertainment" not in api.texts()[-1]
    handle_update(api, msg("/clear", chat=1), st, MODEL)
    assert st[1] == [] and len(st[2]) == 1


def test_history_limit():
    api, st = FakeAPI(), {}
    for i in range(15):
        handle_update(api, msg(f"такси {i + 1}000"), st, MODEL)
    assert len(st[1]) == 10


def test_run_survives_errors_and_stops_on_interrupt():
    calls = {"n": 0}

    class Flaky:
        def call(self, method, **p):
            if method == "getUpdates":
                calls["n"] += 1
                if calls["n"] == 1:
                    raise RuntimeError("network down")
                if calls["n"] == 2:
                    return [msg("такси 15000"), {"update_id": 7, "message": None}]
                raise KeyboardInterrupt
            return {}

    run(Flaky(), MODEL, sleep=lambda s: None)
    assert calls["n"] == 3

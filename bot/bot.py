"""SmartSpend: Telegram-бот. Пользователь пишет расход, бот отвечает категорией, уверенностью и суммой.
Модель грузится один раз при старте (models/model.pkl), обучения здесь нет.

Запуск:  TELEGRAM_BOT_TOKEN=<токен от @BotFather>  python bot/bot.py
Windows PowerShell:  $env:TELEGRAM_BOT_TOKEN="<токен>"; python bot\\bot.py
Токен берётся только из переменной окружения и нигде не печатается и не хранится в коде."""
import os
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from smartspend import CATEGORIES  # noqa: E402
from smartspend.analyze import MAX_LEN, analyze, format_money, format_pct, get_model  # noqa: E402

HISTORY_SIZE = 10
EMOJI = {"Food": "🍽", "Transport": "🚕", "Study": "📚", "Health": "💊", "Entertainment": "🎬", "Other": "📦"}

HELP = (
    "Я SmartSpend: пришлите расход одной строкой, и я определю категорию.\n\n"
    "Примеры: «такси 15000», «lunch 25k», «dori 8000», «taxi to university 15.000 sum».\n"
    "Категории: " + ", ".join(CATEGORIES) + ".\n\n"
    "Если я не уверена, предложу варианты кнопками, выберите верный.\n\n"
    "Команды:\n/history последние расходы\n/stats суммы по категориям\n/clear очистить историю\n/help эта справка"
)


class TelegramAPI:
    """Тонкая обёртка над Bot API (HTTPS, long polling)."""

    def __init__(self, token, timeout=40):
        self.base = f"https://api.telegram.org/bot{token}/"
        self.timeout = timeout

    def call(self, method, **params):
        r = requests.post(self.base + method, json=params, timeout=self.timeout)
        data = r.json()
        if not data.get("ok"):
            raise RuntimeError(f"Telegram API {method}: {data.get('description', r.status_code)}")
        return data["result"]


def format_reply(res):
    """Текст ответа и (для неуверенного ответа) список категорий для кнопок."""
    if "error" in res:
        return res["error"], None
    amount = f"\nСумма: {format_money(res['amount'])}" if res["amount"] is not None else "\nСумма: не найдена"
    top3 = ", ".join(f"{c} {format_pct(p)}" for c, p in res["top3"])
    if res["uncertain"]:
        note = f"\n{res['warning']}" if res.get("warning") else ""
        text = f"🤔 Не уверена. Возможные варианты: {top3}.{note}{amount}\n\nВыберите категорию вручную:"
        return text, [c for c, _ in res["top3"]]
    c = res["category"]
    others = ", ".join(f"{k} {format_pct(p)}" for k, p in res["top3"][1:])
    return f"{EMOJI[c]} {c}: {format_pct(res['confidence'])}{amount}\nДругие варианты: {others}", None


def history_text(entries):
    if not entries:
        return "Пока пусто. Пришлите расход, например «такси 15000»."
    lines = []
    for e in entries:
        cat = f"{e['category']}?" if e["uncertain"] else e["category"]
        amt = f" · {format_money(e['amount'])}" if e["amount"] is not None else ""
        lines.append(f"• {e['text']} → {cat}{amt}")
    return "Последние расходы:\n" + "\n".join(lines)


def stats_text(entries):
    totals, counts = {}, {}
    for e in entries:
        if e["uncertain"]:
            continue  # без подтверждённой категории не считаем
        counts[e["category"]] = counts.get(e["category"], 0) + 1
        if e["amount"] is not None:
            totals[e["category"]] = totals.get(e["category"], 0) + e["amount"]
    if not counts:
        return "Пока нечего считать."
    lines = [f"{EMOJI[c]} {c}: {format_money(totals.get(c, 0))} ({counts[c]} шт.)" for c in CATEGORIES if c in counts]
    return "Суммы по категориям (последние записи):\n" + "\n".join(lines)


def handle_update(api, update, state, model):
    """Обрабатывает одно обновление Telegram. state: {chat_id: [записи]}, хранится в памяти."""
    cb = update.get("callback_query")
    if cb:
        chat_id = cb["message"]["chat"]["id"]
        cat = (cb.get("data") or "").removeprefix("set:")
        entries = state.get(chat_id, [])
        target = next((e for e in entries if e["uncertain"]), None)
        if cat in CATEGORIES and target:
            target.update(category=cat, uncertain=False)
            api.call("answerCallbackQuery", callback_query_id=cb["id"], text=f"Записано: {cat}")
            api.call("editMessageReplyMarkup", chat_id=chat_id, message_id=cb["message"]["message_id"],
                     reply_markup={"inline_keyboard": []})
            api.call("sendMessage", chat_id=chat_id, text=f"{EMOJI[cat]} Записано в {cat}.")
        else:
            api.call("answerCallbackQuery", callback_query_id=cb["id"], text="Эта запись уже не актуальна.")
        return
    msg = update.get("message") or update.get("edited_message")
    if not msg:
        return
    chat_id = msg["chat"]["id"]
    text = msg.get("text")
    if text is None:
        api.call("sendMessage", chat_id=chat_id, text="Я понимаю только текст. Напишите расход словами, например «такси 15000».")
        return
    entries = state.setdefault(chat_id, [])
    if text.startswith("/"):
        cmd = text.split()[0].split("@")[0].lower()
        if cmd in ("/start", "/help"):
            reply = HELP
        elif cmd == "/history":
            reply = history_text(entries)
        elif cmd == "/stats":
            reply = stats_text(entries)
        elif cmd == "/clear":
            entries.clear()
            reply = "История очищена."
        else:
            reply = "Неизвестная команда. /help покажет, что я умею."
        api.call("sendMessage", chat_id=chat_id, text=reply)
        return
    res = analyze(model, text)
    print(f"Сообщение из чата {chat_id}: {text[:60]!r} -> {res.get('category') or res.get('error')}")
    reply, buttons = format_reply(res)
    if "error" not in res:
        entries.insert(0, {"text": text.strip()[:MAX_LEN], "category": res["category"], "amount": res["amount"],
                           "uncertain": res["uncertain"]})
        del entries[HISTORY_SIZE:]
    params = {"chat_id": chat_id, "text": reply}
    if buttons:
        params["reply_markup"] = {"inline_keyboard": [[{"text": f"{EMOJI[c]} {c}", "callback_data": f"set:{c}"} for c in buttons]]}
    api.call("sendMessage", **params)


def run(api, model, state=None, sleep=time.sleep):
    state = {} if state is None else state
    offset = None
    errors = 0
    while True:
        try:
            params = {"timeout": 30, "allowed_updates": ["message", "edited_message", "callback_query"]}
            if offset is not None:
                params["offset"] = offset
            for upd in api.call("getUpdates", **params):
                offset = upd["update_id"] + 1
                try:
                    handle_update(api, upd, state, model)
                except Exception as exc:  # один плохой апдейт не должен останавливать бота
                    print("Ошибка обработки сообщения:", type(exc).__name__, exc, file=sys.stderr)
            errors = 0
        except KeyboardInterrupt:
            print("Остановлено.")
            return
        except Exception as exc:  # сеть или ошибка API: подождать и повторить
            errors += 1
            hint = " Запущена ли ещё одна копия бота с этим токеном? Закройте лишнюю." if "Conflict" in str(exc) else ""
            print(f"Сеть/API: {exc}. Повтор через {min(30, 2 * errors)} с.{hint}", file=sys.stderr)
            sleep(min(30, 2 * errors))


def main():
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        sys.exit("Не задан TELEGRAM_BOT_TOKEN. Получите токен у @BotFather и задайте переменную окружения (см. README).")
    model, is_stub = get_model()
    api = TelegramAPI(token)
    me = api.call("getMe")
    api.call("deleteWebhook")  # если у токена был webhook, getUpdates не работает: снимаем его
    print(f"Бот @{me.get('username')} запущен. Модель: {'ЗАГЛУШКА (нет models/model.pkl)' if is_stub else 'models/model.pkl'}. Ждёт сообщений, Ctrl+C для остановки.")
    run(api, model)


if __name__ == "__main__":
    main()

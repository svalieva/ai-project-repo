# REUSED: что взято со стороны

| Что | Для чего |
|---|---|
| Flask, pytest, requests | веб-страница, тесты, HTTP-запросы бота к Telegram (библиотеки) |
| Telegram Bot API | сервис Telegram (getUpdates, sendMessage), готовых библиотек для бота не используется: `bot/bot.py` написан напрямую через HTTP |
| NumPy | матричные вычисления в моделях (классификаторов из NumPy нет, всё написано с нуля) |
| matplotlib | только графики потерь в `scripts/train.py` (`experiments/curves/`) |
| Python standard library | csv, re, pickle, random, collections |
| ИИ-инструмент (Claude Code) | помог написать код: `app/`, `smartspend/*.py`, `scripts/*.py`, `tests/`, README, MODEL.md, DATA.md, LABELING.md. Код запущен и проверен командой. |
| ИИ-инструмент (Claude), часть участницы 3 | помог написать первую версию моделей и экспериментов: `smartspend/models.py`, `features.py`, `model.py`, `evaluate.py`, `scripts/train.py`, `scripts/evaluate.py`, MODEL.md. Участница 3 запускала, проверяла и разбирала ошибки (`experiments/errors.csv`). Сами модели (Naive Bayes, TF-IDF, softmax, нейросеть, backprop) написаны с нуля на NumPy, scikit-learn не используется. |
| `smartspend/text.py` (`clean()`, `normalize()`) | написан ИИ-инструментом (Claude) 8 декабря вместе с первой версией приложения (коммиты c990bf4, 220b7f2). Одна функция очистки для данных, обучения и приложения. |
| `scripts/add_vocab_data.py` | ИИ написал словарь блюд и медицинских слов (ru/uz/en) и добавил его в train как `ai_draft`; не реальные траты. |
| `data/` и `scripts/prepare_data.py`, `make_starter_data.py`, `label_check.py`, `dataset_stats.py` | часть участницы 2 (см. `REUSED_part2.md`). **Данные (2445 строк): 1020 `synthetic` (скрипт по шаблонам) + 1425 `ai_draft` (215 стартовых примеров и 1210 словарных, придуманы ИИ); плюс 160 реальных трат участниц (`own`, выписки Payme).** Это не скачанный чужой датасет. |

Каждая участница дополняет таблицу своими заимствованиями (датасеты, ИИ-помощь, библиотеки).

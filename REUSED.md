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
| `smartspend/text.py` | **В ТЗ он описан как написанный до начала работы команды и не наш труд.** Сейчас в репозитории версия, набросанная ИИ вместо выданного оригинала: заменить оригиналом и обновить эту строку. |
| `scripts/add_vocab_data.py` | ИИ написал словарь блюд и медицинских слов (ru/uz/en) и добавил его в train как `ai_draft`; не реальные траты. |
| `data/` и `scripts/prepare_data.py`, `make_starter_data.py`, `label_check.py`, `dataset_stats.py` | часть участницы 2 (см. `REUSED_part2.md`). **Данные: 83% synthetic + 17% ai_draft, придуманы ИИ, реальных `own`/`survey` пока нет.** Это не скачанный чужой датасет. |

Каждая участница дополняет таблицу своими заимствованиями (датасеты, ИИ-помощь, библиотеки).

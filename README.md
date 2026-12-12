# SmartSpend

Telegram-бот (и веб-страница для демо) получает короткий текст расхода («такси 15000» или «taxi to university 15.000 sum»)
и отвечает категорией: Food, Transport, Study, Health, Entertainment или Other. Также показывает уверенность,
три лучших варианта и сумму из текста. Курс SOC4040.

## Что нужно установить
- Python 3.10+
- Зависимости: `pip install -r requirements.txt` (Flask, NumPy; pytest нужен только для тестов)

## Как запустить демо (Windows PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app\app.py
```
Откройте http://127.0.0.1:5000. Если `models\model.pkl` есть, приложение загрузит его один
раз при старте (обучения при запуске нет). Если файла нет, работает простая заглушка на правилах, и на странице
об этом написано.

Тесты приложения (20 «странных» и обычных вводов): `python -m pytest -q`

## Telegram-бот
1. В Telegram откройте @BotFather, отправьте `/newbot`, задайте имя и получите **токен** (строка вида `123456:ABC...`). Токен секретный: не
   публикуйте его и не коммитьте в GitHub.
2. Запуск (Windows PowerShell, окружение уже активировано, см. выше):
```powershell
$env:TELEGRAM_BOT_TOKEN = "ваш_токен"
python bot\bot.py
```
   На Mac/Linux: `TELEGRAM_BOT_TOKEN=ваш_токен python bot/bot.py`. При успехе напечатает «Бот @имя запущен».
3. Откройте своего бота в Telegram, нажмите Start и пишите расходы. Команды: `/help`, `/history`, `/stats` (суммы по категориям), `/clear`.
4. Если бот не уверен, он присылает кнопки с тремя вариантами, и выбранная категория записывается в историю.

Бот работает, пока запущена программа (Ctrl+C останавливает). **Если бот не отвечает**, сначала проверьте, что окно с `python bot\bot.py`
открыто и в нём написано «Бот @имя запущен». На каждое сообщение в окне появляется строка «Сообщение из чата ...». Если её нет, бот
не получает сообщения: проверьте, что вы пишете именно тому боту, чей токен задан, и что запущена только одна копия. История хранится в памяти и пропадает при перезапуске. Модель грузится один раз
при старте, обучения нет. Тесты бота (без сети и токена): `python -m pytest tests/test_bot.py`.

## Как веб-страница обрабатывает ввод
- пустой ввод, только числа/символы, больше 200 символов: понятное сообщение, без падения;
- уверенность ниже порога (`THRESHOLD` в `app/app.py`, сейчас 50%) или незнакомые слова:
  «Не уверена» и список вариантов вместо одного ответа;
- сумма берётся функцией `parse_amount` (`15000`, `15 000`, `5k`, `12.50`).

## Структура проекта
```
smartspend/text.py       clean(text) -> список слов (одна функция для обучения и приложения)
smartspend/model.py      load_model(path), predict(model, text)
smartspend/amount.py     parse_amount(text)
smartspend/models.py     модели с нуля; features.py, evaluate.py
bot/bot.py               Telegram-бот (long polling, токен из переменной окружения)
smartspend/analyze.py    общая логика ответа для бота и сайта
app/app.py, templates/   веб-страница на Flask (для демо)
data/raw, data/processed сырые и готовые train/val/test (участница 2)
scripts/                 prepare_data.py, make_starter_data.py, label_check.py, dataset_stats.py (данные),
                         train.py, evaluate.py (модели)
models/model.pkl         финальная модель (участница 3)
experiments/log.csv      журнал экспериментов (участница 3)
tests/                   тесты приложения
```

## Модель и данные
- Модели написаны с нуля на NumPy (`smartspend/models.py`): baseline, правила, Naive Bayes, softmax-регрессия с TF-IDF, нейросеть
  с одним скрытым слоем. Признаки: `smartspend/features.py`, метрики: `smartspend/evaluate.py`.
- Итоговая модель и обоснование: [MODEL.md](MODEL.md). Данные: [data/DATA.md](data/DATA.md), правила разметки: `data/LABELING.md`
  (участница 2, подробности в `README_part2.md`).
- `models/model.pkl` = `Pipeline` с методом `predict_proba(text)`; `smartspend/model.py` даёт `load_model()` и `predict()`.

## Как переобучить модель
```powershell
python scripts\train.py --added-source synthetic   # эксперименты -> experiments\log.csv, лучшая модель -> models\model.pkl (около 4 минут)
python scripts\evaluate.py   # метрики, матрица ошибок и список ошибок на test
```
Данные уже подготовлены в `data\processed\` (в train добавлен словарь Food/Health: `scripts\add_vocab_data.py`). Обновление данных: `python scripts\prepare_data.py --add-to-train` (см. `README_part2.md`;
тест не меняется), затем переобучить модель командой выше. `prepare_data.py` приводит строки к единому виду через `normalize()` (суммы сохраняются), а `clean()` убирает суммы уже при обучении и в приложении.

**Важно:** в текущих данных нет реальных расходов (только `synthetic` и `ai_draft`). Для сдачи нужно добавить `own` и `survey`.

Заимствованное: см. [REUSED.md](REUSED.md).

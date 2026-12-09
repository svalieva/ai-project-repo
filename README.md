# SmartSpend

Приложение получает короткий текст расхода («такси 15000») и отвечает категорией:
Food, Transport, Study, Health, Entertainment или Other. Также показывает уверенность,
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

## Как приложение обрабатывает ввод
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
app/app.py, templates/   Flask-приложение (Sabina)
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
python scripts\train.py      # эксперименты -> experiments\log.csv, лучшая модель -> models\model.pkl (около 35 секунд)
python scripts\evaluate.py   # метрики, матрица ошибок и список ошибок на test
```
Данные уже подготовлены в `data\processed\` (в train добавлен словарь Food/Health: `scripts\add_vocab_data.py`). Обновление данных: `python scripts\prepare_data.py --add-to-train` (см. `README_part2.md`;
тест не меняется). Не запускайте `prepare_data.py --force` с текущим `smartspend/text.py`: эта `clean()` убирает числа из текста.

**Важно:** в текущих данных нет реальных расходов (только `synthetic` и `ai_draft`). Для сдачи нужно добавить `own` и `survey`.

Заимствованное: см. [REUSED.md](REUSED.md).

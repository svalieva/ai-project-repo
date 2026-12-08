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
scripts/                 build_raw.py, prepare_data.py, train.py, evaluate.py, agreement.py
models/model.pkl         финальная модель (участница 3)
experiments/log.csv      журнал экспериментов (участница 3)
tests/                   тесты приложения
```

## Модель и данные
- Модели написаны с нуля на NumPy (`smartspend/models.py`): baseline, правила, Naive Bayes, softmax-регрессия с TF-IDF, нейросеть
  с одним скрытым слоем. Признаки: `smartspend/features.py`, метрики: `smartspend/evaluate.py`.
- Итоговая модель и обоснование: [MODEL.md](MODEL.md). Данные: [DATA.md](DATA.md), правила разметки: `data/LABELING.md`.
- `models/model.pkl` = `Pipeline` с методом `predict_proba(text)`; `smartspend/model.py` даёт `load_model()` и `predict()`.

## Как переобучить модель
```powershell
python scripts\build_raw.py      # собрать data\raw\expenses_raw.csv (+ own.csv и survey.csv, если есть)
python scripts\prepare_data.py   # очистка, разбиение 70/15/15, data\cleaning_report.txt; тест заморожен
python scripts\train.py          # эксперименты -> experiments\log.csv, лучшая модель -> models\model.pkl (около 25 секунд)
python scripts\evaluate.py       # метрики, матрица ошибок и список ошибок на test
```
**Важно:** сейчас данные ИИ-написанные и синтетические, реальных (own, survey) нет. Для сдачи нужно добавить их, см. `DATA.md` и
`data/SURVEY.md`.

Заимствованное: см. [REUSED.md](REUSED.md).

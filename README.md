# SmartSpend

Приложение получает короткий текст расхода («такси 15000») и отвечает категорией:
Food, Transport, Study, Health, Entertainment или Other. Также показывает уверенность,
три лучших варианта и сумму из текста. Курс SOC4040.

## Что нужно установить
- Python 3.10+
- Зависимости: `pip install -r requirements.txt` (Flask; pytest нужен только для тестов)

## Как запустить демо (Windows PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app\app.py
```
Откройте http://127.0.0.1:5000. Если `models\model.pkl` есть, приложение загрузит его один
раз при старте (обучения при запуске нет). Если файла нет, работает заглушка, и на странице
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
smartspend/stub.py       заглушка вместо модели (пока нет model.pkl)
app/app.py, templates/   Flask-приложение (Sabina)
data/raw, data/processed сырые и готовые train/val/test (участница 2)
scripts/                 prepare_data.py (участница 2), train.py, evaluate.py (участница 3)
models/model.pkl         финальная модель (участница 3)
experiments/log.csv      журнал экспериментов (участница 3)
tests/                   тесты приложения
```

## Интерфейс модели
`predict(model, text)` вызывает `model.predict_proba(clean(text))`: список из 6 вероятностей
в порядке `smartspend.CATEGORIES`. Необязательный атрибут `model.vocab` (множество известных
слов) включает предупреждение о незнакомых словах. Если у вашей модели другой интерфейс,
поправьте `smartspend/model.py`.

## Как переобучить модель
Заполняется участницей 3: `python scripts\train.py`, затем `python scripts\evaluate.py`.
Результат сохраняется в `models/model.pkl`.

Заимствованное: см. [REUSED.md](REUSED.md).

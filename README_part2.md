# Часть участницы 2 - данные

## Что здесь лежит (кладётся в корень репозитория, структура совпадает)
```
data/LABELING.md                  правила разметки
data/DATA.md                      описание датасета (шаблон: заполни ✏️)
data/raw/expenses_raw.csv         сырой файл text,category,source (СТАРТОВЫЙ набор, см. ниже)
data/processed/train|val|test.csv готовые наборы (text,category)
data/processed/all_with_source.csv  то же + source + split (для эксперимента «до/после добавления своих данных»)
data/cleaning_report.txt          отчёт: строки на каждом шаге + 10 примеров «до → после»
data/stats.md                     статистика для слайдов
scripts/prepare_data.py           очистка и разбиение (одна команда)
scripts/make_starter_data.py      генератор стартовых данных
scripts/label_check.py            проверка качества разметки (50 строк)
scripts/dataset_stats.py          статистика
SURVEY_FORM.md                    текст Google Forms
REUSED_part2.md                   раздел для общего REUSED.md
```

## ⚠️ Честно о текущем состоянии данных
Сейчас в `expenses_raw.csv` **нет реальных данных**: 215 строк `ai_draft` (придуманы ИИ) и 1020 `synthetic` (из шаблонов).
Этого хватает, чтобы остальные участницы начали работу (этап 1), но **не хватает для сдачи**: курс ценит самостоятельный сбор,
`synthetic` должно быть не больше трети. Добавь `own` и `survey`, а `ai_draft` постепенно заменяй реальными.

## Команды
```bash
python scripts/prepare_data.py                    # очистка + разбиение + отчёт
python scripts/prepare_data.py --force            # пересоздать всё (тест изменится! предупреди команду)
python scripts/prepare_data.py --add-to-train     # добавить новые строки, не трогая val/test
python scripts/prepare_data.py --max-synthetic-share 0.33   # ограничить долю synthetic
python scripts/dataset_stats.py                   # статистика -> data/stats.md
python scripts/label_check.py sample              # 50 строк для проверки разметки
python scripts/label_check.py score data/label_check/test_50_filled.csv
```

## Порядок действий
1. Положи файлы в репозиторий (рядом должен быть `smartspend/text.py`), закоммить.
2. **Перезапусти** `python scripts/prepare_data.py --force`: без `text.py` скрипт использует запасную `clean()`, и файлы надо пересоздать с настоящей.
3. Отправь команде стартовые train/val (этап 1). Тест пока НЕ объявляй замороженным.
4. Собери `own` (три участницы) и `survey` (Google Forms), добавь в сырой файл, разметь по `LABELING.md`.
5. Уменьши долю synthetic до ≤ 1/3 (`--max-synthetic-share 0.33` или удаляй лишнее), проверь минимум 900 строк и по 120 в категории.
6. Пересоздай наборы (`--force`), проверь `cleaning_report.txt` (блок «Предупреждения» должен быть пустым).
7. Проверка разметки (`label_check.py`), заполни `DATA.md`, сгенерируй `stats.md`.
8. Напиши в чат «тест заморожен» и дальше используй только `--add-to-train`.
9. Мелкие коммиты по ходу работы (нужна история от твоего имени).

## Противоречия
Если скрипт нашёл один текст с разными категориями, он сохранит их в `data/conflicts_to_review.csv`. Реши вручную и впиши в
`data/conflicts_resolved.csv` (колонки `text,category`, текст - в очищенном виде), потом запусти скрипт снова.

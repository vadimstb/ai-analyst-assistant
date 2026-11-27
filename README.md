# AI Analyst Assistant

Лабораторна робота №4 з дисципліни «Юніт-економіка та продуктові метрики».

Це консольний помічник аналітика на Python. Він бере CSV, рахує все через pandas, а потім просить LLM (Claude) пояснити результати: знайти проблеми в даних, придумати гіпотези, відповісти на питання, пояснити чому впала метрика і написати короткий звіт для керівника.

Основна ідея: числа рахує pandas, а модель тільки пояснює їх. Після відповіді моделі програма ще раз перевіряє, чи всі числа з її тексту справді є в даних. Так видно, якщо модель щось вигадала.

## Що вміє

1. `eda` – автоматичний EDA: пропуски, дублікати, викиди, різні написання однієї категорії, різні формати дат
2. `hypotheses` – гіпотези для перевірки на основі фактів, які порахував pandas
3. `ask` – питання звичайною мовою, модель пише pandas-код, програма його виконує і показує результат
4. `explain` – пояснення, чому метрика змінилась між двома періодами і які сегменти дали найбільший внесок
5. `summary` – короткий звіт для CEO з набору метрик
6. перевірка чисел у відповіді моделі (працює в усіх командах)

## Як запустити

```bash
git clone https://github.com/vadimstb/ai-analyst-assistant.git
cd ai-analyst-assistant
pip install -r requirements.txt
```

Потрібен ключ Anthropic API (береться на console.anthropic.com):

```bash
$env:ANTHROPIC_API_KEY="sk-ant-..."     # PowerShell
export ANTHROPIC_API_KEY="sk-ant-..."   # Linux / macOS
```

Якщо ключа немає, але встановлений і залогінений Claude Code, програма сама використає його.

Приклади команд:

```bash
python -m ai_analyst eda data/freemium_events.csv
python -m ai_analyst hypotheses data/dating_payments.csv
python -m ai_analyst ask data/dating_payments.csv "Покажи топ-10 країн за виручкою у травні 2024"
python -m ai_analyst explain data/dating_payments.csv --date pay_dt --metric sum:amount_usd --a 2024-04-28:2024-05-04 --b 2024-05-05:2024-05-11 --dims country_name,app,feature
python -m ai_analyst summary examples/metrics_dating_app.json
```

Щоб зберегти результат у файл, треба додати `--out report.md` перед назвою команди. Тести без звернень до моделі: `python -m pytest`.

## Дані

- `data/freemium_events.csv` – 42 420 подій застосунку з ЛР2 (дані «брудні»)
- `data/dating_payments.csv` – 11 330 платежів застосунку знайомств з ЛР3

Результати всіх запусків лежать у папці `examples/`.

## Скріншоти

EDA:

![EDA](docs/screenshots/eda.png)

Питання звичайною мовою:

![Ask](docs/screenshots/ask.png)

Пояснення падіння виручки:

![Explain](docs/screenshots/explain.png)

Інші скріни – в `docs/screenshots/`.

## Технології

Python, pandas, numpy, pydantic, Anthropic SDK, pytest.

Промпти і як я їх змінював описано в [prompts.md](prompts.md).

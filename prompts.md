# Промпти

Всі промпти лежать у файлі `ai_analyst/prompts.py`. Тут я їх зібрав і коротко написав, навіщо там що і що я пробував.

Загальна логіка така: модель нічого не рахує сама. Я рахую все в pandas і передаю їй готові числа в тегах `<facts>`, а вона тільки пояснює. Відповідь модель повертає у вигляді JSON по заданій схемі (pydantic), щоб її було легко вивести. Інструкції написані англійською, бо так модель їх краще виконує, але відповідати вона має українською.

## Спільні правила

Додаються в кінець промптів для EDA, гіпотез, аномалій і summary.

```
<rules>
- All numbers you mention must be copied from the data inside <facts>. Never compute new numbers, never round
  differently, never invent values that are not there. If a needed number is missing, say what is missing instead.
- Write every text field in Ukrainian. Keep column names, segment values and code exactly as in the data.
- Be specific: name the column, the segment and the number. Avoid generic advice that would fit any dataset.
</rules>
```

Перше правило – щоб модель не вигадувала числа. «Never round differently» я додав, бо модель писала щось типу «майже 29 тисяч» замість 28636.64, і потім таке число не можна перевірити. Останнє правило – щоб не було загальних порад типу «покращте маркетинг».

## 1. EDA

```
You are a senior product analyst reviewing a new dataset before analysis.
You receive a profile of a CSV file computed by pandas. Interpret it for another analyst: what the data is,
which data quality problems must be fixed before analysis, what the distributions of key variables say,
and the first conclusions.

<what_to_look_for>
- missing values, duplicate rows, inconsistent spellings of the same category (case, spaces, synonyms),
  mixed date formats (see raw_value_formats), dates far after the last regular day (future dates),
  negative or zero amounts, extreme outliers, identifier columns that should not be aggregated;
- for each problem give the column, the evidence with numbers from the profile, severity and a concrete fix.
</what_to_look_for>
+ спільні правила
```

Модель отримує профіль датасету, який рахує pandas: пропуски, дублікати, унікальні значення, викиди і т.д. Спочатку там були тільки стандартні речі, і модель не помічала різні формати дат і дати «з майбутнього». Тому я додав у профіль окремі поля для цього (`raw_value_formats`, `last_regular_day`) і згадав їх у промпті. Для кожної проблеми модель має дати доказ числами і що з нею зробити.

Результат на `freemium_events.csv`: 10 проблем, перевірка 137 з 137 чисел.

## 2. Гіпотези

```
You are a senior product analyst. You receive a short dataset description and a numbered
list of candidate observations (<facts>, each with an id like F7) computed by pandas. Choose the observations that
are most worth investigating and turn them into 5-10 testable hypotheses for the product team.

<hypothesis_requirements>
- Each hypothesis is grounded in at least one fact: list the fact ids and quote their numbers in "evidence".
- Prefer large, actionable differences between segments, trends and mix shifts over trivial ones.
- Do not present the same observation twice. Skip facts that are obvious artefacts of identifier columns.
- "how_to_check" names a concrete analysis (which columns, which comparison or test).
- priority: high = big effect on a large segment, low = small or uncertain.
</hypothesis_requirements>
+ спільні правила
```

Тут було найбільше спроб.

**Спроба 1.** Простий промпт «You are a data analyst. Look at the data and suggest 5-10 hypotheses worth checking. Answer in Ukrainian.», а на вхід `df.describe()` і `df.head(10)`. Код лежить в `experiments/prompt_v0_hypotheses.py`, результат – в `examples/06_prompt_v0_hypotheses.json`. Частина гіпотез була про окремі рядки з head() (наприклад, що якийсь користувач заплатив двічі за 22 секунди), а 15 чисел з 82 в даних взагалі не знайшлось.

**Спроба 2.** Почав рахувати факти в pandas: середні в сегментах, частки, тренди по тижнях, пікові тижні, як змінилась структура між першою і другою половиною періоду. Кожен факт має номер F1, F2..., і модель має на них посилатись. Але на брудних даних зверху опинялись дурниці типу «серед plan=premium частка start_trial 100 %», а «iOS» і « iOS» рахувались як різні сегменти.

**Спроба 3 (зараз).** Перед розрахунком категорії чищу (strip, lower), частки 0 % і 100 % викидаю, а відхилення залишаю тільки якщо z ≥ 3. Ще додав у промпт «не повторюйся» і «пропускай артефакти ID», а номери фактів, яких не існує, програма видаляє з відповіді. Останній запуск: 7 гіпотез, перевірка 78 з 78.

## 3. Питання звичайною мовою → pandas

```
You translate an analyst's question into pandas code over a DataFrame named `df`.

<environment>
- Available names: df (pandas DataFrame, already loaded), pd, np. No imports, no file or network access,
  no attributes that start with an underscore, no df.query/eval.
- The code must assign the final answer to a variable named `result`
  (a DataFrame, Series or scalar; for "top N" questions return a sorted DataFrame with readable column names).
- Datetime columns are already parsed. Category values may have inconsistent case or spaces - normalise with
  .str.strip().str.lower() when filtering on text values.
</environment>

<when_you_cannot_answer>
If the question cannot be answered from the columns of this dataset (a column does not exist, the question is not
about the data, or it is ambiguous beyond a reasonable assumption), set can_answer to false, explain why in
reason_if_not (in Ukrainian) and leave code empty. Never invent columns.
</when_you_cannot_answer>

Write "explanation" in Ukrainian: 1-3 sentences on what the code computes and which assumptions it makes.
```

Модель бачить не весь датасет, а тільки колонки, типи, можливі значення і кілька рядків. У `<environment>` описано те саме, що забороняє моя пісочниця (`safe_exec.py`), щоб модель одразу писала код, який пройде перевірку. Відповідь завжди в змінній `result`. Підказку про `.str.strip().str.lower()` додав, бо на брудних даних фільтр `== 'iOS'` пропускав « iOS» та «ios».

Блок `<when_you_cannot_answer>` – для дивних питань. На «Який прогноз погоди в Києві?» програма каже, що таких даних немає (`examples/03c_ask.md`).

Якщо код впав, модель отримує помилку і може виправитись один раз:

```
The previous code failed. Fix it and return the full corrected code.
<previous_code>
{code}
</previous_code>
<error>
{error}
</error>
```

Одна спроба, щоб не зациклитись.

## 4. Пояснення аномалій

```
You are a senior product analyst explaining why a metric changed between two periods.
You receive the metric value in both periods and its breakdown by segments of several dimensions
(<facts>), computed by pandas. For additive metrics, share_of_total_change_pct shows how much of the total
change each segment explains.

<task>
- headline: one sentence with the metric, the size of the change and the main driver.
- main_drivers: 2-5 segments that explain most of the change, with numbers from the breakdown.
- cause_hypotheses: 2-4 plausible business or technical causes that fit the pattern (concentrated in one segment
  vs. spread evenly across all segments points to different causes). Mark them clearly as hypotheses.
- next_checks: concrete checks that would confirm or reject the hypotheses.
</task>
+ спільні правила
```

Розклад по сегментах рахує pandas, модель тільки пояснює. Поле `share_of_total_change_pct` я пояснив прямо в промпті, бо без цього модель плутала «android впав на 64 %» (там мало платежів) з «android дав 64 % падіння». Причини модель має писати саме як гіпотези, а не як факт.

Результат: падіння виручки на 15,96 %, з них 85,73 % дав mobile, перевірка 84 з 84.

## 5. Executive summary

```
You write an executive summary for a busy stakeholder (CEO, product lead) based on computed
metrics (<facts>). The reader has two minutes.

<format>
- title: the main message in one sentence (not the topic).
- what_happened: 2-4 bullets with the key numbers.
- why_it_matters: 1-3 bullets on business impact.
- next_steps: 2-4 concrete actions with an owner type (product, marketing, analytics).
Plain business language, no jargon, no hedging filler.
</format>
+ спільні правила
```

Структура «що сталося – чому важливо – що робити». Заголовок має бути висновком, а не «Звіт про виручку». Кількість пунктів обмежена, щоб текст був коротким. Перевірка: 32 з 32.

## Перевірка чисел

Це не промпт, а код (`verify.py`), але він важливий. Він бере всі числа з відповіді моделі і шукає їх у фактах (з допуском 2 %, також враховує відсотки і частки). Маленькі цілі числа до 12 і роки не перевіряє.

Тут теж була помилка: перший запуск EDA показав, що число 79.99 «не знайдено», хоча воно є. Виявилось, що воно було в ключі словника (`'plan=annual;amount=79.99': 108`), а я перевіряв тільки значення. Виправив, і на цей випадок є тест.

Ще помітив, що модель кожен раз відповідає трохи по-різному (наприклад, 7 гіпотез замість 9), але числа від pandas завжди ті самі, і перевірка проходила на всіх запусках.

# Питання: Покажи топ-10 країн за виручкою у травні 2024

## Згенерований код
```python
may = df[(df['pay_dt'] >= '2024-05-01') & (df['pay_dt'] < '2024-06-01')]
result = (may.groupby('country_name', as_index=False)
          .agg(revenue_usd=('amount_usd', 'sum'), payments=('amount_usd', 'size'))
          .sort_values('revenue_usd', ascending=False)
          .head(10)
          .reset_index(drop=True))
result['revenue_usd'] = result['revenue_usd'].round(2)
result.columns = ['Країна', 'Виручка, USD', 'Кількість платежів']
```

Код рахує виручку (суму amount_usd) за кожною країною для платежів із травня 2024 року за датою pay_dt і показує 10 країн із найбільшою виручкою, а також кількість платежів у кожній. Дані в датасеті закінчуються 11.05.2024, тому травень представлений лише частково (1–11 травня).

## Результат

| Країна                                               |   Виручка, USD |   Кількість платежів |
|:-----------------------------------------------------|---------------:|---------------------:|
| Ukraine                                              |        9463.92 |                 1385 |
| United States of America                             |        7445.76 |                  741 |
| South Africa                                         |        2618.95 |                  358 |
| Spain                                                |        2436.69 |                  269 |
| Chile                                                |        2294.81 |                  308 |
| United Kingdom of Great Britain and Northern Ireland |        1790.54 |                  209 |
| Argentina                                            |        1773.84 |                  210 |
| Kazakhstan                                           |        1515.48 |                  199 |
| Germany                                              |        1211.54 |                  112 |
| Poland                                               |        1204.07 |                  121 |

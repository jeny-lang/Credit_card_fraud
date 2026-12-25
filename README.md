# Credit_card_fraud
Кейс №3 по учебному предмету "Разработка приложений для систем искусственного интеллекта". Работу выполнил [jeny-lang](https://github.com/jeny-lang).

# Подбор гиперпараметров для Credit Card Fraud с помощью DE

## Результаты сравнения
Сравнение проводилось на одном и том же датасете при одинаковом бюджете вычислений: по 24 обученные модели на метод. В таблице приведена Average Precision на валидационной выборке.

| Метод | Лучший AP | Подобранные гиперпараметры |
| :--- | :--- | :--- |
| **Дифференциальная эволюция (DE)** | **0.7458** | `num_leaves=42`, `learning_rate=0.0121068`, `min_child_samples=84`, `max_depth=7` |
| Случайный поиск (Random) | 0.7458 | `num_leaves=42`, `learning_rate=0.0121068`, `min_child_samples=84`, `max_depth=7` |
| Поиск по сетке (Grid) | 0.7166 | `num_leaves=63`, `learning_rate=0.01`, `min_child_samples=10`, `max_depth=10` |

**Вывод:** Дифференциальная эволюция и случайный поиск нашли одинаковый лучший набор параметров и превзошли поиск по сетке по AP. На независимой тестовой выборке AP составила 0.7288 для DE и Random и 0.6990 для Grid. Подбор параметров не использовал тестовую выборку.

### График сходимости
![График сходимости](artifacts/convergence.png)

## Как запустить
Для установки зависимостей:
`python -m pip install -r requierement.txt`

Для сравнения всех методов:
`python cli.py --download-data --method all`

Если файл `data/creditcard.csv` уже скачан:
`python cli.py --method all`

Для запуска тестов:
`python -m pytest -v`

Датасет: [Credit Card Fraud Detection, MLG / ULB](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud). Команда `--download-data` использует открытое зеркало из [официального учебника TensorFlow](https://www.tensorflow.org/tutorials/structured_data/imbalanced_data). CSV не включён в репозиторий. Применяется хронологическое разбиение train / validation / test без перемешивания; временные агрегаты учитывают только более ранние операции.

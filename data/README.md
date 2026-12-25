# Credit Card Fraud Detection

Оригинальный датасет: [MLG / ULB на Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).
Анонимизированные транзакции: Time, Amount, V1..V28, Class (1 - fraud).

Для скачивания из открытого зеркала, используемого в [официальном учебнике TensorFlow](https://www.tensorflow.org/tutorials/structured_data/imbalanced_data):

```bash
python cli.py --download-data --method all
```

URL зеркала: https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv

Альтернатива: скачать creditcard.csv со страницы Kaggle и поместить в эту папку.
CSV не включён в Git: около 151 MB; результаты и контрольная сумма сохраняются отдельно.
Данные распространяет исходный поставщик на условиях, указанных на странице датасета; лицензия исходного кода проекта не заменяет условия использования данных.

Обучение не использует ФИО, номера карт или другие идентификаторы держателей. В датасете нет идентификатора карты; временные агрегаты описывают общий поток операций.

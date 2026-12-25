from dataclasses import dataclass
from pathlib import Path
import hashlib
import logging
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, precision_score, recall_score, f1_score

FEATURES = ["Time", "Amount", *[f"V{i}" for i in range(1, 29)], "Class"]


@dataclass
class PreparedData:
    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    metadata: dict


def make_features(df, window=10):
    if not isinstance(window, int) or window < 1:
        raise ValueError("rolling window must be a positive integer")
    if not set(FEATURES).issubset(df.columns):
        raise ValueError("CSV must contain Time, Amount, V1..V28, Class")
    df = df[FEATURES].copy()
    df["Class"] = pd.to_numeric(df["Class"].astype(str).str.strip("'"), errors="raise")
    for column in FEATURES:
        df[column] = pd.to_numeric(df[column], errors="raise")
    if not np.isfinite(df.to_numpy(dtype=float)).all():
        raise ValueError("all data values must be finite; missing values are not silently imputed")
    if not set(df["Class"].unique()).issubset({0, 1}):
        raise ValueError("Class must contain 0 and 1 only")
    if (df[["Time", "Amount"]] < 0).any().any():
        raise ValueError("Time and Amount must be nonnegative")
    df = df.sort_values("Time", kind="stable").reset_index(drop=True)
    grouped = df.groupby("Time", sort=True)["Amount"].agg(["mean", "sum", "size"])
    history = pd.DataFrame(index=grouped.index)
    history["amount_lag_1"] = grouped["mean"].shift(1)
    history["amount_roll_mean"] = (grouped["sum"].shift(1).rolling(window, min_periods=1).sum() /
                                    grouped["size"].shift(1).rolling(window, min_periods=1).sum())
    history["past_transaction_count"] = grouped["size"].shift(1).rolling(window, min_periods=1).sum()
    times = df["Time"].copy()
    X = df.drop(columns=["Class", "Time"]).copy()
    X["hour"] = (times // 3600) % 24
    X["time_sin"] = np.sin(2 * np.pi * times / 86400)
    X["time_cos"] = np.cos(2 * np.pi * times / 86400)
    X["elapsed_day"] = times // 86400
    for column in history:
        X[column] = times.map(history[column]).fillna(0)
    X["history_available"] = times.ne(times.min()).astype(int)
    return X, df["Class"].astype(int), times


def load_and_prepare_data(config, base_dir=None):
    base_dir = Path(base_dir or ".")
    path = base_dir / config["data"]["path"]
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run python cli.py --download-data or see README.md")
    raw = pd.read_csv(path)
    X, y, times = make_features(raw, config.get("features", {}).get("rolling_window", 10))
    n = len(X)
    val_fraction, test_fraction = config["data"]["val_fraction"], config["data"]["test_fraction"]
    a = int(n * (1 - val_fraction - test_fraction))
    b = int(n * (1 - test_fraction))
    if not 0 < a < b < n:
        raise ValueError("dataset is too small for the requested split")
    a = int(times.searchsorted(times.iloc[a], side="left"))
    b = int(times.searchsorted(times.iloc[b], side="left"))
    partitions = {"train": (0, a), "validation": (a, b), "test": (b, n)}
    metadata = dict(rows=n, columns=list(X.columns), data_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), splits={})
    for name, (start, end) in partitions.items():
        if end <= start or y.iloc[start:end].nunique() != 2:
            raise ValueError(f"{name} partition must be nonempty and contain both classes")
        metadata["splits"][name] = dict(rows=end-start, fraud=int(y.iloc[start:end].sum()),
                                            time_min=float(times.iloc[start]), time_max=float(times.iloc[end-1]))
    logging.info("Dataset: %d rows, %d features; splits %s", n, X.shape[1], metadata["splits"])
    return PreparedData(X.iloc[:a], y.iloc[:a], X.iloc[a:b], y.iloc[a:b], X.iloc[b:], y.iloc[b:], metadata)


class FraudModel:
    def __init__(self, params=None):
        self.params = dict(params or {})
        self.model = None

    def with_params(self, new_params):
        return FraudModel({**self.params, **new_params})

    def fit(self, X, y):
        classes, counts = np.unique(y, return_counts=True)
        if not np.array_equal(classes, [0, 1]):
            raise ValueError("fitting data must contain both classes 0 and 1")
        params = dict(n_estimators=100, random_state=42, verbosity=-1,
                      n_jobs=2, deterministic=True, force_col_wise=True,
                      scale_pos_weight=float(counts[0] / counts[1]))
        params.update(self.params)
        self.model = lgb.LGBMClassifier(**params).fit(X, y)
        return self

    def predict_proba(self, X):
        if self.model is None:
            raise ValueError("model must be fitted before prediction")
        return self.model.predict_proba(X)[:, 1]

    def train_and_evaluate(self, X_train, y_train, X_val, y_val):
        self.fit(X_train, y_train)
        return float(average_precision_score(y_val, self.predict_proba(X_val)))

    def evaluate(self, params, data):
        candidate = self.with_params(params)
        return candidate.train_and_evaluate(
            data.X_train, data.y_train, data.X_val, data.y_val)


def classification_metrics(y, probability, threshold=0.5):
    predicted = np.asarray(probability) >= threshold
    return dict(ap=float(average_precision_score(y, probability)),
                roc_auc=float(roc_auc_score(y, probability)),
                precision=float(precision_score(y, predicted, zero_division=0)),
                recall=float(recall_score(y, predicted, zero_division=0)),
                f1=float(f1_score(y, predicted, zero_division=0)), threshold=float(threshold))


def evaluate_models(results, data, base_model, threshold):
    X_train = pd.concat([data.X_train, data.X_val])
    y_train = pd.concat([data.y_train, data.y_val])
    predictions = pd.DataFrame({"row_index": data.y_test.index,
                                "actual": data.y_test.to_numpy()})
    models = {}
    for result in results:
        name = result["method"]
        model = base_model.with_params(result["params"]).fit(X_train, y_train)
        predictions[name] = model.predict_proba(data.X_test)
        result["test_metrics"] = classification_metrics(data.y_test, predictions[name], threshold)
        models[name] = model.model
    return predictions, models

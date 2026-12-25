"""Data preparation, causal temporal features and hyperparameter search."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import itertools
import json
import platform
import logging
import time
import urllib.request
import joblib
import lightgbm
import matplotlib
import numpy as np
import pandas as pd
import sklearn
import yaml
from .de_core import DifferentialEvolution
from .model import FraudModel, classification_metrics
from .plotting import plot_results, plot_test_curves, plot_metrics

ROOT = Path(__file__).resolve().parents[1]

DATA_URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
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


def load_config(path):
    with Path(path).open(encoding="utf-8") as file:
        cfg = yaml.safe_load(file)
    if not isinstance(cfg, dict):
        raise ValueError("config must be a YAML mapping")
    return cfg


def validate_config(cfg):
    space = cfg["search_space"]
    if set(space) != {"num_leaves", "learning_rate", "min_child_samples", "max_depth"}:
        raise ValueError("search_space must contain the four supported hyperparameters")
    for name, spec in space.items():
        if spec["type"] not in {"int", "float"} or not np.isfinite([spec["min"], spec["max"]]).all() or spec["min"] >= spec["max"]:
            raise ValueError(f"invalid search specification: {name}")
        if spec.get("scale", "linear") not in {"linear", "log"}:
            raise ValueError(f"invalid scale: {name}")
        if spec.get("scale") == "log" and spec["min"] <= 0:
            raise ValueError("log-scale bounds must be positive")
    DifferentialEvolution(search_bounds(space), **cfg["de"])
    budget = cfg["de"]["pop_size"] * (1 + cfg["de"]["max_iter"])
    if set(cfg["grid"]) != set(space):
        raise ValueError("grid and search_space must contain identical parameters")
    grid_size = 1
    for name, values in cfg["grid"].items():
        if not values or len(set(values)) != len(values):
            raise ValueError("grid values must be nonempty and unique")
        if any(not space[name]["min"] <= value <= space[name]["max"] for value in values):
            raise ValueError(f"grid values outside search bounds: {name}")
        grid_size *= len(values)
    if budget != grid_size or budget != cfg["random"]["n_iter"]:
        raise ValueError(f"unequal search budgets: DE={budget}, Grid={grid_size}, Random={cfg['random']['n_iter']}")
    if not 0 < cfg["data"]["val_fraction"] < 1 or not 0 < cfg["data"]["test_fraction"] < 1 or cfg["data"]["val_fraction"] + cfg["data"]["test_fraction"] >= 1:
        raise ValueError("validation and test fractions must be positive and sum to less than 1")
    if not 0 < cfg.get("evaluation", {}).get("threshold", .5) < 1:
        raise ValueError("threshold must lie between 0 and 1")
    return budget


def download_data(path):
    path = Path(path)
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".download")
    logging.info("Downloading public anonymized dataset from TensorFlow mirror")
    try:
        urllib.request.urlretrieve(DATA_URL, temporary)
        columns = pd.read_csv(temporary, nrows=1).columns
        if not set(FEATURES).issubset(columns):
            raise ValueError("downloaded file does not match the credit card dataset schema")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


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
    # All transactions at t use only amounts observed at STRICTLY earlier times.
    # Ordering of transactions sharing the same second cannot change their features.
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
        raise FileNotFoundError(f"{path} not found. Run python cli.py --download-data or see data/README.md")
    raw = pd.read_csv(path)
    X, y, times = make_features(raw, config.get("features", {}).get("rolling_window", 10))
    n = len(X)
    val_fraction, test_fraction = config["data"]["val_fraction"], config["data"]["test_fraction"]
    a = int(n * (1 - val_fraction - test_fraction))
    b = int(n * (1 - test_fraction))
    if not 0 < a < b < n:
        raise ValueError("dataset is too small for the requested split")
    # Put an entire equal-timestamp group into the later partition.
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


def search_bounds(space):
    return [(np.log10(s["min"]), np.log10(s["max"])) if s.get("scale") == "log"
            else (s["min"], s["max"]) for s in space.values()]


def decode_vector(vector, space):
    if len(vector) != len(space):
        raise ValueError("vector dimension does not match search_space")
    params = {}
    for coordinate, (name, spec) in zip(vector, space.items()):
        value = 10 ** float(coordinate) if spec.get("scale") == "log" else float(coordinate)
        value = float(np.clip(value, spec["min"], spec["max"]))
        params[name] = int(round(value)) if spec["type"] == "int" else value
    return params


def _record_result(method, params, score, trials, start, generation_history=None):
    return dict(method=method, params=params, score=float(score), trials=trials,
                history=np.maximum.accumulate([t["validation_ap"] for t in trials]).tolist(),
                generation_history=generation_history, evaluations=len(trials),
                search_seconds=time.perf_counter()-start)


def run_de(X_train, y_train, X_val, y_val, space, de_cfg, base_model):
    start, trials = time.perf_counter(), []

    def objective(vector):
        params = decode_vector(vector, space)
        score = base_model.with_params(params).train_and_evaluate(X_train, y_train, X_val, y_val)
        trials.append(dict(params=params, validation_ap=score))
        logging.info("DE candidate %d; validation AP %.6f", len(trials), score)
        return -score

    result = DifferentialEvolution(search_bounds(space), **de_cfg).fit(objective)
    return _record_result("de", decode_vector(result.x, space), -result.fun, trials, start,
                          [-x for x in result.generation_history])


def run_grid(X_train, y_train, X_val, y_val, grid_cfg, base_model):
    start, trials = time.perf_counter(), []
    names = list(grid_cfg)
    for values in itertools.product(*(grid_cfg[name] for name in names)):
        params = dict(zip(names, values))
        score = base_model.with_params(params).train_and_evaluate(X_train, y_train, X_val, y_val)
        trials.append(dict(params=params, validation_ap=score))
        logging.info("Grid candidate %d; validation AP %.6f", len(trials), score)
    best = max(trials, key=lambda t: t["validation_ap"])
    return _record_result("grid", best["params"], best["validation_ap"], trials, start)


def run_random(X_train, y_train, X_val, y_val, space, cfg, base_model):
    start, trials = time.perf_counter(), []
    rng = np.random.default_rng(cfg["seed"])
    lower, upper = np.asarray(search_bounds(space)).T
    for _ in range(cfg["n_iter"]):
        params = decode_vector(rng.uniform(lower, upper), space)
        score = base_model.with_params(params).train_and_evaluate(X_train, y_train, X_val, y_val)
        trials.append(dict(params=params, validation_ap=score))
        logging.info("Random candidate %d; validation AP %.6f", len(trials), score)
    best = max(trials, key=lambda t: t["validation_ap"])
    return _record_result("random", best["params"], best["validation_ap"], trials, start)


def json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value)}")


def run_experiment(cfg, method="all", output=None, download=False):
    budget = validate_config(cfg)
    out = Path(output).resolve() if output else ROOT / cfg["logging"]["file"]
    if output is None:
        out = out.parent
    out.mkdir(parents=True, exist_ok=True)
    if download:
        download_data(ROOT / cfg["data"]["path"])
    data = load_and_prepare_data(cfg, ROOT)
    base = FraudModel(cfg["model"]["fixed_params"])
    logging.info("Equal budget: %d fits per method, including initial DE population", budget)
    args = (data.X_train, data.y_train, data.X_val, data.y_val)
    methods = ["de", "grid", "random"] if method == "all" else [method]
    results = []
    for name in methods:
        if name == "de":
            result = run_de(*args, cfg["search_space"], cfg["de"], base)
        elif name == "grid":
            result = run_grid(*args, cfg["grid"], base)
        else:
            result = run_random(*args, cfg["search_space"], cfg["random"], base)
        results.append(result)
    # Pick the method on validation ONLY, before any holdout prediction or metric.
    selected = max(results, key=lambda r: r["score"])["method"]
    logging.info("Selected on validation: %s. All tuning finished; now evaluating holdout.", selected)
    X_development = pd.concat([data.X_train, data.X_val])
    y_development = pd.concat([data.y_train, data.y_val])
    threshold = cfg.get("evaluation", {}).get("threshold", .5)
    predictions = pd.DataFrame({"row_index": data.y_test.index, "actual": data.y_test.to_numpy()})
    probabilities = {}
    for result in results:
        model = base.with_params(result["params"]).fit(X_development, y_development)
        probability = model.predict_proba(data.X_test)
        probabilities[result["method"]] = probability
        predictions[result["method"]] = probability
        result["test_metrics"] = classification_metrics(data.y_test, probability, threshold)
        logging.info("%s: validation AP %.6f; test %s", result["method"], result["score"], result["test_metrics"])
        if result["method"] == selected:
            joblib.dump(model.model, out / "best_model.joblib")
    payload = dict(config=cfg, data=data.metadata, selected_on_validation=selected,
                   baseline_test_ap=float(data.y_test.mean()), results=results,
                   environment=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                                    lightgbm=lightgbm.__version__, sklearn=sklearn.__version__,
                                    matplotlib=matplotlib.__version__, yaml=yaml.__version__))
    (out / "results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=json_default), encoding="utf-8")
    (out / "config_used.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    predictions.to_csv(out / "predictions.csv", index=False)
    pd.DataFrame([dict(method=r["method"], validation_ap=r["score"], **r["test_metrics"],
                       evaluations=r["evaluations"], search_seconds=r["search_seconds"]) for r in results]).to_csv(out / "metrics.csv", index=False)
    plot_results(results, out / "convergence.png")
    plot_test_curves(data.y_test, probabilities, out / "precision_recall.png")
    plot_metrics(results, out / "metrics.png")
    print("\nSelected using validation:", selected)
    print(pd.read_csv(out / "metrics.csv").to_string(index=False))
    print("Artifacts:", out)
    return payload

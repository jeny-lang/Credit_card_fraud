from pathlib import Path
import itertools
import logging
import time
import urllib.request
import numpy as np
import pandas as pd
import yaml
from .de_core import DifferentialEvolution
from .model import FEATURES, FraudModel, make_features, load_and_prepare_data, evaluate_models
from .plotting import save_results

ROOT = Path(__file__).resolve().parents[1]
DATA_URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"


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
        bounds = [spec["min"], spec["max"]]
        if spec["type"] not in {"int", "float"}:
            raise ValueError(f"invalid search specification: {name}")
        if not np.isfinite(bounds).all() or bounds[0] >= bounds[1]:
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
    val = cfg["data"]["val_fraction"]
    test = cfg["data"]["test_fraction"]
    if not (0 < val < 1 and 0 < test < 1 and val + test < 1):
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


def make_result(method, params, score, trials, start, generation_history=None):
    return dict(method=method, params=params, score=float(score), trials=trials,
                history=np.maximum.accumulate([t["validation_ap"] for t in trials]).tolist(),
                generation_history=generation_history, evaluations=len(trials),
                search_seconds=time.perf_counter()-start)


def run_de(data, config, model):
    started = time.perf_counter()
    trials = []
    space = config["search_space"]

    def objective(vector):
        params = decode_vector(vector, space)
        score = model.evaluate(params, data)
        trials.append({"params": params, "validation_ap": score})
        logging.info("DE candidate %d; validation AP %.6f", len(trials), score)
        return -score

    optimizer = DifferentialEvolution(search_bounds(space), **config["de"])
    best = optimizer.fit(objective)
    params = decode_vector(best.x, space)
    generations = [-score for score in best.generation_history]
    return make_result("de", params, -best.fun, trials, started, generations)


def run_grid(data, config, model):
    started = time.perf_counter()
    trials = []
    grid = config["grid"]
    for values in itertools.product(*grid.values()):
        params = dict(zip(grid, values))
        score = model.evaluate(params, data)
        trials.append({"params": params, "validation_ap": score})
        logging.info("Grid candidate %d; validation AP %.6f", len(trials), score)
    best = max(trials, key=lambda trial: trial["validation_ap"])
    return make_result("grid", best["params"], best["validation_ap"], trials, started)


def run_random(data, config, model):
    started = time.perf_counter()
    trials = []
    space = config["search_space"]
    rng = np.random.default_rng(config["random"]["seed"])
    lower, upper = np.asarray(search_bounds(space)).T
    for _ in range(config["random"]["n_iter"]):
        params = decode_vector(rng.uniform(lower, upper), space)
        score = model.evaluate(params, data)
        trials.append({"params": params, "validation_ap": score})
        logging.info("Random candidate %d; validation AP %.6f", len(trials), score)
    best = max(trials, key=lambda trial: trial["validation_ap"])
    return make_result("random", best["params"], best["validation_ap"], trials, started)


def run_experiment(config, method="all", output=None, download=False):
    budget = validate_config(config)
    output = Path(output).resolve() if output else (ROOT / config["logging"]["file"]).parent
    output.mkdir(parents=True, exist_ok=True)
    if download:
        download_data(ROOT / config["data"]["path"])
    data = load_and_prepare_data(config, ROOT)
    model = FraudModel(config["model"]["fixed_params"])
    logging.info("Equal budget: %d fits per method", budget)
    results = []
    if method in ["de", "all"]:
        results.append(run_de(data, config, model))
    if method in ["grid", "all"]:
        results.append(run_grid(data, config, model))
    if method in ["random", "all"]:
        results.append(run_random(data, config, model))
    selected = max(results, key=lambda result: result["score"])["method"]
    logging.info("Selected on validation: %s. All tuning finished; now evaluating holdout.", selected)
    threshold = config.get("evaluation", {}).get("threshold", 0.5)
    predictions, models = evaluate_models(results, data, model, threshold)
    payload = dict(config=config, data=data.metadata, results=results,
                   selected_on_validation=selected, baseline_test_ap=float(data.y_test.mean()))
    save_results(payload, predictions, models[selected], output)
    return payload

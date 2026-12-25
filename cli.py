"""CLI for reproducible Credit Card Fraud hyperparameter optimization."""
import argparse
import json
import logging
import platform
import sys
from pathlib import Path
import joblib
import lightgbm
import matplotlib
import numpy as np
import pandas as pd
import sklearn
import yaml
from src.model import FraudModel, classification_metrics
from src.plotting import plot_results, plot_test_curves, plot_metrics
from src.utils import load_config, validate_config, download_data, load_and_prepare_data, run_de, run_grid, run_random

ROOT = Path(__file__).resolve().parent


def setup_logging(level, log_file):
    Path(log_file).parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=getattr(logging, level.upper()),
                        format="%(asctime)s %(levelname)s %(message)s", force=True,
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(log_file, mode="w", encoding="utf-8")])


def json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value)}")


def run(config_path, method="all", output=None, download=False):
    cfg = load_config(config_path)
    budget = validate_config(cfg)
    out = Path(output).resolve() if output else ROOT / cfg["logging"]["file"]
    if output is None:
        out = out.parent
    out.mkdir(parents=True, exist_ok=True)
    setup_logging(cfg["logging"]["level"], out / "run.log")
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


def main(argv=None):
    parser = argparse.ArgumentParser(description="Credit Card Fraud: DE, Grid и Random для LightGBM")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/de_lgbm.yaml")
    parser.add_argument("--method", choices=["de", "grid", "random", "all"], default="all")
    parser.add_argument("--output", type=Path, help="Отдельная папка артефактов")
    parser.add_argument("--download-data", action="store_true", help="Скачать открытый датасет из зеркала TensorFlow, если CSV отсутствует")
    args = parser.parse_args(argv)
    try:
        run(args.config, args.method, args.output, args.download_data)
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as exc:
        parser.exit(2, f"Ошибка: {exc}\n")


if __name__ == "__main__":
    main()

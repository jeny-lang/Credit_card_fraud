"""Synthetic fixtures for tests only; reported lab metrics use the real CSV."""
import numpy as np
import pandas as pd
import pytest
from src.utils import load_config


@pytest.fixture
def transactions():
    rng = np.random.default_rng(42)
    n = 400
    y = (np.arange(n) % 8 == 0).astype(int)
    df = pd.DataFrame({"Time": np.arange(n) * 10, "Amount": np.arange(n) + 1.0, "Class": y})
    for i in range(1, 29):
        df[f"V{i}"] = rng.normal(size=n) + y * (2 if i <= 3 else 0)
    return df


@pytest.fixture
def config(tmp_path, transactions):
    from pathlib import Path
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs/de_lgbm.yaml")
    csv = tmp_path / "creditcard.csv"
    transactions.to_csv(csv, index=False)
    cfg["data"]["path"] = str(csv)
    cfg["model"]["fixed_params"].update(n_estimators=10, n_jobs=1)
    cfg["de"].update(pop_size=4, max_iter=1)
    cfg["random"]["n_iter"] = 8
    cfg["grid"] = {"num_leaves": [15, 63], "learning_rate": [.01, .2],
                   "min_child_samples": [10], "max_depth": [3, 10]}
    return cfg

import numpy as np
import pytest
from src.de_core import DifferentialEvolution


def test_sphere_converges_with_correct_budget_and_bounds():
    points = []

    def sphere(x):
        points.append(x.copy())
        return np.dot(x, x)

    result = DifferentialEvolution([(-5, 5)] * 3, pop_size=12, max_iter=70).fit(sphere)
    assert result.fun < 1e-5
    assert result.nfev == 12 * 71 == len(points) == len(result.history)
    assert len(result.generation_history) == 71
    assert np.all(np.abs(points) <= 5)
    assert np.all(np.diff(result.history) <= 0)
    assert result.fun == pytest.approx(np.dot(result.x, result.x))


def test_reproducibility_even_when_reusing_optimizer():
    de = DifferentialEvolution([(-3, 3)] * 2)
    a = de.fit(lambda x: x @ x)
    b = de.fit(lambda x: x @ x)
    np.testing.assert_array_equal(a.x, b.x)
    assert a.history == b.history


def test_forced_crossover_at_zero_cr():
    points = []
    DifferentialEvolution([(-50, 50)] * 4, pop_size=4, max_iter=1, CR=0).fit(
        lambda x: points.append(x.copy()) or float(x @ x))
    for parent, trial in zip(points[:4], points[4:]):
        assert np.count_nonzero(parent != trial) == 1


@pytest.mark.parametrize("kwargs", [{"pop_size": 3}, {"F": 0}, {"CR": 2}, {"max_iter": -1}])
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        DifferentialEvolution([(-1, 1)], **kwargs)


@pytest.mark.parametrize("bounds", [[], [(2, 1)], [(1, np.inf)], [1, 2]])
def test_invalid_bounds(bounds):
    with pytest.raises(ValueError):
        DifferentialEvolution(bounds)


def test_nonfinite_objective_rejected():
    with pytest.raises(ValueError):
        DifferentialEvolution([(-1, 1)]).fit(lambda x: np.nan)


def test_initial_population_only():
    r = DifferentialEvolution([(-1, 1)], pop_size=4, max_iter=0).fit(lambda x: x[0] ** 2)
    assert r.nfev == 4
    assert len(r.generation_history) == 1

import numpy as np
import pandas as pd
import pytest
from src.utils import make_features, load_and_prepare_data, validate_config, decode_vector, search_bounds


def test_exact_shifted_amounts(transactions):
    X, y, times = make_features(transactions)
    assert X.iloc[0]["history_available"] == 0
    assert X.iloc[0]["amount_lag_1"] == 0
    assert X.iloc[11]["amount_lag_1"] == 11
    assert X.iloc[11]["amount_roll_mean"] == pytest.approx(6.5)
    assert "Class" not in X and "Time" not in X
    assert len(y) == len(times) == len(X)


def test_future_and_current_amount_cannot_change_current_history(transactions):
    before, _, _ = make_features(transactions)
    transactions.loc[100:, "Amount"] += 100000
    after, _, _ = make_features(transactions)
    temporal = ["amount_lag_1", "amount_roll_mean", "past_transaction_count"]
    pd.testing.assert_frame_equal(before.loc[:100, temporal], after.loc[:100, temporal])


def test_labels_never_enter_features(transactions):
    before, _, _ = make_features(transactions)
    transactions["Class"] = 1 - transactions["Class"]
    after, _, _ = make_features(transactions)
    pd.testing.assert_frame_equal(before, after)


def test_same_time_transactions_do_not_share_current_amounts(transactions):
    transactions.loc[10:12, "Time"] = 100
    X, _, _ = make_features(transactions)
    assert X.loc[10:12, "amount_lag_1"].tolist() == [10, 10, 10]
    transactions.loc[11, "Amount"] = 100000
    changed, _, _ = make_features(transactions)
    np.testing.assert_array_equal(X.loc[10:12, "amount_roll_mean"], changed.loc[10:12, "amount_roll_mean"])


def test_time_groups_never_cross_split(config, transactions):
    transactions["Time"] = (np.arange(len(transactions)) // 7) * 10
    transactions.to_csv(config["data"]["path"], index=False)
    data = load_and_prepare_data(config)
    splits = data.metadata["splits"]
    assert splits["train"]["time_max"] < splits["validation"]["time_min"]
    assert splits["validation"]["time_max"] < splits["test"]["time_min"]
    assert sum(s["rows"] for s in splits.values()) == len(transactions)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -1])
def test_invalid_amount_rejected(transactions, bad):
    transactions.loc[0, "Amount"] = bad
    with pytest.raises(ValueError):
        make_features(transactions)


def test_missing_column_rejected(transactions):
    with pytest.raises(ValueError):
        make_features(transactions.drop(columns="V1"))


def test_partition_without_fraud_rejected(config, transactions):
    transactions.loc[240:, "Class"] = 0
    transactions.to_csv(config["data"]["path"], index=False)
    with pytest.raises(ValueError, match="both classes"):
        load_and_prepare_data(config)


def test_budget_mismatch_rejected(config):
    assert validate_config(config) == 8
    config["random"]["n_iter"] = 9
    with pytest.raises(ValueError, match="unequal"):
        validate_config(config)


def test_log_decode_and_integer_bounds(config):
    lo, hi = np.array(search_bounds(config["search_space"])).T
    a = decode_vector(lo, config["search_space"])
    b = decode_vector(hi, config["search_space"])
    assert a["learning_rate"] == pytest.approx(.01)
    assert b["learning_rate"] == pytest.approx(.2)
    assert isinstance(a["num_leaves"], int)

import numpy as np
import pytest
from src.model import FraudModel, classification_metrics
from src.utils import load_and_prepare_data


def test_model_trains_and_evaluates_on_separate_partition(config):
    data = load_and_prepare_data(config)
    model = FraudModel(config["model"]["fixed_params"])
    score = model.train_and_evaluate(data.X_train, data.y_train, data.X_val, data.y_val)
    probability = model.predict_proba(data.X_val)
    assert 0 <= score <= 1
    assert np.isfinite(probability).all()
    assert np.all((probability >= 0) & (probability <= 1))
    counts = data.y_train.value_counts()
    assert model.model.get_params()["scale_pos_weight"] == pytest.approx(counts[0] / counts[1])


def test_metrics_on_known_predictions():
    m = classification_metrics([0, 0, 1, 1], [.1, .2, .8, .9])
    assert m["ap"] == m["roc_auc"] == m["precision"] == m["recall"] == m["f1"] == 1


def test_predict_requires_fit():
    with pytest.raises(ValueError, match="fitted"):
        FraudModel().predict_proba([[0]])

import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd
import yaml
from src.utils import load_config, validate_config

ROOT = Path(__file__).resolve().parents[1]


def test_default_config_has_equal_budgets():
    assert validate_config(load_config(ROOT / "configs/de_lgbm.yaml")) == 24


def test_invalid_cli_method():
    p = subprocess.run([sys.executable, str(ROOT / "cli.py"), "--method", "bad"], capture_output=True)
    assert p.returncode == 2


def test_full_cli_from_other_directory(config, tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    output = tmp_path / "output"
    p = subprocess.run([sys.executable, str(ROOT / "cli.py"), "--config", str(path),
                        "--method", "all", "--output", str(output)], cwd=tmp_path,
                       capture_output=True, timeout=120, env=os.environ.copy())
    assert p.returncode == 0, p.stderr.decode(errors="replace")
    payload = json.loads((output / "results.json").read_text(encoding="utf-8"))
    results = payload["results"]
    assert [r["evaluations"] for r in results] == [8, 8, 8]
    assert all(len(r["history"]) == 8 and np.all(np.diff(r["history"]) >= 0) for r in results)
    assert payload["selected_on_validation"] == max(results, key=lambda r: r["score"])["method"]
    for name in ["run.log", "metrics.csv", "predictions.csv", "convergence.png", "precision_recall.png",
                 "metrics.png", "config_used.yaml", "best_model.joblib"]:
        assert (output / name).stat().st_size > 0
    predictions = pd.read_csv(output / "predictions.csv")
    assert len(predictions) == payload["data"]["splits"]["test"]["rows"]

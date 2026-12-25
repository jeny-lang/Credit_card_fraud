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

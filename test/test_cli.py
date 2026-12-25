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

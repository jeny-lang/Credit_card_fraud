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

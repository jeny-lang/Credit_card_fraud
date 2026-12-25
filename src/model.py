"""LightGBM wrapper: class weights are estimated using fitting labels only."""
import lightgbm as lgb
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, precision_score, recall_score, f1_score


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


def classification_metrics(y, probability, threshold=0.5):
    predicted = np.asarray(probability) >= threshold
    return dict(ap=float(average_precision_score(y, probability)),
                roc_auc=float(roc_auc_score(y, probability)),
                precision=float(precision_score(y, predicted, zero_division=0)),
                recall=float(recall_score(y, predicted, zero_division=0)),
                f1=float(f1_score(y, predicted, zero_division=0)), threshold=float(threshold))

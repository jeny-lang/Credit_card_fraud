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

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from scripts import as_of_backtest as backtest
from src.data import TARGET


def test_calibration_methods_use_the_mature_cohort_and_shared_risk_groups(monkeypatch):
    as_of = pd.Timestamp("2017-01-01")
    scores = np.repeat([0.05, 0.20, 0.50], 200)
    source_outcomes = np.tile(np.arange(200), 3) < np.repeat([20, 70, 150], 200)
    sample = pd.DataFrame({"issue_d": pd.Timestamp("2015-10-01"), "score": scores,
                           "sub_grade": "A1", TARGET: source_outcomes.astype(int)})
    data = pd.concat([
        sample.assign(issue_d=pd.Timestamp("2015-03-01")),
        sample.assign(issue_d=pd.Timestamp("2015-07-01")),
        sample,
        sample.assign(issue_d=as_of, **{TARGET: (~source_outcomes).astype(int)}),
    ], ignore_index=True)
    monkeypatch.setattr(backtest, "fit_lightgbm", lambda *_: None)
    monkeypatch.setattr(backtest, "predict_lightgbm", lambda fitted, rows, features: rows["score"].to_numpy())

    row = backtest.run_fold(data, as_of, ["score"], diagnostics=True)
    metrics = pd.DataFrame(row["calibration_metrics"]).set_index("method")
    assert metrics.index.tolist() == ["raw", "intercept_shift", "platt"]
    assert metrics["evaluation_loans"].eq(len(sample)).all()
    assert metrics["observed_default_rate"].eq((~source_outcomes).mean()).all()
    assert metrics.loc["raw", "mean_pd"] == pytest.approx(scores.mean())
    assert metrics.loc["intercept_shift", "mean_pd"] == pytest.approx(source_outcomes.mean())
    assert metrics.loc["platt", "mean_pd"] == pytest.approx(source_outcomes.mean())
    assert metrics["calibration_slope"].lt(0).all()
    assert metrics.loc["raw", "calibration_slope"] == pytest.approx(metrics.loc["intercept_shift", "calibration_slope"])

    buckets = row["calibration_buckets"]
    for _, groups in buckets.groupby("method"):
        assert groups["loans"].tolist() == [200, 200, 200]
        assert groups["defaults"].tolist() == [180, 130, 50]
    assert row["brier"] == pytest.approx(np.mean(((~source_outcomes) - scores) ** 2))


def test_calibration_slope_is_one_for_well_calibrated_probabilities():
    probabilities = np.repeat(expit([-2.0, 0.0, 2.0]), 1000)
    outcomes = np.tile(np.arange(1000), 3) < 1000 * probabilities
    assert backtest.calibration_slope(probabilities, outcomes) == pytest.approx(1.0, abs=0.005)
    assert np.isnan(backtest.calibration_slope(np.full(3000, 0.5), outcomes))

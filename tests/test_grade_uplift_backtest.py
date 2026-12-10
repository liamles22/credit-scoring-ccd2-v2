from functools import partial

import numpy as np
import pandas as pd
import pytest

from scripts import grade_uplift_backtest as uplift
from src.data import TARGET, observed_long_enough


def test_grade_order_is_fixed_and_rejects_bad_grades():
    assert uplift.grade_score(pd.Series(["G5", "B1", "A5", "A1"])).tolist() == [35, 6, 5, 1]
    with pytest.raises(ValueError, match="A1 through G5"):
        uplift.grade_score(pd.Series(["A1", None, "X5"]))


def test_approval_strategies_use_equal_counts_and_sub_grade_baseline():
    y = np.array([0] * 5 + [1] * 5)
    grade = np.arange(10)
    rows = pd.DataFrame(uplift.compare_approvals(y, grade, -grade, grade))

    for rate, approved, extra_defaults in [(0.5, 5, 5), (0.7, 7, 3), (0.9, 9, 1)]:
        comparison = rows.loc[rows["target_approval_rate"].eq(rate)].set_index("strategy")
        assert comparison["approved_loans"].tolist() == [approved] * 3
        assert comparison["approval_rate"].tolist() == [rate] * 3
        assert comparison["approved_defaults"].tolist() == [approved - 5, 5, approved - 5]
        assert comparison.loc["lightgbm", "default_rate_minus_sub_grade"] == extra_defaults / approved
        assert comparison.loc["combined", ["default_rate_diff_ci_low", "default_rate_diff_ci_high"]].tolist() == [0, 0]
    at_half = rows.loc[rows["target_approval_rate"].eq(0.5) & rows["strategy"].eq("lightgbm")].iloc[0]
    assert at_half["default_rate_diff_ci_low"] == at_half["default_rate_diff_ci_high"] == 1


def test_early_2018_loader_keeps_only_mature_labelled_individual_loans(tmp_path):
    interim = pd.DataFrame({
        "issue_d": pd.to_datetime(["2018-01-01", "2018-02-01", "2018-02-01", "2018-01-01", "2018-03-01"]),
        "issue_year": 2018,
        "application_type": ["Individual", "Individual", "Individual", "Joint App", "Individual"],
        "sub_grade": ["A1", "A2", "A3", "A4", "A5"],
        "earliest_cr_line": pd.Timestamp("2010-01-01"),
        "loan_status": ["Fully Paid", "Fully Paid", "Unknown", "Fully Paid", "Fully Paid"],
        "last_pymnt_d": "Mar-2019",
        "total_rec_prncp": 100.0,
        "total_rec_int": 10.0,
        "installment": 10.0,
    })
    path = tmp_path / "interim.parquet"
    interim.to_parquet(path, index=False)

    cohort, excluded = uplift.load_early_2018(path, ["credit_hist_months"])

    assert excluded == 1
    assert cohort["sub_grade"].tolist() == ["A1", "A2"]
    assert cohort["credit_hist_months"].tolist() == [96, 97]
    assert cohort[TARGET].tolist() == [0, 0]


def test_stack_uses_only_the_separate_mature_cohort(monkeypatch):
    date = pd.Timestamp("2017-01-01")
    months = pd.date_range("2015-02-01", "2017-03-01", freq="MS")
    issue = np.repeat(months, 120)
    rng = np.random.default_rng(42)
    grades = rng.integers(1, 6, len(issue))
    raw = rng.uniform(0.05, 0.6, len(issue))
    risk = 1 / (1 + np.exp(2 - 0.4 * grades - 3 * raw))
    data = pd.DataFrame({
        "issue_d": issue, "sub_grade": [f"A{g}" for g in grades], "raw": raw,
        TARGET: (rng.random(len(issue)) < risk).astype(int),
    })

    def fit_lightgbm(data, masks, as_of, features):
        for name in ("fit", "early_stop", "calibration"):
            assert observed_long_enough(data.loc[masks[name]], as_of).all()
        assert not (masks["calibration"] & (masks["fit"] | masks["early_stop"] | masks["evaluation"])).any()
        return None

    monkeypatch.setattr(uplift, "fit_lightgbm", fit_lightgbm)
    monkeypatch.setattr(uplift, "predict_lightgbm", lambda fitted, rows, features: rows["raw"].to_numpy())
    monkeypatch.setattr(uplift, "paired_intervals", partial(uplift.paired_intervals, n_boot=15))

    first = uplift.run_fold(data, date, ["raw"])
    changed = data["issue_d"].ge(date)
    data.loc[changed, TARGET] = 1 - data.loc[changed, TARGET]
    second = uplift.run_fold(data, date, ["raw"])

    assert first["stack_fit_loans"] == first["evaluation_loans"] == 360
    assert first["stack_fit_last_issue_month"] == "2015-10"
    assert first["grade_coefficient"] == second["grade_coefficient"]
    assert first["lightgbm_logit_coefficient"] == second["lightgbm_logit_coefficient"]
    assert first["combined_gini"] == pytest.approx(-second["combined_gini"])
    assert len(first["cutoff_tie_rows"]) == len(first["approval_rows"]) == 9
    first_thresholds = pd.DataFrame(first["fixed_threshold_rows"])
    second_thresholds = pd.DataFrame(second["fixed_threshold_rows"])
    keys = ["threshold", "tie_approval_probability", "expected_approval_rate"]
    assert len(first_thresholds) == 9
    pd.testing.assert_frame_equal(first_thresholds[keys], second_thresholds[keys])

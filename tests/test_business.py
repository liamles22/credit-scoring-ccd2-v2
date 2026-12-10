"""Approval strategy economics (src/business.py)."""
from itertools import combinations

import numpy as np
import pytest

from src.business import (
    AVG_BALANCE, EAD_SHARE, LGD, approved_mask, cutoff_tie_summary, fit_approval_threshold,
    loan_profit, paired_difference, strategy_row, threshold_approval_probabilities,
)


def test_approves_lowest_risk_loans():
    assert approved_mask([0.9, 0.1, 0.5, 0.3], 0.5).tolist() == [False, True, False, True]


def test_ties_keep_exact_share():
    assert approved_mask(np.ones(1000), 0.8).sum() == 800


def test_cutoff_tie_summary_matches_all_possible_lotteries():
    y = np.array([1, 1, 0, 1, 0, 1])
    risk = np.array([0, 1, 1, 1, 1, 2])
    rates = [(y[0] + y[list(tied)].sum()) / 3 for tied in combinations(range(1, 5), 2)]

    summary = cutoff_tie_summary(y, risk, 0.5)

    assert summary["approved_loans"] == 3
    assert summary["cutoff_tied_loans"] == 4
    assert summary["cutoff_slots"] == summary["cutoff_defaults"] == 2
    assert summary["expected_default_rate"] == pytest.approx(np.mean(rates))
    assert summary["min_default_rate"] == min(rates)
    assert summary["max_default_rate"] == max(rates)
    assert cutoff_tie_summary(y[::-1], risk[::-1], 0.5) == summary


def test_frozen_threshold_uses_the_historical_tie_share_for_each_new_score():
    historical = [1, 2, 2, 2, 3, 4]
    cutoff, tie_probability = fit_approval_threshold(historical, 0.5)
    assert cutoff == 2
    assert tie_probability == pytest.approx(2 / 3)
    assert threshold_approval_probabilities(historical, cutoff, tie_probability).mean() == pytest.approx(0.5)

    future = [0, 2, 2, 2, 2, 2]
    approvals = threshold_approval_probabilities(future, cutoff, tie_probability)
    assert approvals.mean() == pytest.approx(13 / 18)
    assert threshold_approval_probabilities([2], cutoff, tie_probability).item() == approvals[1]


def test_loan_profit_values():
    p = loan_profit([0, 1], [1000, 1000], [10, 10])
    assert p[0] == pytest.approx(0.10 * 1000 * AVG_BALANCE)
    assert p[1] == pytest.approx(-1000 * EAD_SHARE * LGD)


def test_strategy_row_counts():
    y = np.array([0, 0, 0, 1])
    r = strategy_row(y, np.full(4, 100.0), np.full(4, 10.0), [0.1, 0.2, 0.3, 0.9], 0.75)
    assert r["default_rate"] == 0
    assert r["defaults_avoided_share"] == 1
    assert r["good_loans_rejected_share"] == 0


def test_paired_difference_sign():
    y = np.array([0, 1] * 100)
    profit = np.where(y == 1, -10.0, 1.0)
    d = paired_difference(y, profit, np.ones(200, bool), y == 0, n_boot=50)
    assert d["dr_diff"] == pytest.approx(-0.5)
    assert d["profit_diff"] > 0


@pytest.mark.parametrize("rate", [-0.25, 1.01, np.nan, np.inf, -np.inf])
def test_rejects_invalid_approval_rates(rate):
    with pytest.raises(ValueError, match="approval_rate must be between 0 and 1"):
        approved_mask([0.1, 0.2, 0.3, 0.4], rate)


@pytest.mark.parametrize("rate", [0.0, 0.1])
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_no_approvals_leave_default_rate_undefined(rate):
    result = strategy_row([0, 1], [100, 100], [10, 10], [0.1, 0.2], rate)

    assert result["approval_rate"] == 0
    assert np.isnan(result["default_rate"])
    assert result["defaults_avoided_share"] == 1
    assert result["good_loans_rejected_share"] == 1
    assert result["profit"] == 0
    assert result["profit_pct_of_lending"] == 0


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_empty_cohort_has_zero_profit_and_undefined_rates():
    result = strategy_row([], [], [], [], 0.5)

    assert result["profit"] == 0
    assert all(np.isnan(value) for key, value in result.items() if key != "profit")


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_paired_difference_with_no_approvals_keeps_profit_comparison():
    y = np.array([0, 1])
    profit = np.array([2., 4.])
    result = paired_difference(y, profit, np.ones(2, dtype=bool), np.zeros(2, dtype=bool), n_boot=20)

    assert result[["dr_diff", "dr_low", "dr_high"]].isna().all()
    assert result["profit_diff"] == -6
    assert result["profit_high"] < 0


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_paired_default_rate_interval_uses_draws_with_both_arms_observed():
    y = np.array([0, 1])
    result = paired_difference(y, [2., 4.], y == 0, y == 1, n_boot=20)

    assert result[["dr_diff", "dr_low", "dr_high"]].tolist() == [1, 1, 1]

"""Business impact of an approval strategy over the first 12 months.

Simplified, illustrative economics, per loan:
    good: interest = int_rate * loan_amnt * AVG_BALANCE
    bad:  loss = loan_amnt * EAD_SHARE * LGD, with no interest counted

Funding and operating costs and defaults after month 12 are ignored.
"""
import numpy as np
import pandas as pd

AVG_BALANCE = 0.85  # average balance in the first year of a 36-month amortising loan
EAD_SHARE = 0.80  # share of the loan still owed at default
LGD = 0.85


def approved_mask(risk, approval_rate: float, seed: int = 42) -> np.ndarray:
    """Approve the lowest-risk share of loans; ties (such as one sub-grade) are broken at random."""
    if not 0 <= approval_rate <= 1:
        raise ValueError("approval_rate must be between 0 and 1")
    risk = np.asarray(risk, dtype=float)
    k = int(round(len(risk) * approval_rate))
    order = np.lexsort((np.random.default_rng(seed).random(len(risk)), risk))
    mask = np.zeros(len(risk), dtype=bool)
    mask[order[:k]] = True
    return mask


def loan_profit(y, loan_amnt, int_rate, lgd: float = LGD) -> np.ndarray:
    """12-month profit of each loan; `int_rate` is in percent, as in the raw data."""
    y, amount, rate = np.asarray(y), np.asarray(loan_amnt, dtype=float), np.asarray(int_rate, dtype=float)
    return np.where(y == 1, -amount * EAD_SHARE * lgd, rate / 100 * amount * AVG_BALANCE)


def _ratio(numerator, denominator) -> float:
    return numerator / denominator if denominator else np.nan


def strategy_row(y, loan_amnt, int_rate, risk, approval_rate: float, lgd: float = LGD) -> dict:
    """Summarize one strategy. Rates with an empty denominator are undefined."""
    approved = approved_mask(risk, approval_rate)
    y = np.asarray(y)
    good = y == 0
    count = approved.sum()
    defaults = y[approved].sum()
    profit = loan_profit(y, loan_amnt, int_rate, lgd)[approved].sum()
    return {
        "approval_rate": _ratio(count, len(approved)),
        "default_rate": _ratio(defaults, count),
        "defaults_avoided_share": 1 - _ratio(defaults, y.sum()),
        "good_loans_rejected_share": _ratio((good & ~approved).sum(), good.sum()),
        "profit": profit,
        "profit_pct_of_lending": _ratio(profit, np.sum(loan_amnt)) * 100,
    }


def paired_difference(y, profit, mask_a, mask_b, n_boot: int = 500, seed: int = 42) -> pd.Series:
    """Bootstrap B minus A. Default-rate intervals use draws with approvals in both arms."""
    if n_boot < 1:
        raise ValueError("n_boot must be positive")
    y, profit = np.asarray(y), np.asarray(profit)
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        a, b = mask_a[i], mask_b[i]
        rows.append((_ratio(y[i][b].sum(), b.sum()) - _ratio(y[i][a].sum(), a.sum()),
                     profit[i][b].sum() - profit[i][a].sum()))
    differences = np.array(rows)
    valid = differences[np.isfinite(differences[:, 0]), 0]
    dr_low, dr_high = np.quantile(valid, [0.025, 0.975]) if valid.size else (np.nan, np.nan)
    return pd.Series({
        "dr_diff": _ratio(y[mask_b].sum(), mask_b.sum()) - _ratio(y[mask_a].sum(), mask_a.sum()),
        "dr_low": dr_low,
        "dr_high": dr_high,
        "profit_diff": profit[mask_b].sum() - profit[mask_a].sum(),
        "profit_low": np.quantile(differences[:, 1], 0.025),
        "profit_high": np.quantile(differences[:, 1], 0.975),
    })

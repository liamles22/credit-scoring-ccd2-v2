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


def _approval_count(size: int, approval_rate: float) -> int:
    if not 0 <= approval_rate <= 1:
        raise ValueError("approval_rate must be between 0 and 1")
    return int(round(size * approval_rate))


def approved_mask(risk, approval_rate: float, seed: int = 42) -> np.ndarray:
    """Approve the lowest-risk share of loans; ties (such as one sub-grade) are broken at random."""
    risk = np.asarray(risk, dtype=float)
    k = _approval_count(len(risk), approval_rate)
    order = np.lexsort((np.random.default_rng(seed).random(len(risk)), risk))
    mask = np.zeros(len(risk), dtype=bool)
    mask[order[:k]] = True
    return mask


def fit_approval_threshold(risk, approval_rate: float) -> tuple[float, float]:
    """Set a score cutoff and an approval probability for ties using historical scores."""
    risk = np.asarray(risk, dtype=float)
    if risk.ndim != 1 or not len(risk) or not np.isfinite(risk).all():
        raise ValueError("An approval threshold requires nonempty, finite historical scores")
    approved = _approval_count(len(risk), approval_rate)
    if approval_rate == 0:
        return -np.inf, 0.0
    if approval_rate == 1:
        return np.inf, 1.0

    cutoff_index = max(0, approved - 1)
    cutoff = np.partition(risk, cutoff_index)[cutoff_index]
    tie_probability = (approved - np.count_nonzero(risk < cutoff)) / np.count_nonzero(risk == cutoff)
    return float(cutoff), float(tie_probability)


def threshold_approval_probabilities(risk, cutoff: float, tie_probability: float) -> np.ndarray:
    """Apply a fixed rule independently to each applicant's score."""
    risk = np.asarray(risk, dtype=float)
    if risk.ndim != 1 or not np.isfinite(risk).all():
        raise ValueError("Approval scores must be a one-dimensional vector of finite values")
    if np.isnan(cutoff) or not 0 <= tie_probability <= 1:
        raise ValueError("Invalid approval cutoff or tie probability")
    return np.where(risk < cutoff, 1.0, np.where(risk == cutoff, tie_probability, 0.0))


def cutoff_tie_summary(y, risk, approval_rate: float) -> dict:
    """Describe the mean under uniform tie-breaking and the extrema over all possible choices."""
    y = np.asarray(y)
    risk = np.asarray(risk, dtype=float)
    if risk.ndim != 1 or risk.shape != y.shape or not np.isfinite(risk).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("Cutoff analysis requires matching vectors of finite scores and binary outcomes")
    approved = _approval_count(len(risk), approval_rate)
    if approved == 0:
        return {"approved_loans": 0, "cutoff_tied_loans": 0, "cutoff_slots": 0, "cutoff_defaults": 0,
                "expected_default_rate": np.nan, "min_default_rate": np.nan, "max_default_rate": np.nan}

    cutoff = np.partition(risk, approved - 1)[approved - 1]
    below, tied = risk < cutoff, risk == cutoff
    tied_count = int(tied.sum())
    tied_defaults = int(y[tied].sum())
    fixed_defaults = int(y[below].sum())
    seats = approved - int(below.sum())
    return {
        "approved_loans": approved,
        "cutoff_tied_loans": tied_count,
        "cutoff_slots": seats,
        "cutoff_defaults": tied_defaults,
        "expected_default_rate": (fixed_defaults + seats * tied_defaults / tied_count) / approved,
        "min_default_rate": (fixed_defaults + max(0, seats - (tied_count - tied_defaults))) / approved,
        "max_default_rate": (fixed_defaults + min(seats, tied_defaults)) / approved,
    }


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


def paired_default_rate_interval(y, baseline, candidate, n_boot: int = 1000, seed: int = 42):
    """Return a paired 95% bootstrap interval for candidate minus baseline, holding masks fixed."""
    if n_boot < 1:
        raise ValueError("n_boot must be positive")
    y = np.asarray(y)
    if not len(y) or not baseline.any() or not candidate.any():
        return np.nan, np.nan

    # Resampling loans with replacement is equivalent to drawing counts for
    # the eight joint states of (default, baseline approval, candidate approval).
    counts = np.bincount(4 * y.astype(int) + 2 * baseline + candidate, minlength=8)
    draws = np.random.default_rng(seed).multinomial(len(y), counts / len(y), size=n_boot)
    baseline_approved = draws[:, [2, 3, 6, 7]].sum(axis=1)
    candidate_approved = draws[:, [1, 3, 5, 7]].sum(axis=1)
    valid = (baseline_approved > 0) & (candidate_approved > 0)
    if not valid.any():
        return np.nan, np.nan
    baseline_rates = draws[valid][:, [6, 7]].sum(axis=1) / baseline_approved[valid]
    candidate_rates = draws[valid][:, [5, 7]].sum(axis=1) / candidate_approved[valid]
    return tuple(np.quantile(candidate_rates - baseline_rates, [0.025, 0.975]))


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

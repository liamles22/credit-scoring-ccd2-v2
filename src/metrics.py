"""Discrimination and stability metrics used in development and validation."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve


def gini(y, score) -> float:
    """Gini = 2 * AUC - 1. Positive when a higher score means a higher default risk."""
    return 2 * roc_auc_score(y, score) - 1


def ks(y, score) -> float:
    """Kolmogorov-Smirnov statistic: max distance between the score distributions of bads and goods."""
    fpr, tpr, _ = roc_curve(y, score)
    return float(np.max(tpr - fpr))


def psi(expected, actual, eps: float = 1e-4) -> float:
    """Population stability index between two distributions over the same categories.

    `expected` and `actual` are pd.Series of labels (bins); shares are aligned on the union
    of labels, and empty shares are floored at `eps`.
    """
    e = pd.Series(expected).value_counts(normalize=True)
    a = pd.Series(actual).value_counts(normalize=True)
    e, a = e.align(a, fill_value=0)
    e, a = e.clip(lower=eps), a.clip(lower=eps)
    return float(((a - e) * np.log(a / e)).sum())


def calibration_table(y, pd_, n_bins: int = 10, *, bucket_score=None) -> pd.DataFrame:
    """Predicted vs observed default rate by bucket of predicted PD, with a binomial test.

    Equal predicted probabilities stay together, so fewer than `n_bins` buckets may be occupied.
    Pass `bucket_score` to assign several sets of probabilities to the same reference groups.
    `binomial_p` is the two-sided p-value of observing the bucket's defaults if the true
    default rate were the mean predicted PD of the bucket.
    """
    from scipy.stats import binomtest

    d = pd.DataFrame({"y": np.asarray(y), "pd": np.asarray(pd_, dtype=float)})
    if d.empty or n_bins < 1:
        raise ValueError("Calibration requires observations and a positive bucket count")
    if not d["y"].isin([0, 1]).all() or not d["pd"].between(0, 1).all():
        raise ValueError("Calibration requires binary outcomes and probabilities between 0 and 1")
    rank_score = d["pd"] if bucket_score is None else pd.Series(np.asarray(bucket_score, dtype=float))
    if len(rank_score) != len(d) or not np.isfinite(rank_score).all():
        raise ValueError("Calibration bucket scores must be finite and match the observation count")
    midpoint = (rank_score.rank(method="average") - 0.5) / len(d)
    d["bucket"] = pd.factorize(np.floor(midpoint * n_bins), sort=True)[0] + 1
    t = d.groupby("bucket").agg(loans=("y", "size"), defaults=("y", "sum"),
                                mean_pd=("pd", "mean"), default_rate=("y", "mean"))
    t["binomial_p"] = [binomtest(int(r.defaults), int(r.loans), r.mean_pd).pvalue for r in t.itertuples()]
    return t


def hosmer_lemeshow(y, pd_, *, out_of_sample: bool, n_bins: int = 10):
    """Hosmer-Lemeshow statistic and p-value over buckets of predicted PD.

    Degrees of freedom use the occupied buckets, with two subtracted on the fitting sample.
    A nonpositive degrees of freedom leaves the p-value undefined.
    """
    from scipy.stats import chi2

    t = calibration_table(y, pd_, n_bins)
    expected = t["loans"] * t["mean_pd"]
    variance = expected * (1 - t["mean_pd"])
    residual = t["defaults"] - expected
    deterministic = np.where(residual.eq(0), 0.0, np.inf)
    terms = (residual ** 2).div(variance.where(variance.gt(0))).where(variance.gt(0), deterministic)
    stat = float(terms.sum())
    degrees = len(t) if out_of_sample else len(t) - 2
    return stat, float(chi2.sf(stat, degrees)) if degrees > 0 else np.nan


def iv(bins, y, eps: float = 1e-4) -> float:
    """Information value of a binned variable: sum over bins of (%bad - %good) * WoE."""
    t = pd.crosstab(pd.Series(bins).to_numpy(), pd.Series(y).to_numpy())
    good = (t[0] / t[0].sum()).clip(lower=eps)
    bad = (t[1] / t[1].sum()).clip(lower=eps)
    return float(((bad - good) * np.log(bad / good)).sum())

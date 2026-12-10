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


def psi_table(expected, actual, eps: float = 1e-4) -> pd.DataFrame:
    """Count observations and compute population stability index contributions by bin."""
    reference, current = pd.Series(expected), pd.Series(actual)
    ref_count, cur_count = reference.value_counts().align(current.value_counts(), fill_value=0)
    ref_share, cur_share = ref_count / reference.count(), cur_count / current.count()
    e = ref_share.fillna(0).clip(lower=eps)
    a = cur_share.fillna(0).clip(lower=eps)
    return pd.DataFrame({
        "reference_count": ref_count, "current_count": cur_count,
        "reference_share": ref_share.fillna(0), "current_share": cur_share.fillna(0),
        "psi_contribution": (a - e) * np.log(a / e),
    })


def psi(expected, actual, eps: float = 1e-4) -> float:
    """Population stability index for bin labels, with low shares floored at `eps`."""
    return float(psi_table(expected, actual, eps)["psi_contribution"].sum())


def _fallback_numeric_bins(values: pd.Series, center: float | None) -> pd.Series:
    if center is None:
        labels = pd.Series("observed", index=values.index)
    elif center == 0:
        labels = pd.Series(np.where(values.eq(0), "zero", "nonzero"), index=values.index)
    else:
        labels = pd.Series(
            np.select([values.lt(center), values.gt(center)], ["below reference", "above reference"],
                      default="reference value"),
            index=values.index,
        )
    return labels.where(values.notna(), "missing")


def reference_numeric_bins(reference: pd.Series, current: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Apply bins derived from reference deciles, with separate missing and sparse-value bins."""
    reference, current = (values.astype(float).where(np.isfinite) for values in (reference, current))
    known = reference.dropna()
    if known.empty:
        return _fallback_numeric_bins(reference, None), _fallback_numeric_bins(current, None)

    edges = np.unique(np.quantile(known, np.linspace(0, 1, 11)))
    if len(edges) < 3:
        center = float(known.median())
        return _fallback_numeric_bins(reference, center), _fallback_numeric_bins(current, center)

    edges[0], edges[-1] = -np.inf, np.inf

    def cut(values):
        return pd.cut(values, edges).astype(object).fillna("missing").map(str)

    return cut(reference), cut(current)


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

"""PD recalibration: a monotone transform of the model's log-odds, so ranking (Gini) is unchanged.

* Intercept shift (calibration in the large): logit(PD') = logit(PD) + shift, with the shift
  chosen so that the mean PD on the calibration sample equals its observed default rate.
* Logistic (Platt) recalibration: logit(PD') = a + b * logit(PD), fitted by logistic
  regression on the calibration sample; b also corrects PDs that are too steep or too flat.
"""
import warnings

import numpy as np
import statsmodels.api as sm
from scipy.optimize import brentq
from scipy.special import expit
from statsmodels.tools.sm_exceptions import PerfectSeparationError, PerfectSeparationWarning


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def _fit_inputs(pd_, y):
    predictions = np.asarray(pd_, dtype=float)
    outcomes = np.asarray(y, dtype=float)
    if predictions.ndim != 1 or outcomes.shape != predictions.shape:
        raise ValueError("Predictions and outcomes must be one-dimensional and have equal length")
    if not np.all((0 <= predictions) & (predictions <= 1)):
        raise ValueError("Predicted probabilities must be finite and between 0 and 1")
    if not np.isin(outcomes, [0, 1]).all() or np.unique(outcomes).size != 2:
        raise ValueError("Calibration requires both outcome classes and binary labels")
    return logit(predictions), outcomes


def calibration_slope(pd_, y) -> float:
    """Estimate the slope of outcomes on log-odds with a free intercept and slope."""
    z, outcomes = _fit_inputs(pd_, y)
    if np.ptp(z) == 0:
        return np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("error", PerfectSeparationWarning)
        try:
            result = sm.GLM(outcomes, sm.add_constant(z), family=sm.families.Binomial()).fit()
        except (PerfectSeparationError, PerfectSeparationWarning, np.linalg.LinAlgError):
            return np.nan
    return float(result.params[1]) if result.converged and np.isfinite(result.params).all() else np.nan


class InterceptShift:
    def fit(self, pd_, y):
        z, outcomes = _fit_inputs(pd_, y)
        target = outcomes.mean()
        target_logit = np.log(target) - np.log1p(-target)
        lo, hi = target_logit - z.max() - 1, target_logit - z.min() + 1
        self.shift_ = brentq(lambda s: expit(z + s).mean() - target, lo, hi)
        return self

    def transform(self, pd_):
        return expit(logit(pd_) + self.shift_)


class LogisticRecalibration:
    def fit(self, pd_, y):
        z, outcomes = _fit_inputs(pd_, y)
        if np.ptp(z) == 0:
            raise ValueError("Logistic recalibration requires varying predicted probabilities")
        res = sm.Logit(outcomes, sm.add_constant(z)).fit(disp=0)
        intercept, slope = res.params
        if not res.mle_retvals["converged"] or not np.isfinite(res.params).all():
            raise ValueError("Logistic recalibration did not converge to finite parameters")
        if slope <= 0:
            raise ValueError("Logistic recalibration requires a positive slope to preserve ranking")
        self.a_, self.b_ = intercept, slope
        return self

    def transform(self, pd_):
        return expit(self.a_ + self.b_ * logit(pd_))

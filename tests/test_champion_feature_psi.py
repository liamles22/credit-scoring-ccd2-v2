"""Binning for the champion PSI (scripts/champion_feature_psi.py)."""
import numpy as np
import pandas as pd

from scripts.champion_feature_psi import bins
from src.metrics import psi


def test_missing_values_keep_their_own_bin():
    x = pd.Series([1.0, 2.0, 3.0, np.nan], name="dti")
    a, _ = bins(x, x)
    assert a.notna().all()
    assert (a == "missing").sum() == 1


def test_shift_in_missing_share_is_visible():
    reference = pd.Series(np.arange(1000, dtype=float), name="dti")
    new = reference.copy()
    new.iloc[:500] = np.nan
    a, b = bins(reference, new)
    assert psi(a, b) > 0.25


def test_sparse_reference_preserves_nonzero_and_missing_bins():
    reference = pd.Series([0.] * 98 + [1., np.nan], name="collections_12_mths_ex_med")
    new = pd.Series([0.] * 89 + [1.] * 10 + [np.nan], name=reference.name)

    a, b = bins(reference, new)

    assert a.value_counts().to_dict() == {"zero": 98, "nonzero": 1, "missing": 1}
    assert b.value_counts().to_dict() == {"zero": 89, "nonzero": 10, "missing": 1}
    assert psi(a, b) > 0.2


def test_constant_nonzero_reference_detects_deviations():
    reference = pd.Series([2., 2., np.nan], name="dti")
    new = pd.Series([1., 2., 3., np.nan], name="dti")

    a, b = bins(reference, new)

    assert a.tolist() == ["reference value", "reference value", "missing"]
    assert b.tolist() == ["below reference", "reference value", "above reference", "missing"]
    assert psi(a, b) > 0


def test_all_missing_reference_distinguishes_new_observations():
    reference = pd.Series([np.nan, np.nan], name="dti")
    new = pd.Series([0., 25., np.nan], name="dti")

    a, b = bins(reference, new)

    assert a.tolist() == ["missing", "missing"]
    assert b.tolist() == ["observed", "observed", "missing"]
    assert psi(a, b) > 0

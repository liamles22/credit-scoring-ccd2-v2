import pandas as pd
import pytest

from scripts.monitor_pd import distribution_report, run
from src.metrics import psi, reference_numeric_bins


def test_identical_distributions_have_zero_psi_and_show_missing_bucket():
    reference = pd.Series([0.05, 0.10, 0.20])
    report = distribution_report(reference, reference).set_index("bin")

    assert report.loc["missing", "current_count"] == 0
    assert report.loc["total", "reference_count"] == 3
    assert report["psi_contribution"].eq(0).all()


def test_reference_bins_include_new_extremes_and_missing_scores():
    reference = pd.Series([0.05, 0.10, 0.20, 0.30])
    current = pd.Series([0.0, 0.95, 1.0, float("nan")])
    report = distribution_report(reference, current).set_index("bin")
    expected, actual = reference_numeric_bins(reference, current)

    assert report.loc["missing", "current_count"] == 1
    assert report.loc["total", "current_count"] == 4
    assert report.loc["total", "current_share"] == pytest.approx(1)
    assert report.loc["total", "psi_contribution"] == pytest.approx(psi(expected, actual))
    assert report.loc["total", "psi_contribution"] > 0


@pytest.mark.parametrize("invalid", ["1.01", "-0.1", "NaN", "oops"])
def test_invalid_pd_leaves_no_report(tmp_path, invalid):
    reference, current, output = (tmp_path / name for name in ("reference.csv", "current.csv", "report.csv"))
    reference.write_text("loan,pd\n1,0.15\n")
    current.write_text(f"loan,pd\n2,{invalid}\n")

    with pytest.raises(ValueError, match="PD must be in"):
        run(reference, current, output)

    assert not output.exists()

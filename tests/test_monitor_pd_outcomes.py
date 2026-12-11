import pandas as pd
import pytest

from scripts.monitor_pd_outcomes import run


def test_metrics_exclude_immature_loans_and_track_coverage(tmp_path):
    input_path = tmp_path / "snapshot.csv"
    input_path.write_text(
        "issue_d,pd,default_12m\n"
        "2023-12-15,0.2,0\n"
        "2024-01-01,0.6,1\n"
        "2024-01-01,0.9,\n"
        "2024-01-01,,1\n"
        "2024-01-02,0.99,0\n"
        "2024-02-01,0.1,1\n",
        encoding="utf-8",
    )
    output = tmp_path / "outcomes.csv"

    total = run(input_path, pd.Timestamp("2025-04-01"), output)

    assert total["mature_loans"] == 4
    assert total["immature_loans"] == 2
    assert total["unlabelled_mature_loans"] == total["unscored_mature_loans"] == 1
    assert total["mature_label_coverage"] == 0.75
    assert total["evaluated_loans"] == 2
    assert total["defaults"] == 1
    assert total["observed_over_predicted"] == pytest.approx(1.25)
    assert total["brier"] == pytest.approx(0.1)
    assert total["gini"] == 1
    report = pd.read_csv(output).set_index("cohort")
    assert report.index.tolist() == ["2023-12", "2024-01", "2024-02", "total"]
    assert report.loc["2024-01", "evaluated_loans"] == 1
    assert pd.isna(report.loc["2024-01", "gini"])
    assert pd.isna(report.loc["2024-02", "brier"])


@pytest.mark.parametrize(("line", "message"), [
    ("2026-01-01,0.2,0", "issue_d must be a date on or before"),
    ("2023-01-01,2,0", "PD must be in"),
    ("2023-01-01,0.2,2", "default_12m must be 0, 1, or blank"),
])
def test_invalid_snapshot_does_not_create_output(tmp_path, line, message):
    input_path = tmp_path / "snapshot.csv"
    input_path.write_text(f"issue_d,pd,default_12m\n{line}\n", encoding="utf-8")
    output = tmp_path / "outcomes.csv"

    with pytest.raises(ValueError, match=message):
        run(input_path, pd.Timestamp("2025-04-01"), output)

    assert not output.exists()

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


def test_separate_outcomes_join_on_text_ids_and_keep_unmatched_loans(tmp_path):
    scored, outcomes, output = (tmp_path / name for name in ("scored.csv", "labels.csv", "report.csv"))
    scored.write_text("id,issue_d,pd\n0001,2024-01-01,0.8\n1,2024-01-01,0.1\n"
                      "003,2024-01-01,0.3\n004,2024-01-01,0.4\n")
    outcomes.write_text("id,default_12m\n1,0\n004,\n0001,1\n999,1\n")

    total = run(scored, pd.Timestamp("2025-04-01"), output, outcomes_path=outcomes, id_column="id")

    assert total["mature_loans"] == 4
    assert total["unmatched_mature_loans"] == 1
    assert total["unlabelled_mature_loans"] == 2
    assert total["evaluated_loans"] == 2
    assert total["gini"] == 1
    assert total["brier"] == pytest.approx(0.025)


@pytest.mark.parametrize("duplicate_file", ["scored", "outcomes"])
def test_separate_outcomes_reject_duplicate_ids(tmp_path, duplicate_file):
    scored, outcomes, output = (tmp_path / name for name in ("scored.csv", "labels.csv", "report.csv"))
    scored.write_text("loan_id,issue_d,pd\nA,2024-01-01,0.8\n" +
                      ("A,2024-01-01,0.2\n" if duplicate_file == "scored" else ""))
    outcomes.write_text("loan_id,default_12m\nA,1\n" + ("A,0\n" if duplicate_file == "outcomes" else ""))

    with pytest.raises(ValueError, match="must be nonempty and unique"):
        run(scored, pd.Timestamp("2025-04-01"), output, outcomes_path=outcomes)

    assert not output.exists()


@pytest.mark.parametrize("separate", [False, True])
def test_backdated_report_only_uses_labels_available_by_cutoff(tmp_path, separate):
    scored = tmp_path / "scores.csv"
    outcomes = tmp_path / "labels.csv" if separate else None
    data = pd.DataFrame({"loan_id": ["A", "B", "C", "D", "E"], "issue_d": "2024-01-01",
                         "pd": [0.1, 0.8, 0.8, 0.7, 0.5], "default_12m": [0, 1, 1, 0, None],
                         "available_on": ["2025-03-31", "2025-04-01", "2025-04-02", "", ""]})
    if separate:
        data[["loan_id", "issue_d", "pd"]].to_csv(scored, index=False)
        data.loc[data["loan_id"].ne("E"), ["loan_id", "default_12m", "available_on"]].to_csv(outcomes, index=False)
    else:
        data.to_csv(scored, index=False)

    first = run(scored, pd.Timestamp("2025-04-01"), tmp_path / "first.csv", outcomes_path=outcomes,
                outcome_date_column="available_on")
    next_day = run(scored, pd.Timestamp("2025-04-02"), tmp_path / "next.csv", outcomes_path=outcomes,
                   outcome_date_column="available_on")

    assert first["mature_loans"] == 5
    assert first["evaluated_loans"] == 2
    assert first["defaults"] == 1
    assert first["withheld_mature_labels"] == 2
    assert first["unlabelled_mature_loans"] == 3
    assert next_day["evaluated_loans"] == 3
    assert next_day["defaults"] == 2
    assert next_day["withheld_mature_labels"] == 1
    if separate:
        assert first["unmatched_mature_loans"] == 1


def test_invalid_availability_date_leaves_no_report(tmp_path):
    scored, output = tmp_path / "scores.csv", tmp_path / "report.csv"
    scored.write_text("issue_d,pd,default_12m,available_on\n2024-01-01,0.8,1,2025-02-30\n")

    with pytest.raises(ValueError, match="available_on must be a date or blank"):
        run(scored, pd.Timestamp("2025-04-01"), output, outcome_date_column="available_on")

    assert not output.exists()


def test_risk_report_shows_offsetting_errors_and_keeps_equal_scores_together(tmp_path):
    scored, output = tmp_path / "scores.csv", tmp_path / "by-risk.csv"
    scored.write_text(
        "issue_d,pd,default_12m,available_on\n"
        "2024-01-01,0.2,1,2025-03-31\n2024-01-01,0.2,1,2025-03-31\n"
        "2024-01-01,0.8,0,2025-03-31\n2024-01-01,0.8,0,2025-04-01\n"
        "2024-01-01,0.2,0,2025-04-02\n2024-02-01,0.9,1,2025-03-31\n"
    )

    total = run(scored, pd.Timestamp("2025-04-01"), output, outcome_date_column="available_on", by_risk=True)

    assert total["observed_over_predicted"] == pytest.approx(1.0)
    report = pd.read_csv(output)
    assert report["cohort"].tolist() == ["2024-01", "2024-01", "total", "total"]
    groups = report.loc[report["cohort"].eq("total")]
    assert groups["loans"].tolist() == [2, 2]
    assert groups["defaults"].tolist() == [2, 0]
    assert groups["observed_minus_predicted"].tolist() == pytest.approx([0.8, -0.8])


def test_risk_report_without_evaluable_loans_writes_only_headers(tmp_path):
    scored, output = tmp_path / "scores.csv", tmp_path / "by-risk.csv"
    scored.write_text("issue_d,pd,default_12m\n2024-02-01,0.8,1\n")

    run(scored, pd.Timestamp("2025-04-01"), output, by_risk=True)

    report = pd.read_csv(output)
    assert report.empty
    assert "risk_group" in report.columns


def test_fixed_risk_bands_keep_boundaries_and_empty_groups_across_months(tmp_path):
    scored, output = tmp_path / "scores.csv", tmp_path / "bands.csv"
    scored.write_text("issue_d,pd,default_12m\n2024-01-01,0,0\n2024-01-01,0.05,1\n"
                      "2024-02-01,0.051,1\n2024-02-01,1,1\n2024-03-01,0.5,1\n")

    total = run(scored, pd.Timestamp("2025-05-01"), output, risk_bands=[0.05, 0.15])

    assert total["evaluated_loans"] == 4
    report = pd.read_csv(output)
    for _, group in report.groupby("cohort"):
        assert group["pd_lower"].tolist() == [0, 0.05, 0.15]
        assert group["pd_upper"].tolist() == [0.05, 0.15, 1]
        assert group.loc[group["loans"].eq(0), "mean_pd"].isna().all()
    assert report.loc[report["cohort"].eq("2024-01"), "loans"].tolist() == [2, 0, 0]
    assert report.loc[report["cohort"].eq("2024-02"), "loans"].tolist() == [0, 1, 1]
    assert report.loc[report["cohort"].eq("2024-03"), "loans"].tolist() == [0, 0, 0]
    assert report.loc[report["cohort"].eq("total"), "loans"].tolist() == [2, 1, 1]


@pytest.mark.parametrize("cutoffs", [[0.2, 0.1], [0.05, 0.05], [0], [1], [float("nan")]])
def test_invalid_risk_bands_leave_no_report(tmp_path, cutoffs):
    scored, output = tmp_path / "scores.csv", tmp_path / "bands.csv"
    scored.write_text("issue_d,pd,default_12m\n2024-01-01,0.05,1\n")

    with pytest.raises(ValueError, match="strictly increasing cutoffs"):
        run(scored, pd.Timestamp("2025-05-01"), output, risk_bands=cutoffs)

    assert not output.exists()

import pandas as pd
import pytest

from scripts import quickstart, score_csv


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    directory = tmp_path_factory.mktemp("score-csv")
    quickstart.run(directory)
    return directory


def test_score_csv_preserves_identifiers_and_accepts_blank_values(demo, tmp_path):
    loans = pd.read_csv(demo / "holdout_loans.csv", dtype=str).head(2)
    loans.insert(0, "loan_id", ["0004", "0002"])
    loans.loc[0, "annual_inc"] = ""
    loans.loc[1, "purpose"] = ""
    source, output = tmp_path / "loans.csv", tmp_path / "scored.csv"
    loans.to_csv(source, index=False)

    score_csv.run(source, demo / "lightgbm.txt", output)

    actual = pd.read_csv(output, dtype=str, keep_default_na=False)
    pd.testing.assert_frame_equal(actual.drop(columns="pd"), loans)
    assert actual["pd"].astype(float).between(0, 1).all()
    with pytest.raises(FileExistsError):
        score_csv.run(source, demo / "lightgbm.txt", output)


@pytest.mark.parametrize(("body", "error"), [
    ("loan_id\n1\n", "Missing required input columns"),
    ("loan_id,loan_id\n1,2\n", "duplicate column names"),
    ("loan_id\n1,2\n", "Expected 1 fields in data row 1, got 2"),
    (",".join(score_csv.INPUT_COLUMNS) + "\nabc,1,1,1,1,1,car\n", "annual_inc.*data row 1"),
])
def test_invalid_csv_does_not_create_output(demo, tmp_path, body, error):
    source, output = tmp_path / "loans.csv", tmp_path / "scored.csv"
    source.write_text(body, encoding="utf-8")

    with pytest.raises(ValueError, match=error):
        score_csv.run(source, demo / "lightgbm.txt", output)

    assert not output.exists()

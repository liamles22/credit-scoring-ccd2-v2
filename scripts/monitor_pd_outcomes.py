"""Evaluate 12-month PDs on mature loans in an as-of outcome snapshot."""

import argparse
import csv
from datetime import date
from itertools import chain
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

from scripts.monitor_pd import parse_pd
from src.data import BUFFER_MONTHS, HORIZON_MONTHS, observed_long_enough
from src.metrics import calibration_table, gini
from src.run_artifacts import check_new_outputs

OUTCOME = "default_12m"
REQUIRED = ("issue_d", "pd", OUTCOME)
RISK_COLUMNS = ("cohort", "risk_group", "loans", "defaults", "mean_pd", "observed_default_rate",
                "observed_minus_predicted")


def read_columns(path: Path, columns: tuple[str, ...]) -> pd.DataFrame:
    with path.open(encoding="utf-8-sig", newline="") as source:
        header = next(csv.reader(source), [])
        missing = [name for name in columns if name not in header]
        if missing:
            raise ValueError(f"{path}: missing columns: {', '.join(missing)}")
        if any(header.count(name) > 1 for name in columns):
            raise ValueError(f"{path}: duplicate required column")
        source.seek(0)
        return pd.read_csv(source, usecols=list(columns), dtype=str, keep_default_na=False)


def parse_outcomes(frame: pd.DataFrame, path: Path, as_of: pd.Timestamp,
                   outcome_date_column: str | None) -> pd.DataFrame:
    labels = frame[OUTCOME].str.strip().replace("", pd.NA)
    outcome = pd.to_numeric(labels, errors="coerce").astype(float)
    invalid = labels.notna() & ~outcome.isin([0, 1])
    if invalid.any():
        row = int(invalid.idxmax()) + 1
        raise ValueError(f"{path}: {OUTCOME} must be 0, 1, or blank (data row {row})")
    result = pd.DataFrame({OUTCOME: outcome})
    if outcome_date_column is not None:
        dates = frame[outcome_date_column].str.strip().replace("", pd.NA)
        available = pd.to_datetime(dates, format="%Y-%m-%d", errors="coerce")
        invalid = dates.notna() & available.isna()
        if invalid.any():
            row = int(invalid.idxmax()) + 1
            raise ValueError(f"{path}: {outcome_date_column} must be a date or blank (data row {row})")
        withheld = outcome.notna() & (available.isna() | available.gt(as_of))
        result[OUTCOME] = outcome.mask(withheld)
        result["label_unavailable"] = withheld
    return result


def validated_ids(frame: pd.DataFrame, column: str, path: Path) -> pd.Series:
    values = frame[column].str.strip()
    invalid = values.eq("") | values.duplicated()
    if invalid.any():
        row = int(invalid.idxmax()) + 1
        raise ValueError(f"{path}: {column!r} must be nonempty and unique (data row {row})")
    return values


def load_snapshot(path: Path, as_of: pd.Timestamp, *, outcomes_path: Path | None = None,
                  id_column: str = "loan_id", outcome_date_column: str | None = None) -> pd.DataFrame:
    if outcomes_path is not None and id_column in REQUIRED:
        raise ValueError("ID column must differ from issue_d, pd and default_12m")
    if outcome_date_column is not None and outcome_date_column in (*REQUIRED, id_column):
        raise ValueError("Outcome date column must differ from the score, label and ID columns")
    date_columns = () if outcome_date_column is None else (outcome_date_column,)
    columns = (*REQUIRED, *date_columns) if outcomes_path is None else ("issue_d", "pd", id_column)
    frame = read_columns(path, columns)
    if frame.empty:
        raise ValueError(f"{path}: no loan rows")

    issued = pd.to_datetime(frame["issue_d"].str.strip(), format="%Y-%m-%d", errors="coerce")
    invalid = issued.isna() | issued.gt(as_of)
    if invalid.any():
        row = int(invalid.idxmax()) + 1
        raise ValueError(f"{path}: issue_d must be a date on or before {as_of.date()} (data row {row})")
    frame = frame.assign(issue_d=issued, pd=parse_pd(frame["pd"], path))
    scored = frame[["issue_d", "pd"]]
    if outcomes_path is None:
        return scored.assign(**parse_outcomes(frame, path, as_of, outcome_date_column))

    outcomes = read_columns(outcomes_path, (id_column, OUTCOME, *date_columns))
    keys = validated_ids(frame, id_column, path)
    outcome_ids = validated_ids(outcomes, id_column, outcomes_path)
    parsed = parse_outcomes(outcomes, outcomes_path, as_of, outcome_date_column).set_axis(outcome_ids)
    aligned = parsed.reindex(keys).set_axis(frame.index)
    return scored.assign(**aligned, outcome_id_matched=keys.isin(outcome_ids))


def evaluation_rows(mature: pd.DataFrame) -> pd.DataFrame:
    return mature.dropna(subset=[OUTCOME, "pd"])


def cohort_metrics(frame: pd.DataFrame) -> dict:
    mature = frame.loc[frame["mature"]]
    labelled = mature[OUTCOME].notna()
    scored = mature["pd"].notna()
    evaluated = evaluation_rows(mature)
    y, probabilities = evaluated[OUTCOME], evaluated["pd"]
    observed, mean_pd = y.mean(), probabilities.mean()
    metrics = {
        "loans": len(frame),
        "mature_loans": len(mature),
        "immature_loans": len(frame) - len(mature),
        "mature_label_coverage": labelled.mean(),
        "unlabelled_mature_loans": int((~labelled).sum()),
        "unscored_mature_loans": int((~scored).sum()),
        "evaluated_loans": len(evaluated),
        "defaults": int(y.sum()),
        "observed_default_rate": observed,
        "mean_pd": mean_pd,
        "observed_over_predicted": observed / mean_pd if mean_pd > 0 else np.nan,
        "brier": brier_score_loss(y, probabilities) if len(evaluated) else np.nan,
        "gini": gini(y, probabilities) if y.nunique() == 2 else np.nan,
    }
    if "outcome_id_matched" in frame:
        metrics["unmatched_mature_loans"] = int((~mature["outcome_id_matched"]).sum())
    if "label_unavailable" in frame:
        metrics["withheld_mature_labels"] = int(mature["label_unavailable"].eq(True).sum())
    return metrics


def fixed_band_calibration(cohort: pd.DataFrame, edges: np.ndarray) -> pd.DataFrame:
    risk_group = pd.cut(cohort["pd"], edges, labels=range(1, len(edges)), include_lowest=True)
    table = cohort.groupby(risk_group.rename("risk_group"), observed=False).agg(
        loans=(OUTCOME, "size"), defaults=(OUTCOME, "sum"),
        mean_pd=("pd", "mean"), observed_default_rate=(OUTCOME, "mean"),
    ).reset_index()
    return table.assign(pd_lower=edges[:-1], pd_upper=edges[1:], defaults=table["defaults"].astype(int))


def risk_calibration_report(frame: pd.DataFrame, risk_bands: list[float] | None = None) -> pd.DataFrame:
    eligible = frame["mature"] & frame[OUTCOME].notna() & frame["pd"].notna()
    evaluated = frame.loc[eligible]
    if evaluated.empty and risk_bands is None:
        return pd.DataFrame(columns=RISK_COLUMNS)

    if risk_bands is None:
        columns = RISK_COLUMNS
        monthly = evaluated.groupby(evaluated["issue_d"].dt.strftime("%Y-%m"))
    else:
        edges = np.array([0, *risk_bands, 1], dtype=float)
        if len(edges) < 3 or not np.isfinite(edges).all() or not np.all(np.diff(edges) > 0):
            raise ValueError("Risk bands require strictly increasing cutoffs between 0 and 1")
        columns = (*RISK_COLUMNS[:2], "pd_lower", "pd_upper", *RISK_COLUMNS[2:])
        monthly = ((month, cohort.loc[eligible.reindex(cohort.index)]) for month, cohort in
                   frame.groupby(frame["issue_d"].dt.strftime("%Y-%m")))

    rows = []
    for month, cohort in chain(monthly, [("total", evaluated)]):
        if risk_bands is None:
            table = calibration_table(cohort[OUTCOME].astype(int), cohort["pd"]).reset_index()
            table = table.rename(columns={"bucket": "risk_group", "default_rate": "observed_default_rate"})
        else:
            table = fixed_band_calibration(cohort, edges)
        table["cohort"] = month
        table["observed_minus_predicted"] = table["observed_default_rate"] - table["mean_pd"]
        rows.append(table[list(columns)])
    return pd.concat(rows, ignore_index=True)


def run(input_path: Path, as_of: pd.Timestamp, output_path: Path, *, outcomes_path: Path | None = None,
        id_column: str = "loan_id", outcome_date_column: str | None = None, by_risk: bool = False,
        risk_bands: list[float] | None = None) -> dict:
    check_new_outputs(output_path)
    frame = load_snapshot(input_path, as_of, outcomes_path=outcomes_path, id_column=id_column,
                          outcome_date_column=outcome_date_column)
    frame["mature"] = observed_long_enough(frame, as_of)
    total = cohort_metrics(frame)
    if by_risk or risk_bands is not None:
        report = risk_calibration_report(frame, risk_bands)
    else:
        groups = frame.groupby(frame["issue_d"].dt.strftime("%Y-%m"))
        rows = [{"cohort": month, **cohort_metrics(group)} for month, group in groups]
        rows.append({"cohort": "total", **total})
        report = pd.DataFrame(rows)
    report.insert(0, "as_of_date", as_of.date())
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(output_path, index=False, mode="x")
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Scored CSV with issue_d and pd")
    parser.add_argument("--outcomes", type=Path, help="Separate outcome CSV with the ID column and default_12m")
    parser.add_argument("--id-column", default="loan_id", help="Shared ID column for separate CSVs (default: loan_id)")
    parser.add_argument("--outcome-date-column", help="Date when each outcome became available (YYYY-MM-DD)")
    parser.add_argument("--as-of", type=date.fromisoformat, required=True, help="Snapshot date (YYYY-MM-DD)")
    parser.add_argument("--by-risk", action="store_true", help="Report calibration by risk group")
    parser.add_argument("--risk-bands", nargs="+", type=float, metavar="PD", help="Use fixed PD cutoffs between 0 and 1")
    parser.add_argument("--output", type=Path, required=True, help="New path for the report CSV")
    args = parser.parse_args()
    try:
        total = run(args.input, pd.Timestamp(args.as_of), args.output,
                    outcomes_path=args.outcomes, id_column=args.id_column,
                    outcome_date_column=args.outcome_date_column, by_risk=args.by_risk, risk_bands=args.risk_bands)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Outcome monitoring failed: {error}\n")
    print(f"Evaluated {total['evaluated_loans']:,} of {total['mature_loans']:,} mature loans "
          f"({HORIZON_MONTHS}-month window, {BUFFER_MONTHS}-month buffer). Report: {args.output.resolve()}")


if __name__ == "__main__":
    main()

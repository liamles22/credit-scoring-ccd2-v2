"""Evaluate 12-month PDs on mature loans in an as-of outcome snapshot."""

import argparse
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

from scripts.monitor_pd import parse_pd
from src.data import BUFFER_MONTHS, HORIZON_MONTHS, observed_long_enough
from src.metrics import gini
from src.run_artifacts import check_new_outputs

OUTCOME = "default_12m"
REQUIRED = ("issue_d", "pd", OUTCOME)


def load_snapshot(path: Path, as_of: pd.Timestamp) -> pd.DataFrame:
    frame = pd.read_csv(path, usecols=lambda name: name in REQUIRED, dtype=str, keep_default_na=False)
    missing = [name for name in REQUIRED if name not in frame]
    if missing:
        raise ValueError(f"{path}: missing columns: {', '.join(missing)}")
    if frame.empty:
        raise ValueError(f"{path}: no loan rows")

    issued = pd.to_datetime(frame["issue_d"].str.strip(), format="%Y-%m-%d", errors="coerce")
    invalid = issued.isna() | issued.gt(as_of)
    if invalid.any():
        row = int(invalid.idxmax()) + 1
        raise ValueError(f"{path}: issue_d must be a date on or before {as_of.date()} (data row {row})")
    labels = frame[OUTCOME].str.strip().replace("", pd.NA)
    outcome = pd.to_numeric(labels, errors="coerce").astype(float)
    invalid = labels.notna() & ~outcome.isin([0, 1])
    if invalid.any():
        row = int(invalid.idxmax()) + 1
        raise ValueError(f"{path}: {OUTCOME} must be 0, 1, or blank (data row {row})")

    return frame.assign(issue_d=issued, pd=parse_pd(frame["pd"], path), **{OUTCOME: outcome})


def cohort_metrics(frame: pd.DataFrame) -> dict:
    mature = frame.loc[frame["mature"]]
    labelled = mature[OUTCOME].notna()
    scored = mature["pd"].notna()
    evaluated = mature.loc[labelled & scored]
    y, probabilities = evaluated[OUTCOME], evaluated["pd"]
    observed, mean_pd = y.mean(), probabilities.mean()
    return {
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


def run(input_path: Path, as_of: pd.Timestamp, output_path: Path) -> dict:
    check_new_outputs(output_path)
    frame = load_snapshot(input_path, as_of)
    frame["mature"] = observed_long_enough(frame, as_of)
    groups = frame.groupby(frame["issue_d"].dt.strftime("%Y-%m"))
    rows = [{"cohort": month, **cohort_metrics(group)} for month, group in groups]
    total = cohort_metrics(frame)
    rows.append({"cohort": "total", **total})

    report = pd.DataFrame(rows)
    report.insert(0, "as_of_date", as_of.date())
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(output_path, index=False, mode="x")
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="CSV with issue_d, pd and default_12m")
    parser.add_argument("--as-of", type=date.fromisoformat, required=True, help="Snapshot date (YYYY-MM-DD)")
    parser.add_argument("--output", type=Path, required=True, help="New CSV path for monthly and total metrics")
    args = parser.parse_args()
    try:
        total = run(args.input, pd.Timestamp(args.as_of), args.output)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Outcome monitoring failed: {error}\n")
    print(f"Evaluated {total['evaluated_loans']:,} of {total['mature_loans']:,} mature loans "
          f"({HORIZON_MONTHS}-month window, {BUFFER_MONTHS}-month buffer). Report: {args.output.resolve()}")


if __name__ == "__main__":
    main()

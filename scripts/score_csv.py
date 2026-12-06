"""Score a CSV of raw loan inputs with the saved Quickstart LightGBM model."""

import argparse
import csv
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.features import AFFORDABILITY, add_affordability
from src.lightgbm_features import lightgbm_frame, saved_category_levels
from src.run_artifacts import check_new_outputs

FEATURES = ["annual_inc", "dti", "purpose", *AFFORDABILITY]
CATEGORICAL = ["purpose"]
NUMERIC_INPUTS = ["annual_inc", "dti", "loan_amnt", "revol_bal", "tot_cur_bal", "total_rev_hi_lim"]
INPUT_COLUMNS = [*NUMERIC_INPUTS, *CATEGORICAL]


def score_loans(model: lgb.Booster, loans: pd.DataFrame) -> np.ndarray:
    if model.params.get("objective") != "binary":
        raise ValueError("The model must use the LightGBM binary objective")
    if model.feature_name() != FEATURES:
        raise ValueError("Model features do not match the Quickstart LightGBM model")
    if model.pandas_categorical is None or len(model.pandas_categorical) != len(CATEGORICAL):
        raise ValueError("The model must contain the Quickstart category levels")
    missing = [column for column in INPUT_COLUMNS if column not in loans]
    if missing:
        raise ValueError(f"Missing required input columns: {', '.join(missing)}")
    if loans.empty:
        raise ValueError("Input CSV has no loan rows")

    inputs = loans[INPUT_COLUMNS].copy()
    for column in NUMERIC_INPUTS:
        original = inputs[column].astype("string").str.strip().replace("", pd.NA)
        numbers = pd.to_numeric(original, errors="coerce").astype(float)
        invalid = original.notna() & ~np.isfinite(numbers)
        if invalid.any():
            row = int(np.flatnonzero(invalid)[0]) + 1
            raise ValueError(f"Column {column!r} must be a finite number or blank (data row {row})")
        inputs[column] = numbers

    levels = saved_category_levels(model, CATEGORICAL)
    features = lightgbm_frame(add_affordability(inputs), FEATURES, levels)
    probabilities = model.predict(features, num_threads=1)
    if probabilities.shape != (len(loans),) or not np.all((0 <= probabilities) & (probabilities <= 1)):
        raise ValueError("The model did not return one valid probability per loan")
    return probabilities


def run(input_path: Path, model_path: Path, output_path: Path) -> None:
    check_new_outputs(output_path)
    with input_path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source, strict=True)
        header = next(reader, [])
        if not header:
            raise ValueError("Input CSV has no header")
        if len(set(header)) != len(header):
            raise ValueError("Input CSV has duplicate column names")
        if "pd" in header:
            raise ValueError("Input CSV already contains a 'pd' column")
        rows = []
        for row in reader:
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(f"Expected {len(header)} fields in data row {len(rows) + 1}, got {len(row)}")
            rows.append(row)
        loans = pd.DataFrame(rows, columns=header)
    model = lgb.Booster(model_file=str(model_path))
    predictions = score_loans(model, loans)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    loans.assign(pd=predictions).to_csv(output_path, index=False, mode="x")
    print(f"Scored {len(loans):,} loans. Predictions: {output_path.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="CSV containing raw loan inputs")
    parser.add_argument("--model", type=Path, required=True, help="Quickstart LightGBM model file")
    parser.add_argument("--output", type=Path, required=True, help="New CSV path for loans with their PDs")
    args = parser.parse_args()
    try:
        run(args.input, args.model, args.output)
    except (OSError, ValueError, csv.Error, lgb.basic.LightGBMError) as error:
        parser.exit(1, f"Scoring failed: {error}\n")


if __name__ == "__main__":
    main()

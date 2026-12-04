"""Measure the quarterly ranking value of LightGBM alongside Lending Club sub-grade."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from scripts.as_of_backtest import backtest_parameters, binary_target, fit_lightgbm, predict_lightgbm
from scripts.paired_maturity_backtest import N_BOOT, paired_intervals
from src.calibration import logit
from src.data import TARGET
from src.features_config import assert_no_leakage, model_features
from src.metrics import gini
from src.run_artifacts import check_new_outputs, experiment_run, export_new, sample_counts
from src.split import OOT, PROCESSED_PATH, as_of_masks

OUTPUT_NAME = "grade_uplift_backtest_2017.csv"
GRADE_ORDER = {f"{letter}{number}": 5 * i + number
               for i, letter in enumerate("ABCDEFG") for number in range(1, 6)}


def grade_score(grades: pd.Series) -> np.ndarray:
    """Encode valid sub-grades in their fixed risk order."""
    score = grades.map(GRADE_ORDER)
    if score.isna().any():
        raise ValueError("sub_grade must be a Lending Club grade from A1 through G5")
    return score.to_numpy(dtype=float)


def stack_design(grade, pd_estimate) -> np.ndarray:
    return sm.add_constant(np.column_stack([grade, logit(pd_estimate)]), has_constant="add")


def run_fold(data: pd.DataFrame, date: pd.Timestamp, features: list) -> dict:
    masks = as_of_masks(data, date)
    fitted = fit_lightgbm(data, masks, date, features)
    columns = [*features, TARGET, "sub_grade", "issue_d"]
    stack = data.loc[masks["calibration"], columns]
    evaluation = data.loc[masks["evaluation"], columns]
    stack_y = binary_target(stack, "stack fit", date).to_numpy()
    stack_grade = grade_score(stack["sub_grade"])
    grade = grade_score(evaluation["sub_grade"])
    stack_pd = predict_lightgbm(fitted, stack, features)
    raw = predict_lightgbm(fitted, evaluation, features)
    model = sm.Logit(stack_y, stack_design(stack_grade, stack_pd)).fit(disp=False)
    if not model.mle_retvals["converged"]:
        raise RuntimeError(f"{date.date()} combination failed to converge")

    combined = stack_design(grade, raw) @ model.params
    y = binary_target(evaluation, "evaluation", date).to_numpy()
    grade_gini, lightgbm_gini, combined_gini = (gini(y, score) for score in (grade, raw, combined))
    intervals = paired_intervals(y, combined, raw, grade)
    return {
        "as_of_date": date.date(),
        "fit_loans": int(masks["fit"].sum()),
        "early_stop_loans": int(masks["early_stop"].sum()),
        "stack_fit_loans": len(stack),
        "stack_fit_last_issue_month": stack["issue_d"].max().strftime("%Y-%m"),
        "evaluation_loans": len(evaluation),
        "evaluation_defaults": int(y.sum()),
        "grade_gini": grade_gini,
        "lightgbm_gini": lightgbm_gini,
        "combined_gini": combined_gini,
        "combined_minus_grade": combined_gini - grade_gini,
        "combined_minus_grade_ci_low": intervals[1, 0],
        "combined_minus_grade_ci_high": intervals[1, 1],
        "combined_minus_lightgbm": combined_gini - lightgbm_gini,
        "combined_minus_lightgbm_ci_low": intervals[0, 0],
        "combined_minus_lightgbm_ci_high": intervals[0, 1],
        "lightgbm_minus_grade": lightgbm_gini - grade_gini,
        "lightgbm_minus_grade_ci_low": intervals[2, 0],
        "lightgbm_minus_grade_ci_high": intervals[2, 1],
        "grade_coefficient": model.params[1],
        "lightgbm_logit_coefficient": model.params[2],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=PROCESSED_PATH, help="Labelled loans from notebook 02")
    parser.add_argument("--output", type=Path, help="Optional export to a new CSV")
    args = parser.parse_args()
    if args.output:
        check_new_outputs(args.output)

    features = model_features()
    assert_no_leakage(features)
    parameters = backtest_parameters(features)
    parameters.pop("calibration")
    parameters["stack_fit_months"] = parameters.pop("calibration_months")
    parameters.update(stack="logistic on ordered sub-grade and raw LightGBM log-odds",
                      grade_order=list(GRADE_ORDER), bootstrap_draws=N_BOOT)
    with experiment_run("grade-uplift", inputs={"samples": args.input}, parameters=parameters) as (run, manifest):
        samples = pd.read_parquet(args.input, columns=["issue_d", TARGET, "sub_grade", *features])
        manifest["input_target_version"] = samples.attrs.get("target_version")
        rows = []
        for date in pd.date_range(*OOT, freq="QS"):
            print(f"Backtesting {date.date()}", flush=True)
            rows.append(run_fold(samples, date, features))
        summary = pd.DataFrame(rows).round(6)
        manifest["sample_sizes"] = sample_counts(summary, "as_of_date")
        output = run / OUTPUT_NAME
        summary.to_csv(output, index=False)
        if args.output:
            export_new(output, args.output)
        print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
